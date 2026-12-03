"""HTTP transport, privacy and inference parity; all source HTTP is mocked."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import socket
import sys
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from implicit.cpu.als import AlternatingLeastSquares

from anime_recommender.api.app import create_app
from anime_recommender.api.history import supplied_history
from anime_recommender.api.schemas import HistoryRequest
from anime_recommender.api.service import RecommendationService
from anime_recommender.api.settings import APISettings
from anime_recommender.artifact_io import mapping_fingerprint
from anime_recommender.contracts import DataValidationError, ModelWorkspace
from anime_recommender.inference.bundle import ModelBundle
from anime_recommender.ingestion.yummyanime import (
    YummyAnimeClient, YummyAnimeError, YummyAnimeNetworkError, YummyAnimeTimeoutError,
)
from anime_recommender.preprocessing.franchise_mapping import build_franchise_mapping
from anime_recommender.profile_service import profile_from_history

ROOT = Path(__file__).resolve().parents[1]
HISTORY = "/v1/recommendations/from-history"
NICKNAME = "/v1/recommendations/by-nickname"
KEY = "synthetic-api-test-key"
HEADERS = {"X-API-Key": KEY}


@pytest.fixture
def serving(tmp_path, monkeypatch):
    monkeypatch.setattr("requests.sessions.Session.request", Mock(side_effect=AssertionError("No source HTTP")))
    monkeypatch.setattr(AlternatingLeastSquares, "fit", Mock(side_effect=AssertionError("No fit")))
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/model_versions.json").write_text(json.dumps({"default_version": "10k", "versions": {
        v: {"model_dir": "artifacts/models/" + v} for v in ("1k", "5k", "10k")}}))
    settings = APISettings(root=tmp_path, api_key=KEY)
    workspaces = {}
    for version, count in (("1k", 6), ("5k", 7), ("10k", 8)):
        items = pd.DataFrame({"dataset_anime_id": range(1, count + 1),
                              "myanimelist_id": range(101, count + 101), "matrix_col": range(count)})
        model = AlternatingLeastSquares(factors=2, regularization=.1, num_threads=1)
        model.item_factors = np.arange(1, count * 2 + 1, dtype="float32").reshape(-1, 2) / 10
        model.user_factors = np.array([[.5, .5]], dtype="float32")
        bundle = ModelBundle(model, items.assign(unique_users=np.arange(count, 0, -1)), items,
            pd.DataFrame({"dataset_user_id": [1], "matrix_row": [0]}),
            {"train_fingerprint": "synthetic", "mapping_fingerprint": mapping_fingerprint(items)})
        catalog = items[["dataset_anime_id", "myanimelist_id"]].copy()
        catalog["title_en"] = [f"English {i}" for i in range(count)]
        catalog["title_ru"] = ["Русское название"] + [None] * (count - 1)
        graph = build_franchise_mapping({"schema_version": 1, "nodes": [{"mal_id": i} for i in (101, 102)],
            "relations": [{"source_mal_id": 101, "target_mal_id": 102, "relation": "SEQUEL"}],
            "reviewed_policy": {"mainline_mal_ids": [101, 102], "entry_mal_ids": [101]}})
        workspaces[version] = ModelWorkspace(bundle, None, catalog,
            {"enabled": True, "max_recommendations_per_franchise": 1, "candidate_multiplier": 5,
             "metadata_warning": "Synthetic partial mapping"}, graph)
    loader = Mock(side_effect=lambda root, version: workspaces[version])
    fake_client = Mock(request_log=[])
    fake_client.get_user.return_value = {"id": 123}
    fake_client.get_lists.return_value = []
    fake_client.get_favorites.return_value = []
    service = RecommendationService(settings, workspace_loader=loader, client_factory=lambda: fake_client)
    return settings, service, workspaces, loader, fake_client


@pytest.fixture
def client(serving):
    settings, service, *_ = serving
    with TestClient(create_app(settings, service)) as client:
        yield client


def post(client, payload, path=HISTORY):
    return client.post(path, json=payload, headers=HEADERS)


def test_health_readiness_and_openapi_are_local(client, serving):
    _, _, _, loader, fake = serving
    assert client.get("/health").json() == {"status": "ok"}
    loader.assert_not_called()
    assert client.get("/ready").json() == {"status": "ready", "model_version": "10k"}
    assert client.get("/ready").status_code == 200
    loader.assert_called_once()
    fake.get_user.assert_not_called()
    schema = client.get("/openapi.json").json()
    assert HISTORY in schema["paths"] and NICKNAME in schema["paths"]
    assert schema["components"]["securitySchemes"]["APIKeyHeader"]["in"] == "header"
    assert schema["paths"][HISTORY]["post"]["responses"]["422"]["content"]["application/json"]["schema"]["$ref"].endswith("ErrorResponse")
    assert client.get("/docs").status_code == 200


@pytest.mark.parametrize("items,positives", [
    ([{"mal_id": 101, "status": "completed"}], 1),
    ([{"mal_id": 101, "status": "completed", "rating": 0}], 1),
    ([{"mal_id": 103, "rating": 5}], 1),
    ([{"mal_id": 103, "is_favorite": True}], 1),
    ([{"mal_id": 103, "status": "planned", "rating": 10, "is_favorite": True}], 0),
    ([{"mal_id": 103, "status": "dropped", "rating": 10, "is_favorite": True}], 0),
    ([{"mal_id": 103, "rating": 0}], 0),
    ([{"mal_id": 9999999, "status": "completed"}], 0),
    ([], 0),
])
def test_existing_signal_semantics_and_known_exclusion(client, items, positives):
    response = post(client, {"items": items, "top_k": 15})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["diagnostics"]["matched_positive_items"] == positives
    assert body["diagnostics"]["used_fallback"] == (positives == 0)
    assert body["diagnostics"]["score_type"] == ("als" if positives else "popularity_count")
    assert not {i["mal_id"] for i in items} & {i["mal_id"] for i in body["recommendations"]}
    assert body["returned_count"] < 15 and body["diagnostics"]["partial_top_k"]
    assert body["diagnostics"]["franchise_mapping_complete"] is False
    assert all(i["yummyanime_id"] is None for i in body["recommendations"])
    assert response.headers["cache-control"] == "no-store"


def test_duplicates_unrated_unknown_and_nullable_titles(client):
    item = {"mal_id": 103, "status": "completed", "rating": None}
    body = post(client, {"items": [item, item, {"mal_id": 999999999}]}).json()
    assert body["diagnostics"]["duplicate_items"] == 1
    assert body["diagnostics"]["matched_positive_items"] == 1
    assert body["diagnostics"]["unknown_mal_items"] == 1
    empty = post(client, {"items": []}).json()
    first = next(i for i in empty["recommendations"] if i["mal_id"] == 101)
    assert first["title_en"] == "English 0" and first["title_ru"] == "Русское название"
    assert any(i["title_ru"] is None for i in empty["recommendations"])


@pytest.mark.parametrize("payload", [
    {"items": [], "top_k": 0}, {"items": [], "top_k": 101}, {"items": [], "top_k": True},
    {"items": [], "top_k": "15"}, {"items": [{"mal_id": True}]},
    {"items": [{"mal_id": 0}]}, {"items": [{"mal_id": 1.5}]},
    {"items": [{"mal_id": "101"}]}, {"items": [{"mal_id": 101, "rating": True}]},
    {"items": [{"mal_id": 101, "rating": 11}]},
    {"items": [{"mal_id": 101, "is_favorite": "true"}]},
    {"items": [{"mal_id": 101, "status": "not_a_status"}]},
    {"items": [{"mal_id": 101}, {"mal_id": 101, "status": "completed"}]},
    {"items": [], "model_version": "../../secret"}, {"items": [], "unexpected": "private value"},
])
def test_validation_errors_are_uniform_and_do_not_echo_input(client, payload):
    response = post(client, payload)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"
    assert "private value" not in response.text and "input" not in response.json()["error"]
    assert KEY not in response.text


@pytest.mark.parametrize("nickname", ["", " ", "../profile", "a/b", "a?token=secret", "a\nuser", ".", "x" * 65])
def test_invalid_nickname(client, nickname):
    assert post(client, {"nickname": nickname}, NICKNAME).status_code == 422


def test_identical_pipeline_ids_ranks_scores_and_franchise_rules(client, serving):
    _, _, workspaces, _, _ = serving
    payload = {"items": [{"mal_id": 101, "status": "completed"}], "top_k": 5}
    parsed = HistoryRequest(**payload)
    expected = profile_from_history(workspaces["10k"], supplied_history(parsed.items), 5)["recommendations"]
    actual = post(client, payload).json()
    assert [r["mal_id"] for r in actual["recommendations"]] == expected.myanimelist_id.tolist()
    assert [r["rank"] for r in actual["recommendations"]] == expected["rank"].tolist()
    np.testing.assert_allclose([r["score"] for r in actual["recommendations"]], expected.score, atol=1e-6, rtol=1e-5)
    assert 101 not in {r["mal_id"] for r in actual["recommendations"]}
    empty = post(client, {"items": []}).json()
    assert 102 not in {r["mal_id"] for r in empty["recommendations"]}  # no predecessor completed


def test_models_cache_correct_versions_and_missing_does_not_fallback(client, serving):
    settings, service, workspaces, loader, fake = serving
    for version in ("1k", "10k", "5k", "1k"):
        response = post(client, {"items": [], "model_version": version})
        assert response.json()["model_version"] == version
    assert loader.call_count == 3
    fake.get_user.assert_not_called()
    assert post(client, {"items": [], "model_version": "20k"}).status_code == 400
    restricted = replace(settings, allowed_versions=("10k",))
    with TestClient(create_app(restricted, RecommendationService(restricted, workspace_loader=loader))) as c:
        assert post(c, {"items": [], "model_version": "5k"}).status_code == 400
    for failure in (FileNotFoundError("C:/private/model"), DataValidationError("fingerprint C:/private/path")):
        broken = RecommendationService(settings, workspace_loader=Mock(side_effect=failure))
        with TestClient(create_app(settings, broken)) as c:
            response = post(c, {"items": []})
            assert response.status_code == 503 and "private" not in response.text
            assert c.get("/health").status_code == 200 and c.get("/ready").status_code == 503


def test_nickname_uses_three_explicit_calls_without_title_or_discovery(client, serving):
    fake = serving[-1]
    fake.get_lists.return_value = [{"anime_id": 901, "remote_ids": {"myanimelist_id": 101},
        "user": {"rating": 0, "list": {"list": {"id": 2}, "is_fav": False}}}]
    response = post(client, {"nickname": "Synthetic_User"}, NICKNAME)
    assert response.status_code == 200 and response.json()["diagnostics"]["matched_positive_items"] == 1
    fake.get_user.assert_called_once_with("Synthetic_User")
    fake.get_lists.assert_called_once_with(123)
    fake.get_favorites.assert_called_once_with(123)
    assert len(fake.method_calls) == 3
    service = serving[1]
    assert set(service.__dict__) == {"settings", "_workspace_loader", "_client_factory", "_registry", "_workspaces", "_lock"}


@pytest.mark.parametrize("error,status,code", [
    (YummyAnimeError("private provider body", 404), 404, "PROFILE_NOT_FOUND"),
    (YummyAnimeError("private provider body", 502), 503, "PROFILE_UNAVAILABLE"),
    (YummyAnimeError("private provider body", 429), 503, "PROFILE_UNAVAILABLE"),
    (YummyAnimeError("private provider body", 403), 502, "PROFILE_PROVIDER_ERROR"),
    (YummyAnimeNetworkError("private transport"), 503, "PROFILE_UNAVAILABLE"),
    (YummyAnimeTimeoutError("private timeout"), 504, "PROFILE_TIMEOUT"),
])
def test_provider_failures_are_not_fake_success(client, serving, error, status, code):
    serving[-1].get_user.side_effect = error
    response = post(client, {"nickname": "Synthetic_User"}, NICKNAME)
    assert response.status_code == status and response.json()["error"]["code"] == code
    assert "private" not in response.text
    serving[-1].get_lists.assert_not_called()


def test_auth_body_limits_chunked_encoding_and_error_privacy(client, serving, caplog):
    settings, service, *_ = serving
    assert client.post(HISTORY, json={"items": []}).status_code == 401
    assert client.post(HISTORY + "?api_key=" + KEY, json={"items": []}).status_code == 401
    assert client.post(HISTORY, json={"items": []}, headers={"X-API-Key": "wrong"}).status_code == 401
    assert post(client, {"items": []}).status_code == 200
    small = replace(settings, max_body_bytes=64)
    with TestClient(create_app(small, service)) as c:
        assert c.post(HISTORY, content=b"x" * 65, headers=HEADERS).status_code == 413
        streamed = c.post(HISTORY, content=iter([b"x" * 32, b"x" * 33]), headers=HEADERS)
        assert streamed.status_code == 413
        assert c.post(HISTORY, content=b"{}", headers={**HEADERS, "Content-Encoding": "gzip"}).status_code == 415
    assert KEY not in caplog.text
    assert "Synthetic_User" not in caplog.text
    no_key = replace(settings, api_key=None)
    with TestClient(create_app(no_key, service)) as c:
        assert post(c, {"items": []}).status_code == 503
        assert c.get("/ready").status_code == 503
    disabled = replace(no_key, auth_required=False)
    with TestClient(create_app(disabled, service)) as c:
        assert c.post(HISTORY, json={"items": []}).status_code == 200


def test_actual_client_has_finite_timeout_and_public_header_only(monkeypatch):
    import requests
    client = YummyAnimeClient("synthetic-public-token", timeout=(1, 2))
    monkeypatch.setattr(requests, "get", Mock(side_effect=requests.Timeout("secret timeout URL")))
    with pytest.raises(YummyAnimeTimeoutError, match="details omitted"):
        client.get_user("Synthetic_User")
    kwargs = requests.get.call_args.kwargs
    assert kwargs["timeout"] == (1, 2) and not kwargs["allow_redirects"]
    assert "Authorization" not in kwargs["headers"]


def test_all_known_items_missing_metadata_and_configured_limits(serving):
    settings, service, workspaces, _, _ = serving
    workspaces["10k"].franchise_config = None
    workspaces["10k"].franchise_mapping = None
    with TestClient(create_app(settings, service)) as c:
        response = post(c, {"items": [{"mal_id": i, "status": "planned"} for i in range(101, 109)]})
        assert response.status_code == 200
        assert response.json()["returned_count"] == 0
        assert response.json()["diagnostics"]["franchise_covered_items"] == 0
        assert response.json()["diagnostics"]["used_fallback"]
        assert c.options(HISTORY, headers={"Origin": "https://example.invalid"}).headers.get("access-control-allow-origin") is None
    limited = replace(settings, max_top_k=5, max_history_items=1)
    limited_service = RecommendationService(limited, workspace_loader=service._workspace_loader)
    with TestClient(create_app(limited, limited_service)) as c:
        assert post(c, {"items": [], "top_k": 6}).status_code == 422
        assert post(c, {"items": [{"mal_id": 101}, {"mal_id": 102}], "top_k": 5}).status_code == 422
        raw = c.post(HISTORY, content=b'{"items":[{"mal_id":101,"rating":NaN}]}',
                     headers={**HEADERS, "Content-Type": "application/json"})
        assert raw.status_code == 422 and "NaN" not in raw.text


def test_real_registry_fingerprint_failure_returns_safe_service_error(serving):
    from anime_recommender.artifact_io import save_models
    settings, _, workspaces, _, _ = serving
    bundle = workspaces["10k"].bundle
    bundle.metadata.update(format_version=1, dataset_config={},
                           training_config={"als": {"factors": 2, "regularization": .1}})
    path = settings.root / "artifacts/models/10k"
    save_models(bundle, path)
    registry_path = settings.root / "configs/model_versions.json"
    config = json.loads(registry_path.read_text())
    config["versions"]["10k"]["mapping_fingerprint"] = "different-vocabulary"
    registry_path.write_text(json.dumps(config))
    with TestClient(create_app(settings)) as c:
        response = post(c, {"items": []})
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "MODEL_INCOMPATIBLE"
        assert str(settings.root) not in response.text


def test_api_import_isolated_from_training_evaluation_and_discovery():
    code = '''import importlib.abc,sys
class Guard(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname.startswith(("anime_recommender.training","anime_recommender.evaluation","anime_recommender.ingestion.viewing_order_metadata")):
   raise AssertionError("Forbidden API import: "+fullname)
sys.meta_path.insert(0,Guard())
import requests
requests.sessions.Session.request=lambda *a,**k: (_ for _ in ()).throw(AssertionError("No network"))
from anime_recommender.api.app import create_app
from anime_recommender.api.settings import APISettings
from fastapi.testclient import TestClient
with TestClient(create_app(APISettings(api_key="synthetic-only"))) as c:
 assert c.get("/health").status_code==200
'''
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=40)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("version", ["1k", "5k", "10k"])
def test_real_bundles_http_parity_without_network_dataset_reads_or_writes(version, monkeypatch):
    from anime_recommender.inference.model_versions import load_version_workspace
    from anime_recommender.preprocessing.profile_signals import normalize_profile_history
    config = json.loads((ROOT / "configs/model_versions.json").read_text())
    if not (ROOT / config["versions"][version]["model_dir"] / "metadata.json").is_file():
        pytest.skip("Optional real bundle absent; no download or fit")
    monkeypatch.setattr("requests.sessions.Session.request", Mock(side_effect=AssertionError("No HTTP")))
    monkeypatch.setattr(AlternatingLeastSquares, "fit", Mock(side_effect=AssertionError("No fit")))
    original_open = Path.open
    def guarded_open(path, mode="r", *args, **kwargs):
        assert not any(m in mode for m in ("w", "a", "+", "x")), "API wrote a file"
        if path.resolve().is_relative_to(ROOT / "data"):
            assert not path.name.startswith(("train_", "validation_", "test_", "sample_interactions", "clean_interactions"))
        return original_open(path, mode, *args, **kwargs)
    monkeypatch.setattr(Path, "open", guarded_open)
    monkeypatch.setattr(pd.DataFrame, "to_parquet", Mock(side_effect=AssertionError("No persistence")))
    workspace = load_version_workspace(ROOT, version)
    payload = {"model_version": version, "top_k": 15, "items": [
        {"mal_id": 16498, "status": "completed"},
        {"mal_id": 25777, "status": "planned", "rating": 10},
        {"mal_id": 35760, "status": "watching", "is_favorite": True}]}
    raw = [{"anime_id": 900001 + i, "remote_ids": {"myanimelist_id": row["mal_id"]},
            "user": {"rating": row.get("rating"), "list": {"list": {"id": status},
                         "is_fav": row.get("is_favorite", False)}}}
           for i, (row, status) in enumerate(zip(payload["items"], [2, 1, 0]))]
    expected = profile_from_history(workspace, {"history": normalize_profile_history(raw, []),
                                               "requests": pd.DataFrame()}, 15)["recommendations"]
    settings = APISettings(root=ROOT, api_key=KEY)
    with TestClient(create_app(settings)) as client:
        # TestClient's in-memory transport is already initialized: block actual
        # socket/DNS access during the entire real model-loading HTTP request.
        with monkeypatch.context() as network:
            network.setattr(socket.socket, "connect", Mock(side_effect=AssertionError("No sockets")))
            network.setattr(socket, "getaddrinfo", Mock(side_effect=AssertionError("No DNS")))
            response = post(client, payload)
        assert response.status_code == 200, response.text
        actual = response.json()["recommendations"]
        assert [r["mal_id"] for r in actual] == expected.myanimelist_id.tolist()
        assert [r["rank"] for r in actual] == expected["rank"].tolist()
        np.testing.assert_allclose([r["score"] for r in actual], expected.score, atol=1e-6, rtol=1e-5)
