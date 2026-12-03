"""Read-only local API latency measurement. Synthetic histories; no real training.

Optional --nickname performs one explicitly requested profile fetch (at most
three YummyAnime requests, no retries). Only aggregates and HTTP statuses print.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import secrets
from time import perf_counter

import numpy as np
from fastapi.testclient import TestClient

from anime_recommender.api.app import create_app
from anime_recommender.api.history import supplied_history
from anime_recommender.api.schemas import HistoryRequest
from anime_recommender.api.service import RecommendationService
from anime_recommender.api.settings import APISettings
from anime_recommender.ingestion.yummyanime import YummyAnimeClient
from anime_recommender.preprocessing.profile_signals import prepare_profile_signals


def timed(call):
    start = perf_counter()
    result = call()
    return result, (perf_counter() - start) * 1000


def distribution(call, repeats):
    values = [timed(call)[1] for _ in range(repeats)]
    return {"median_ms": float(np.median(values)), "p95_ms": float(np.percentile(values, 95))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nickname")
    args = parser.parse_args()
    settings = replace(APISettings.from_environment(), root=Path.cwd(), api_key=secrets.token_urlsafe(32), auth_required=True)
    if args.nickname and not settings.application_token:
        raise SystemExit("Public application token is required for --nickname")
    service = RecommendationService(settings)
    (version, workspace), load_ms = timed(service.workspace)
    headers = {"X-API-Key": settings.api_key}
    result = {"model_version": version, "repeats": 7, "model_workspace_load_ms": load_ms,
              "cold_definition": "empty process model cache; OS file cache not cleared", "histories": []}
    with TestClient(create_app(settings, service)) as client:
        for size in (0, 5, 50, 200):
            payload = {"items": [{"mal_id": int(mid), "status": "completed"}
                                 for mid in workspace.bundle.items.myanimelist_id.iloc[:size]], "top_k": 15}
            parsed = HistoryRequest(**payload)
            frame = supplied_history(parsed.items)["history"]
            signals = prepare_profile_signals(frame, workspace.catalog, workspace.bundle.items)
            recs = workspace.bundle.recommenders()
            def core():
                rec = recs["als"].recommend(signals.positive_ids, 15, seen_items=signals.seen_ids)
                return rec if rec.available else recs["popularity"].recommend(signals.positive_ids, 15, seen_items=signals.seen_ids)
            def request():
                response = client.post("/v1/recommendations/from-history", json=payload, headers=headers)
                if response.status_code != 200:
                    raise RuntimeError("Benchmark HTTP request failed")
                return response
            core()  # initialize lazy native caches before warm timings
            request()
            result["histories"].append({"items": size, "core_fold_in_ranking": distribution(core, 7),
                                         "warm_http": distribution(request, 7)})
    cold_service = RecommendationService(settings)
    with TestClient(create_app(settings, cold_service)) as client:
        response, cold_ms = timed(lambda: client.post("/v1/recommendations/from-history",
            json={"items": [{"mal_id": 16498, "status": "completed"}]}, headers=headers))
        result["cold_http_ms"] = cold_ms
        result["cold_http_status"] = response.status_code
    if args.nickname:
        clients = []
        def factory():
            if not settings.application_token:
                raise RuntimeError("Public token not configured")
            client = YummyAnimeClient(settings.application_token,
                                     timeout=(settings.connect_timeout, settings.read_timeout))
            clients.append(client)
            return client
        nickname_service = RecommendationService(settings, client_factory=factory,
            workspace_loader=lambda root, version: service.workspace(version)[1])
        with TestClient(create_app(settings, nickname_service)) as client:
            response, duration = timed(lambda: client.post("/v1/recommendations/by-nickname",
                json={"nickname": args.nickname}, headers=headers))
            result["nickname"] = {"http_status": response.status_code, "elapsed_ms": duration,
                                  "provider_requests": [entry for c in clients for entry in c.request_log]}
    else:
        result["nickname"] = {"status": "not requested; zero provider requests"}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
