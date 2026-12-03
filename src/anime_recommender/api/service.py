"""HTTP-facing orchestration over existing inference; cache models, never profiles."""
from threading import RLock

import pandas as pd

from anime_recommender.api.errors import ServiceError
from anime_recommender.api.history import supplied_history
from anime_recommender.api.schemas import Diagnostics, Recommendation, RecommendationResponse
from anime_recommender.contracts import DataValidationError
from anime_recommender.inference.model_versions import load_version_workspace, version_franchise_coverage
from anime_recommender.inference.recommendation_table import recommendation_table
from anime_recommender.ingestion.yummyanime import (
    YummyAnimeClient, YummyAnimeError, YummyAnimeNetworkError, YummyAnimeTimeoutError,
)
from anime_recommender.profile_service import fetch_profile_history, profile_from_history
from anime_recommender.registry.models import ModelRegistry


class RecommendationService:
    def __init__(self, settings, *, workspace_loader=load_version_workspace, client_factory=None):
        self.settings = settings
        self._workspace_loader = workspace_loader
        self._client_factory = client_factory or self._public_client
        self._registry = None
        self._workspaces = {}
        # Serialize native fold-in/cache initialization. External HTTP happens
        # outside this lock. No global ProfileSession or user-result cache.
        self._lock = RLock()

    def _public_client(self):
        if not self.settings.application_token:
            raise ServiceError(503, "PROFILE_ACCESS_NOT_CONFIGURED", "Public profile access is not configured.")
        return YummyAnimeClient(self.settings.application_token,
                               timeout=(self.settings.connect_timeout, self.settings.read_timeout))

    def workspace(self, requested=None):
        with self._lock:
            try:
                if self._registry is None:
                    self._registry = ModelRegistry(self.settings.root)
            except (OSError, ValueError, KeyError):
                raise ServiceError(503, "MODEL_REGISTRY_UNAVAILABLE", "Local model registry is unavailable.") from None
            version = self._registry.default_version if requested is None else requested
            if version not in self._registry.config["versions"] or version not in self.settings.allowed_versions:
                raise ServiceError(400 if requested is not None else 503,
                                   "MODEL_NOT_ALLOWED", "Selected model version is not available to this API.")
            if version not in self._workspaces:
                try:
                    self._workspaces[version] = self._workspace_loader(self.settings.root, version)
                except FileNotFoundError:
                    raise ServiceError(503, "MODEL_UNAVAILABLE", "Local inference artifacts are missing.") from None
                except (DataValidationError, OSError, ValueError, KeyError):
                    raise ServiceError(503, "MODEL_INCOMPATIBLE", "Local inference artifacts are unavailable or incompatible.") from None
            return version, self._workspaces[version]

    def ready(self):
        version, _ = self.workspace()
        return version

    def _validate_limits(self, request):
        if request.top_k > self.settings.max_top_k:
            raise ServiceError(422, "TOP_K_LIMIT", "top_k exceeds the configured API limit.")
        if hasattr(request, "items") and len(request.items) > self.settings.max_history_items:
            raise ServiceError(422, "HISTORY_LIMIT", "History exceeds the configured item limit.")

    def from_history(self, request):
        self._validate_limits(request)
        version, workspace = self.workspace(request.model_version)
        fetched = supplied_history(request.items)
        duplicates = len(request.items) - len(fetched["history"])
        return self._recommend(version, workspace, fetched, request.top_k, len(request.items), duplicates)

    def by_nickname(self, request):
        self._validate_limits(request)
        version, workspace = self.workspace(request.model_version)
        client = self._client_factory()
        try:
            fetched = fetch_profile_history(client, request.nickname)
        except YummyAnimeTimeoutError:
            raise ServiceError(504, "PROFILE_TIMEOUT", "Public profile provider timed out.") from None
        except YummyAnimeNetworkError:
            raise ServiceError(503, "PROFILE_UNAVAILABLE", "Public profile provider is unavailable.") from None
        except YummyAnimeError as error:
            if error.status == 404:
                raise ServiceError(404, "PROFILE_NOT_FOUND", "Public profile was not found.") from None
            if error.status in (429, 502, 503, 504):
                raise ServiceError(503, "PROFILE_UNAVAILABLE", "Public profile provider is unavailable.") from None
            raise ServiceError(502, "PROFILE_PROVIDER_ERROR", "Public profile provider rejected the request.") from None
        except (ValueError, TypeError, KeyError):
            raise ServiceError(502, "PROFILE_PROVIDER_ERROR", "Public profile provider returned invalid data.") from None
        return self._recommend(version, workspace, fetched, request.top_k, len(fetched["history"]), 0)

    def _recommend(self, version, workspace, fetched, top_k, count, duplicates):
        with self._lock:
            result = profile_from_history(workspace, fetched, top_k)
            coverage = version_franchise_coverage(workspace, version)
        return response_from_result(result, coverage, version, top_k, count, duplicates)


def _nullable_title(value):
    return value if isinstance(value, str) and value not in ("", "—") else None


def response_from_result(result, coverage, version, top_k, count, duplicates):
    recs = result["recommendations"]
    titles = recommendation_table(recs)
    recommendations = []
    for index, (_, row) in enumerate(recs.iterrows()):
        yummy = row.get("yummyanime_id")
        yummy = int(yummy) if pd.notna(yummy) and not isinstance(yummy, bool) and yummy > 0 else None
        recommendations.append(Recommendation(rank=int(row["rank"]), mal_id=int(row.myanimelist_id),
            yummyanime_id=yummy, title_en=_nullable_title(titles.iloc[index]["English Title"]),
            title_ru=_nullable_title(titles.iloc[index]["Russian Title"]), score=float(row.score)))
    signals = result["signals"]
    known = signals.frame.known_in_training
    unknown = int(signals.frame.loc[~known, "myanimelist_id"].dropna().nunique())
    complete = coverage["covered_candidate_share"] == 1.0 and not bool(coverage["warning"])
    warnings = [] if complete else ["FRANCHISE_MAPPING_INCOMPLETE"]
    if len(recommendations) < top_k:
        warnings.append("FEWER_THAN_TOP_K")
    if not signals.positive_ids:
        warnings.append("NO_WARM_POSITIVES")
    return RecommendationResponse(model_version=version, top_k=top_k, returned_count=len(recommendations),
        recommendations=recommendations, diagnostics=Diagnostics(input_items=count, duplicate_items=duplicates,
        matched_positive_items=len(signals.positive_ids), unknown_mal_items=unknown,
        used_fallback=bool(result["fallback"]), score_type="popularity_count" if result["fallback"] else "als",
        franchise_mapping_complete=complete, franchise_covered_items=int(coverage["covered_occurrences"]),
        franchise_catalog_items=int(coverage["train_items"]), partial_top_k=len(recommendations) < top_k,
        warnings=warnings))
