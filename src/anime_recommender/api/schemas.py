"""Versioned HTTP contract, independent of model fitting and source datasets."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, field_validator

PositiveID = Annotated[StrictInt, Field(gt=0, le=2**63 - 1)]
Status = Literal["watching", "planned", "completed", "dropped", "on_hold", "unknown"]


class RequestOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_version: Annotated[str, Field(strict=True, min_length=1, max_length=64,
                                       pattern=r"^[A-Za-z0-9_.-]+$")] | None = None
    top_k: Annotated[StrictInt, Field(ge=1, le=100)] = 15


class NicknameRequest(RequestOptions):
    nickname: Annotated[str, Field(strict=True, min_length=1, max_length=64)]

    @field_validator("nickname")
    @classmethod
    def valid_nickname(cls, value):
        value = value.strip()
        if (not value or not (value[0].isalnum() or value[0] == "_")
                or not all(c.isalnum() or c in "_.-" for c in value)):
            raise ValueError("Nickname must contain letters, digits, underscores, dots or hyphens")
        return value


class HistoryItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mal_id: PositiveID = Field(description="MyAnimeList ID, not YummyAnime or internal dataset ID.")
    status: Status | None = None
    rating: Annotated[float, Field(strict=True, ge=0, le=10, allow_inf_nan=False)] | None = None
    is_favorite: StrictBool = False


class HistoryRequest(RequestOptions):
    items: Annotated[list[HistoryItem], Field(max_length=2000)]

    @field_validator("items")
    @classmethod
    def consistent_duplicates(cls, items):
        seen = {}
        for item in items:
            previous = seen.setdefault(item.mal_id, item)
            if previous != item:
                raise ValueError("Conflicting duplicate MAL entries")
        return items


class Recommendation(BaseModel):
    rank: PositiveID
    mal_id: PositiveID
    yummyanime_id: PositiveID | None = None
    title_en: str | None = None
    title_ru: str | None = None
    score: Annotated[float, Field(allow_inf_nan=False,
        description="Raw score; see diagnostics.score_type. ALS affinity is not a probability.")]


class Diagnostics(BaseModel):
    input_items: int
    duplicate_items: int
    matched_positive_items: int
    unknown_mal_items: int
    used_fallback: bool
    score_type: Literal["als", "popularity_count"]
    franchise_mapping_complete: bool
    franchise_covered_items: int
    franchise_catalog_items: int
    partial_top_k: bool
    warnings: list[str]


class RecommendationResponse(BaseModel):
    model_version: str
    top_k: int
    returned_count: int
    recommendations: list[Recommendation]
    diagnostics: Diagnostics


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ReadyResponse(BaseModel):
    status: Literal["ready"] = "ready"
    model_version: str
