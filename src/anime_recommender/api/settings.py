"""Explicit API configuration; secrets never appear in dataclass repr."""
from dataclasses import dataclass, field
import math
import os
from pathlib import Path

from dotenv import dotenv_values


@dataclass(frozen=True)
class APISettings:
    root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[3])
    api_key: str | None = field(default=None, repr=False)
    auth_required: bool = True
    allowed_versions: tuple[str, ...] = ("1k", "5k", "10k")
    max_body_bytes: int = 262_144
    max_top_k: int = 100
    max_history_items: int = 2000
    application_token: str | None = field(default=None, repr=False)
    connect_timeout: float = 3.05
    read_timeout: float = 10.0

    def __post_init__(self):
        if (not self.allowed_versions or len(set(self.allowed_versions)) != len(self.allowed_versions)
                or any(not isinstance(v, str) or not v.strip() for v in self.allowed_versions)):
            raise ValueError("Invalid API allowed model versions")
        if (type(self.max_body_bytes) is not int or self.max_body_bytes < 1
                or type(self.max_top_k) is not int or not 1 <= self.max_top_k <= 100
                or type(self.max_history_items) is not int or not 1 <= self.max_history_items <= 2000):
            raise ValueError("Invalid API request limits")
        if any(not math.isfinite(v) or v <= 0 for v in (self.connect_timeout, self.read_timeout)):
            raise ValueError("API timeouts must be positive finite numbers")
        if self.api_key is not None and not self.api_key.strip():
            raise ValueError("Service key cannot be blank")

    @classmethod
    def from_environment(cls):
        root = Path(os.environ.get("ARE_PROJECT_ROOT", Path(__file__).resolve().parents[3])).resolve()
        values = {**dotenv_values(root / ".env"), **os.environ}
        auth = values.get("ARE_API_AUTH_REQUIRED", "true").lower()
        if auth not in ("true", "false"):
            raise ValueError("ARE_API_AUTH_REQUIRED must be true or false")
        return cls(root=root, api_key=values.get("ARE_API_KEY") or None,
            auth_required=auth == "true",
            allowed_versions=tuple(v.strip() for v in values.get("ARE_API_MODEL_VERSIONS", "1k,5k,10k").split(",")),
            max_body_bytes=int(values.get("ARE_API_MAX_BODY_BYTES", "262144")),
            max_top_k=int(values.get("ARE_API_MAX_TOP_K", "100")),
            max_history_items=int(values.get("ARE_API_MAX_HISTORY_ITEMS", "2000")),
            application_token=values.get("YUMMYANIME_APPLICATION_TOKEN") or None,
            connect_timeout=float(values.get("ARE_YUMMY_CONNECT_TIMEOUT", "3.05")),
            read_timeout=float(values.get("ARE_YUMMY_READ_TIMEOUT", "10")))
