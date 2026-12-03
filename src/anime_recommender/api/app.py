"""FastAPI transport. Importing this module never loads models or profiles."""
from fastapi import Depends, FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from starlette.exceptions import HTTPException

from anime_recommender.api.errors import ErrorResponse, ServiceError, error_payload
from anime_recommender.api.middleware import RequestGuard
from anime_recommender.api.schemas import (
    HealthResponse, HistoryRequest, NicknameRequest, ReadyResponse, RecommendationResponse,
)
from anime_recommender.api.service import RecommendationService
from anime_recommender.api.settings import APISettings

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
ERROR_CODES = (400, 401, 404, 405, 413, 415, 422, 500, 502, 503, 504)


def create_app(settings=None, service=None):
    settings = settings or APISettings.from_environment()
    service = service or RecommendationService(settings)
    app = FastAPI(title="Anime Recommendation Engine", version="1.0.0", debug=False,
                  responses={code: {"model": ErrorResponse} for code in ERROR_CODES})
    app.state.recommendation_service = service
    app.add_middleware(RequestGuard, settings=settings)

    @app.exception_handler(ServiceError)
    async def service_error(request, error):
        return JSONResponse(error_payload(error.code, error.message), status_code=error.status)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, error):
        # No input/ctx or validator messages: these can include keys/profile data.
        fields = {"body", "items", "nickname", "model_version", "top_k", "mal_id", "status", "rating", "is_favorite"}
        details = [{"field": ".".join(str(v) if isinstance(v, int) or v in fields else "unknown_field"
                                      for v in issue["loc"]), "type": issue["type"]}
                   for issue in error.errors()]
        return JSONResponse(error_payload("VALIDATION_ERROR", "Request validation failed.", details), status_code=422)

    @app.exception_handler(HTTPException)
    async def http_error(request, error):
        return JSONResponse(error_payload("HTTP_ERROR", "HTTP request could not be handled."), status_code=error.status_code)

    @app.get("/health", response_model=HealthResponse)
    def health():
        return HealthResponse()

    @app.get("/ready", response_model=ReadyResponse)
    def ready():
        if settings.auth_required and not settings.api_key:
            raise ServiceError(503, "AUTH_NOT_CONFIGURED", "Service authentication is not configured.")
        return ReadyResponse(model_version=service.ready())

    @app.post("/v1/recommendations/from-history", response_model=RecommendationResponse,
              dependencies=[Depends(api_key_header)])
    def from_history(payload: HistoryRequest):
        return service.from_history(payload)

    @app.post("/v1/recommendations/by-nickname", response_model=RecommendationResponse,
              dependencies=[Depends(api_key_header)])
    def by_nickname(payload: NicknameRequest):
        return service.by_nickname(payload)

    return app


app = create_app()
