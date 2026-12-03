"""Bounded ASGI body reader and authentication before JSON parsing."""
from secrets import compare_digest

from starlette.datastructures import Headers
from starlette.responses import JSONResponse

from anime_recommender.api.errors import ServiceError, error_payload

RECOMMENDATION_PATHS = {"/v1/recommendations/from-history", "/v1/recommendations/by-nickname"}


def authorize(settings, key):
    if not settings.auth_required:
        return
    if not settings.api_key:
        raise ServiceError(503, "AUTH_NOT_CONFIGURED", "Service authentication is not configured.")
    if key is None or not compare_digest(key.encode("utf-8"), settings.api_key.encode("utf-8")):
        raise ServiceError(401, "UNAUTHORIZED", "A valid X-API-Key header is required.")


class RequestGuard:
    def __init__(self, app, settings):
        self.app, self.settings = app, settings

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = Headers(scope=scope)
        response_started = False

        async def private_send(message):
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
                message["headers"] = list(message["headers"]) + [(b"cache-control", b"no-store")]
            await send(message)

        try:
            if scope["path"] in RECOMMENDATION_PATHS and scope["method"] == "POST":
                authorize(self.settings, headers.get("x-api-key"))
            lengths = headers.getlist("content-length")
            if len(lengths) > 1 or (lengths and not lengths[0].isascii()) or (lengths and not lengths[0].isdecimal()):
                raise ServiceError(400, "INVALID_CONTENT_LENGTH", "Invalid Content-Length header.")
            if lengths and int(lengths[0]) > self.settings.max_body_bytes:
                raise ServiceError(413, "PAYLOAD_TOO_LARGE", "Request body exceeds the configured limit.")
            if headers.get("content-encoding", "identity").lower() != "identity":
                raise ServiceError(415, "UNSUPPORTED_ENCODING", "Compressed request bodies are not supported.")
            chunks, size = [], 0
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                block = message.get("body", b"")
                size += len(block)
                if size > self.settings.max_body_bytes:
                    raise ServiceError(413, "PAYLOAD_TOO_LARGE", "Request body exceeds the configured limit.")
                chunks.append(block)
                if not message.get("more_body", False):
                    break
            body = b"".join(chunks)
            delivered = False

            async def buffered_receive():
                nonlocal delivered
                if not delivered:
                    delivered = True
                    return {"type": "http.request", "body": body, "more_body": False}
                return await receive()

            await self.app(scope, buffered_receive, private_send)
        except ServiceError as error:
            if not response_started:
                await JSONResponse(error_payload(error.code, error.message), status_code=error.status)(scope, receive, private_send)
        except Exception:
            # Do not let malformed provider/model errors reach a traceback logger
            # with request locals. Public diagnostics never include exception text.
            if not response_started:
                await JSONResponse(error_payload("INTERNAL_ERROR", "Recommendation service failed."),
                                   status_code=500)(scope, receive, private_send)
