"""Public errors contain curated messages, never exception text or request data."""
from pydantic import BaseModel, Field


class ErrorDetail(BaseModel):
    field: str
    type: str


class ErrorBody(BaseModel):
    code: str
    message: str
    details: list[ErrorDetail] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    error: ErrorBody


class ServiceError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(code)
        self.status = status
        self.code = code
        self.message = message


def error_payload(code, message, details=()):
    return ErrorResponse(error=ErrorBody(code=code, message=message,
                                       details=list(details))).model_dump()
