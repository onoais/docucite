"""Shared response envelope and error handling for the HTTP API."""

from typing import Generic, TypeVar

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from docucite.domain.errors import DocuCiteError, NotFound, UnsupportedMimeType

T = TypeVar("T")


class Envelope(BaseModel, Generic[T]):
    success: bool = True
    data: T | None = None
    error: str | None = None


class ErrorBody(BaseModel):
    code: str
    message: str


_STATUS_BY_ERROR = {
    NotFound: 404,
    UnsupportedMimeType: 415,
}


def error_response(code: str, message: str, status: int) -> JSONResponse:
    envelope = Envelope[ErrorBody](success=False, data=ErrorBody(code=code, message=message))
    return JSONResponse(status_code=status, content=envelope.model_dump())


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(DocuCiteError)
    async def handle_domain_error(request: Request, exc: DocuCiteError) -> JSONResponse:
        status = next(
            (code for kind, code in _STATUS_BY_ERROR.items() if isinstance(exc, kind)), 400
        )
        return error_response(type(exc).__name__, str(exc), status)

    @app.exception_handler(ValueError)
    async def handle_value_error(request: Request, exc: ValueError) -> JSONResponse:
        return error_response("ValueError", str(exc), 422)
