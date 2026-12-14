"""ASGI entrypoint wiring live dependencies into the FastAPI app."""

from fastapi import FastAPI

from docucite.api.main import create_app
from docucite.application.bootstrap import build_dependencies
from docucite.config import get_settings


def build_app() -> FastAPI:  # pragma: no cover - IO wiring
    app = create_app()

    @app.on_event("startup")
    async def _startup() -> None:
        app.state.dependencies = await build_dependencies(get_settings())

    @app.on_event("shutdown")
    async def _shutdown() -> None:
        dependencies = getattr(app.state, "dependencies", None)
        if dependencies is not None:
            await dependencies.close()

    return app


app = build_app()
