import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.router import api_router
from app.api.v2 import api_v2_router
from app.core.config import settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging
from app.core.logging.middleware import LoggedAPI, log_request_start

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Application lifecycle"""

    configure_logging()
    logger.info("API started", extra={"phase": "success"})
    try:
        yield
    finally:
        logger.info("API stopped")


app = LoggedAPI(
    dependencies=[Depends(log_request_start)],
    title=settings.app_name,
    debug=settings.app_debug,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID", "X-Flow-ID"],
)

register_exception_handlers(app)

app.include_router(api_router, prefix=settings.api_v1_prefix)
app.include_router(api_v2_router, prefix=settings.api_v2_prefix)


@app.get("/", tags=["Root"])
async def root() -> dict[str, str]:
    """root endpoint"""
    return {
        "message": f"Welcome to {settings.app_name}",
    }


@app.get("/health", tags=["Health"])
async def health() -> dict[str, str]:
    """health check endpoint"""
    return {
        "status": "healthy",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000, reload=True)
