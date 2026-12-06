"""
Pawnder (PressureLab) - FastAPI Main Application
"""
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.api.routes.ops import router as ops_router
from src.api.routes.practice import router as practice_router
from src.api.routes.scenario import router as scenario_router
from src.api.routes.user import router as user_router
from src.config import settings
from src.monitoring import prom

logger = logging.getLogger("pawnder")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Register the DVC checkpoint as champion v1 on first boot, then start the
    # watcher that hot-reloads the champion and tracks retraining runs.
    from src.registry.model_registry import get_registry
    from src.retraining.controller import watcher

    try:
        get_registry().bootstrap()
    except Exception as exc:  # pragma: no cover
        logger.warning("Registry bootstrap failed: %s", exc)
    watcher.sync_champion()
    if not watcher.is_alive():
        watcher.start()
    yield
    watcher.stop()


app = FastAPI(
    title=settings.PROJECT_NAME,
    description="MLOps-driven chess practice predicting difficult scenarios from player game history.",
    version="2.0.0",
    lifespan=lifespan,
)

# Enable CORS for local & frontend UI interactions
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,  # wildcard origins cannot be combined with credentials
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def prometheus_middleware(request: Request, call_next):
    """Latency + error-rate metrics per route template (not per raw URL)."""
    if request.url.path == "/metrics":
        return await call_next(request)
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    except Exception:
        logger.exception("Unhandled error on %s", request.url.path)
        return JSONResponse({"detail": "internal server error"}, status_code=500)
    finally:
        route = request.scope.get("route")
        label = getattr(route, "path", None) or "unmatched"
        # Routes of prefixed routers report their path without the /api prefix.
        if label != "unmatched" and request.url.path.startswith(settings.API_PREFIX) \
                and not label.startswith(settings.API_PREFIX):
            label = settings.API_PREFIX + label
        prom.HTTP_LATENCY.labels(request.method, label).observe(time.perf_counter() - start)
        prom.HTTP_REQUESTS.labels(request.method, label, str(status)).inc()
        if status >= 500:
            prom.HTTP_ERRORS.labels(label).inc()


# Register routers
app.include_router(user_router, prefix=settings.API_PREFIX)
app.include_router(scenario_router, prefix=settings.API_PREFIX)
app.include_router(practice_router, prefix=settings.API_PREFIX)
app.include_router(ops_router)


@app.get("/health")
def healthcheck():
    """Healthcheck endpoint for Docker, CloudWatch, and ALB."""
    from src.registry.model_registry import get_registry

    return {
        "status": "healthy",
        "service": "Pawnder API",
        "version": "2.0.0",
        "champion_version": get_registry().champion_version(),
    }


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
