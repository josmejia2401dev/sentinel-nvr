import mimetypes
import os
import signal
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional
from fastapi import APIRouter, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from api.routes_auth import router as auth_router
from api.routes_cameras import router as cameras_router
from api.routes_events import router as events_router
from api.routes_profiles import router as profiles_router
from api.routes_ptz import router as ptz_router
from auth.session_manager import SessionManager
from core.config import (
    API_PREFIX,
    CORS_ALLOW_ORIGINS,
    CORS_ALLOW_ORIGIN_REGEX,
    LEGACY_API_PREFIX,
    LEGACY_MEDIA_PREFIX,
    MEDIA_PREFIX,
    STREAM_QUALITY_PROFILES,
)
from core.nvr_orchestrator import NVROrchestrator

mimetypes.add_type("video/mp4", ".mp4")


def _build_api_bundle(prefix: str) -> APIRouter:
    bundle = APIRouter(prefix=prefix)

    @bundle.get("/health", tags=["Sistema"])
    def health():
        return {
            "status": "ok",
            "api_prefix": API_PREFIX,
            "stream_profiles": list(STREAM_QUALITY_PROFILES.keys()),
        }

    bundle.include_router(auth_router)
    bundle.include_router(cameras_router)
    bundle.include_router(events_router)
    bundle.include_router(ptz_router)
    bundle.include_router(profiles_router)
    return bundle


def create_app(
    nvr_instance: Optional[NVROrchestrator] = None,
    session_mgr_instance: Optional[SessionManager] = None,
    enable_signals: bool = True,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if nvr_instance is not None:
            app.state.nvr = nvr_instance
            app.state.session_mgr = session_mgr_instance or SessionManager(
                app.state.nvr.settings, app.state.nvr.conn_mgr
            )
            yield
            return

        app.state.nvr = NVROrchestrator()
        app.state.session_mgr = session_mgr_instance or SessionManager(
            app.state.nvr.settings, app.state.nvr.conn_mgr
        )
        app.state.nvr.start()

        if enable_signals:
            def exit_clean():
                app.state.nvr.shutdown()
                os._exit(0)

            def on_sig(s, f):
                app.state.nvr.is_stopping = True
                threading.Thread(target=exit_clean, daemon=True).start()

            signal.signal(signal.SIGINT, on_sig)
            signal.signal(signal.SIGTERM, on_sig)

        yield
        app.state.nvr.shutdown()

    app = FastAPI(title="Sentinel NVR API", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ALLOW_ORIGINS,
        allow_origin_regex=CORS_ALLOW_ORIGIN_REGEX,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    for d in ["storage/snapshots", "storage/clips", "storage/models", "storage/faces/thumbs"]:
        Path(d).mkdir(parents=True, exist_ok=True)

    # Media montado bajo prefijo principal (/api/v1/sentinel/media) y alias legacy (/media)
    app.mount(MEDIA_PREFIX, StaticFiles(directory="storage"), name="sentinel_media")
    app.mount(LEGACY_MEDIA_PREFIX, StaticFiles(directory="storage"), name="media")

    # API montada bajo prefijo principal (/api/v1/sentinel) y alias legacy (/api)
    app.include_router(_build_api_bundle(API_PREFIX))
    if LEGACY_API_PREFIX != API_PREFIX:
        app.include_router(_build_api_bundle(LEGACY_API_PREFIX))

    public_paths = {
        f"{API_PREFIX}/auth/login",
        f"{LEGACY_API_PREFIX}/auth/login",
        f"{API_PREFIX}/health",
        f"{LEGACY_API_PREFIX}/health",
    }
    protected_prefixes = (
        f"{API_PREFIX}/",
        f"{LEGACY_API_PREFIX}/",
        f"{MEDIA_PREFIX}/",
        f"{LEGACY_MEDIA_PREFIX}/",
    )

    @app.middleware("http")
    async def auth_middleware(r: Request, call_next):
        if r.method == "OPTIONS" or r.url.path in public_paths:
            return await call_next(r)

        if r.url.path.startswith(protected_prefixes):
            if r.app.state.session_mgr.enabled and not r.app.state.session_mgr.validate_token(
                r.cookies.get("session")
            ):
                return JSONResponse({"detail": "No autenticado"}, status_code=401)
        return await call_next(r)

    angular_dist = Path("web/dist/sentinel-ui/browser")
    if angular_dist.exists():
        app.mount("/", StaticFiles(directory=str(angular_dist), html=True), name="spa")

        @app.exception_handler(404)
        async def spa_fallback(request: Request, exc):
            if not request.url.path.startswith(protected_prefixes):
                return FileResponse(angular_dist / "index.html")
            return JSONResponse({"detail": "Not Found"}, status_code=404)

    return app