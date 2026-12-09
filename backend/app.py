"""FastAPI + WebSocket server for the local eye-tracking keyboard prototype."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.camera import EyeTrackingEngine
from backend.config import DEFAULT_TARGET_FPS, FRONTEND_DIR

logger = logging.getLogger(__name__)


class CalibrationPointRequest(BaseModel):
    target_x: float = Field(..., ge=0.0, le=1.0)
    target_y: float = Field(..., ge=0.0, le=1.0)
    point_id: Optional[str] = None
    collecting: bool = True
    is_head_sweep: bool = False


class ConfigUpdateRequest(BaseModel):
    min_cutoff: Optional[float] = Field(default=None, gt=0.0, le=20.0)
    beta: Optional[float] = Field(default=None, ge=0.0, le=5.0)
    d_cutoff: Optional[float] = Field(default=None, gt=0.0, le=20.0)
    blink_threshold: Optional[float] = Field(default=None, ge=0.05, le=0.95)
    thumbnail_enabled: Optional[bool] = None


def create_app(
    engine: Optional[EyeTrackingEngine] = None,
    auto_start_camera: bool = True,
    ws_hz: float = float(DEFAULT_TARGET_FPS),
) -> FastAPI:
    """Create and configure the FastAPI application.

    Accepts an optional pre-configured ``EyeTrackingEngine`` and
    ``auto_start_camera=False`` for deterministic automated testing.
    """
    tracking_engine = engine or EyeTrackingEngine()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if auto_start_camera:
            tracking_engine.start()
        try:
            yield
        finally:
            if auto_start_camera:
                tracking_engine.stop()

    app = FastAPI(
        title="Local Webcam Eye-Tracking Keyboard",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.engine = tracking_engine

    # --- REST API endpoints ---

    @app.get("/api/health")
    async def get_health() -> dict[str, Any]:
        return tracking_engine.get_health()

    @app.get("/api/config")
    async def get_config() -> dict[str, Any]:
        return tracking_engine.get_config()

    @app.post("/api/config")
    async def update_config(payload: ConfigUpdateRequest) -> dict[str, Any]:
        try:
            return tracking_engine.update_config(
                min_cutoff=payload.min_cutoff,
                beta=payload.beta,
                d_cutoff=payload.d_cutoff,
                blink_threshold=payload.blink_threshold,
                thumbnail_enabled=payload.thumbnail_enabled,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/calibration/start")
    async def calibration_start() -> dict[str, Any]:
        tracking_engine.start_calibration()
        return {"status": "started"}

    @app.post("/api/calibration/point")
    async def calibration_point(payload: CalibrationPointRequest) -> dict[str, Any]:
        return tracking_engine.set_calibration_point(
            target_x=payload.target_x,
            target_y=payload.target_y,
            point_id=payload.point_id,
            collecting=payload.collecting,
            is_head_sweep=payload.is_head_sweep,
        )

    @app.post("/api/calibration/fit")
    async def calibration_fit() -> dict[str, Any]:
        try:
            metrics = tracking_engine.finish_calibration()
            return {"status": "fitted", "metrics": metrics.to_dict()}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/calibration/reset")
    async def calibration_reset() -> dict[str, Any]:
        tracking_engine.reset_calibration()
        return {"status": "reset"}

    # --- WebSocket gaze stream ---

    @app.websocket("/ws/gaze")
    async def websocket_gaze(websocket: WebSocket) -> None:
        await websocket.accept()
        interval = 1.0 / max(1.0, float(ws_hz))

        async def _receive_commands() -> None:
            while True:
                msg = await websocket.receive_json()
                if not isinstance(msg, dict):
                    continue
                msg_type = msg.get("type")
                if msg_type == "set_thumbnail":
                    tracking_engine.update_config(
                        thumbnail_enabled=bool(msg.get("enabled", False))
                    )
                elif msg_type == "update_config":
                    tracking_engine.update_config(
                        min_cutoff=msg.get("min_cutoff"),
                        beta=msg.get("beta"),
                        d_cutoff=msg.get("d_cutoff"),
                        blink_threshold=msg.get("blink_threshold"),
                    )

        receiver_task = asyncio.create_task(_receive_commands())
        try:
            while True:
                state = tracking_engine.get_latest_state()
                await websocket.send_json(state)
                await asyncio.sleep(interval)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            receiver_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await receiver_task

    # --- Static Frontend ---

    if FRONTEND_DIR.exists():
        app.mount(
            "/static",
            StaticFiles(directory=str(FRONTEND_DIR)),
            name="static",
        )

        @app.get("/")
        async def serve_index() -> FileResponse:
            return FileResponse(str(FRONTEND_DIR / "index.html"))

    return app


app = create_app()
