"""Real-time webcam capture and eye-tracking processing engine."""

from __future__ import annotations

import base64
import logging
import sys
import threading
import time
from typing import Any, Optional, Protocol

import cv2
import numpy as np

from backend.calibration import CalibrationMetrics, GazeCalibrator
from backend.config import (
    DEFAULT_BLINK_HOLD_SECONDS,
    DEFAULT_BLINK_THRESHOLD,
    DEFAULT_CAMERA_INDEX,
    DEFAULT_FRAME_HEIGHT,
    DEFAULT_FRAME_WIDTH,
    DEFAULT_TARGET_FPS,
    THUMBNAIL_HEIGHT,
    THUMBNAIL_JPEG_QUALITY,
    THUMBNAIL_MAX_FPS,
    THUMBNAIL_WIDTH,
)
from backend.features import FaceFeatureExtractor, FrameFeatures
from backend.smoothing import OneEuroFilter2D

logger = logging.getLogger(__name__)


class FeatureExtractorProtocol(Protocol):
    """Minimal protocol implemented by ``FaceFeatureExtractor`` and test mocks."""

    blink_threshold: float

    def process_frame(
        self, bgr_frame: np.ndarray, timestamp_ms: int
    ) -> FrameFeatures: ...

    def close(self) -> None: ...


class EyeTrackingEngine:
    """Coordinates webcam capture, feature extraction, calibration, and smoothing."""

    def __init__(
        self,
        extractor: Optional[FeatureExtractorProtocol] = None,
        calibrator: Optional[GazeCalibrator] = None,
        smoother: Optional[OneEuroFilter2D] = None,
        camera_index: int = DEFAULT_CAMERA_INDEX,
        target_fps: int = DEFAULT_TARGET_FPS,
        mirror_frame: bool = True,
        blink_hold_seconds: float = DEFAULT_BLINK_HOLD_SECONDS,
    ) -> None:
        self._extractor: Optional[FeatureExtractorProtocol] = extractor
        self._owns_extractor = extractor is None
        self.calibrator = calibrator or GazeCalibrator()
        self.smoother = smoother or OneEuroFilter2D()
        self.camera_index = camera_index
        self.target_fps = max(1, int(target_fps))
        self.mirror_frame = mirror_frame
        self._blink_hold_seconds = max(0.0, float(blink_hold_seconds))
        self._blink_hold_until = 0.0

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cap: Optional[cv2.VideoCapture] = None

        self._camera_running = False
        self._camera_error: Optional[str] = None
        self._model_ready = extractor is not None

        self._blink_threshold = (
            extractor.blink_threshold
            if extractor is not None
            else DEFAULT_BLINK_THRESHOLD
        )
        self._thumbnail_enabled = False
        self._last_thumbnail_ts = 0.0
        self._latest_thumbnail: Optional[str] = None

        # Calibration collection state: (target_x, target_y, point_id, is_head_sweep)
        self._calibrating = False
        self._active_target: Optional[tuple[float, float, str, bool]] = None
        self._active_target_samples = 0

        # Latest gaze & status state
        self._last_x = 0.5
        self._last_y = 0.5
        self._last_raw_x = 0.5
        self._last_raw_y = 0.5
        self._last_frame_ts = 0.0
        self._fps = 0.0
        self._state: dict[str, Any] = self._build_state_dict(
            face_detected=False,
            is_blinking=False,
            blink_left=0.0,
            blink_right=0.0,
            timestamp=time.time(),
            head_pose=None,
            thumbnail=None,
        )

    def _build_state_dict(
        self,
        *,
        face_detected: bool,
        is_blinking: bool,
        blink_left: float,
        blink_right: float,
        timestamp: float,
        head_pose: Optional[tuple[float, float, float]],
        thumbnail: Optional[str],
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "x": round(self._last_x, 5),
            "y": round(self._last_y, 5),
            "raw_x": round(self._last_raw_x, 5),
            "raw_y": round(self._last_raw_y, 5),
            "face_detected": face_detected,
            "is_blinking": is_blinking,
            "blink_left": round(float(blink_left), 3),
            "blink_right": round(float(blink_right), 3),
            "calibrated": self.calibrator.is_fitted,
            "calibrating": self._calibrating,
            "calibration_point_samples": self._active_target_samples,
            "fps": round(self._fps, 1),
            "camera_running": self._camera_running,
            "camera_error": self._camera_error,
            "timestamp": timestamp,
        }
        if head_pose is not None:
            payload["head_pose"] = {
                "yaw": round(head_pose[0], 3),
                "pitch": round(head_pose[1], 3),
                "roll": round(head_pose[2], 3),
            }
        if thumbnail is not None:
            payload["thumbnail"] = thumbnail
        return payload

    def _ensure_extractor(self) -> FeatureExtractorProtocol:
        if self._extractor is None:
            self._extractor = FaceFeatureExtractor(
                blink_threshold=self._blink_threshold
            )
            self._owns_extractor = True
            self._model_ready = True
        return self._extractor

    def start(self) -> None:
        """Initialize model + webcam on the calling (main) thread, then start capture thread.

        Opening ``cv2.VideoCapture`` on the main thread is required on macOS so
        AVFoundation can display the Camera permission prompt when authorization
        status is undetermined.
        """
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._camera_error = None

        try:
            self._ensure_extractor()
        except Exception as exc:
            logger.exception("Failed to initialize MediaPipe FaceLandmarker")
            with self._lock:
                self._camera_error = f"Model init failed: {exc}"
                self._state["camera_error"] = self._camera_error
            return

        cap = self._open_camera()
        if cap is None:
            msg = (
                "Could not open webcam. On macOS, grant Camera access to your "
                "terminal/IDE in System Settings > Privacy & Security > Camera "
                "and restart the server."
            )
            logger.error(msg)
            with self._lock:
                self._camera_error = msg
                self._camera_running = False
                self._state["camera_error"] = msg
                self._state["camera_running"] = False
            return

        with self._lock:
            self._cap = cap
            self._camera_running = True
            self._camera_error = None
            self._state["camera_running"] = True
            self._state["camera_error"] = None
            self._thread = threading.Thread(
                target=self._capture_loop,
                args=(cap,),
                name="eye-tracking-capture",
                daemon=True,
            )
            self._thread.start()

    def stop(self) -> None:
        """Stop the capture thread and release camera/MediaPipe resources."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)
        self._thread = None

        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            self._camera_running = False
            if self._owns_extractor and self._extractor is not None:
                self._extractor.close()
                self._extractor = None

    def _open_camera(self) -> Optional[cv2.VideoCapture]:
        if sys.platform == "darwin":
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_AVFOUNDATION)
        else:
            cap = cv2.VideoCapture(self.camera_index)

        if not cap.isOpened():
            cap.release()
            return None

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, DEFAULT_FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, DEFAULT_FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        return cap

    def _capture_loop(self, cap: cv2.VideoCapture) -> None:
        frame_interval = 1.0 / self.target_fps
        while not self._stop_event.is_set():
            loop_start = time.monotonic()
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue

            if self.mirror_frame:
                frame = cv2.flip(frame, 1)

            try:
                self.process_frame(frame, timestamp=time.time())
            except Exception:
                logger.exception("Error processing webcam frame")

            elapsed = time.monotonic() - loop_start
            remaining = frame_interval - elapsed
            if remaining > 0.001:
                self._stop_event.wait(remaining)

        with self._lock:
            if self._cap is cap:
                cap.release()
                self._cap = None
            self._camera_running = False

    def _encode_thumbnail(
        self, bgr_frame: np.ndarray, features: FrameFeatures
    ) -> Optional[str]:
        thumb = cv2.resize(
            bgr_frame,
            (THUMBNAIL_WIDTH, THUMBNAIL_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )
        if features.face_detected and features.iris_centers is not None:
            color = (0, 165, 255) if features.is_blinking else (0, 255, 128)
            for ix, iy in features.iris_centers:
                px = int(np.clip(ix, 0.0, 1.0) * THUMBNAIL_WIDTH)
                py = int(np.clip(iy, 0.0, 1.0) * THUMBNAIL_HEIGHT)
                cv2.circle(thumb, (px, py), 4, color, -1)

        ok, buf = cv2.imencode(
            ".jpg",
            thumb,
            [int(cv2.IMWRITE_JPEG_QUALITY), THUMBNAIL_JPEG_QUALITY],
        )
        if not ok:
            return None
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"

    def process_frame(
        self,
        bgr_frame: np.ndarray,
        timestamp: Optional[float] = None,
    ) -> dict[str, Any]:
        """Run extraction, calibration capture, gaze prediction, blink freeze, and smoothing."""
        now = time.time() if timestamp is None else float(timestamp)
        extractor = self._ensure_extractor()
        timestamp_ms = int(now * 1000.0)
        features = extractor.process_frame(bgr_frame, timestamp_ms=timestamp_ms)

        with self._lock:
            if self._last_frame_ts > 0.0:
                dt = now - self._last_frame_ts
                if dt > 1e-4:
                    inst_fps = 1.0 / dt
                    self._fps = (
                        inst_fps
                        if self._fps <= 0.0
                        else 0.85 * self._fps + 0.15 * inst_fps
                    )
            self._last_frame_ts = now

            effective_blinking = features.is_blinking
            if features.is_blinking:
                self._blink_hold_until = now + self._blink_hold_seconds
            elif now < self._blink_hold_until:
                effective_blinking = True

            if features.face_detected and features.feature_vector is not None:
                # Collect calibration sample if currently recording a target dot or head sweep
                if self._calibrating and self._active_target is not None:
                    tx, ty, point_id, is_head_sweep = self._active_target
                    self.calibrator.add_sample(
                        features=features.feature_vector,
                        target_x=tx,
                        target_y=ty,
                        is_blinking=effective_blinking,
                        point_id=point_id,
                        is_head_sweep=is_head_sweep,
                    )
                    if not effective_blinking:
                        self._active_target_samples += 1

                # Predict gaze & apply One-Euro smoothing, freezing updates during blinks
                if self.calibrator.is_fitted and not effective_blinking:
                    raw_x, raw_y = self.calibrator.predict(features.feature_vector)
                    smooth_x, smooth_y = self.smoother.filter(raw_x, raw_y, now)
                    self._last_raw_x = raw_x
                    self._last_raw_y = raw_y
                    self._last_x = float(np.clip(smooth_x, 0.0, 1.0))
                    self._last_y = float(np.clip(smooth_y, 0.0, 1.0))

            thumbnail: Optional[str] = None
            if self._thumbnail_enabled:
                if now - self._last_thumbnail_ts >= (1.0 / THUMBNAIL_MAX_FPS):
                    self._latest_thumbnail = self._encode_thumbnail(bgr_frame, features)
                    self._last_thumbnail_ts = now
                thumbnail = self._latest_thumbnail

            self._state = self._build_state_dict(
                face_detected=features.face_detected,
                is_blinking=effective_blinking,
                blink_left=features.blink_left,
                blink_right=features.blink_right,
                timestamp=now,
                head_pose=features.head_pose,
                thumbnail=thumbnail,
            )
            return dict(self._state)

    # --- Calibration control methods ---

    def start_calibration(self) -> None:
        with self._lock:
            self.calibrator.clear_samples()
            self._calibrating = True
            self._active_target = None
            self._active_target_samples = 0

    def set_calibration_point(
        self,
        target_x: float,
        target_y: float,
        point_id: Optional[str] = None,
        collecting: bool = True,
        is_head_sweep: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            if collecting:
                key = point_id or (
                    "head_sweep" if is_head_sweep else f"{target_x:.3f},{target_y:.3f}"
                )
                self._calibrating = True
                self._active_target = (
                    float(target_x),
                    float(target_y),
                    key,
                    bool(is_head_sweep),
                )
                self._active_target_samples = 0
            else:
                self._active_target = None
            return {
                "collecting": collecting,
                "active_target": self._active_target,
                "total_samples": self.calibrator.sample_count,
            }

    def finish_calibration(self) -> CalibrationMetrics:
        with self._lock:
            self._calibrating = False
            self._active_target = None
            metrics = self.calibrator.fit()
            self.smoother.reset()
            self._state["calibrated"] = True
            self._state["calibrating"] = False
            return metrics

    def reset_calibration(self) -> None:
        with self._lock:
            self._calibrating = False
            self._active_target = None
            self._active_target_samples = 0
            self.calibrator.reset()
            self.smoother.reset()
            self._state["calibrated"] = False
            self._state["calibrating"] = False

    # --- Configuration & state getters ---

    def get_config(self) -> dict[str, Any]:
        with self._lock:
            return {
                "min_cutoff": self.smoother.min_cutoff,
                "beta": self.smoother.beta,
                "d_cutoff": self.smoother.d_cutoff,
                "blink_threshold": self._blink_threshold,
                "thumbnail_enabled": self._thumbnail_enabled,
            }

    def update_config(
        self,
        *,
        min_cutoff: Optional[float] = None,
        beta: Optional[float] = None,
        d_cutoff: Optional[float] = None,
        blink_threshold: Optional[float] = None,
        thumbnail_enabled: Optional[bool] = None,
    ) -> dict[str, Any]:
        with self._lock:
            self.smoother.update_params(
                min_cutoff=min_cutoff,
                beta=beta,
                d_cutoff=d_cutoff,
            )
            if blink_threshold is not None:
                self._blink_threshold = float(np.clip(blink_threshold, 0.05, 0.95))
                if self._extractor is not None:
                    self._extractor.blink_threshold = self._blink_threshold
            if thumbnail_enabled is not None:
                self._thumbnail_enabled = bool(thumbnail_enabled)
                if not self._thumbnail_enabled:
                    self._latest_thumbnail = None
            return self.get_config()

    def get_latest_state(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def get_health(self) -> dict[str, Any]:
        with self._lock:
            return {
                "status": "ok",
                "camera_running": self._camera_running,
                "camera_error": self._camera_error,
                "model_ready": self._model_ready,
                "calibrated": self.calibrator.is_fitted,
                "face_detected": self._state.get("face_detected", False),
                "fps": self._state.get("fps", 0.0),
                "metrics": (
                    self.calibrator.metrics.to_dict()
                    if self.calibrator.metrics is not None
                    else None
                ),
            }
