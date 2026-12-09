"""End-to-end tests for EyeTrackingEngine, FastAPI endpoints, blink freeze, and WebSocket flow."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.camera import EyeTrackingEngine
from backend.features import FEATURE_DIM, FrameFeatures


class MockFeatureExtractor:
    """Deterministic mock extractor that maps synthetic frames to controlled features."""

    def __init__(self) -> None:
        self.blink_threshold = 0.38
        self.next_target: tuple[float, float] = (0.5, 0.5)
        self.next_head_yaw: float = 0.0
        self.next_head_pitch: float = 0.0
        self.next_blinking: bool = False
        self.next_face_detected: bool = True
        self.next_corrupt_shift: float = 0.0
        self._rng = np.random.default_rng(99)

    def process_frame(self, bgr_frame: np.ndarray, timestamp_ms: int) -> FrameFeatures:
        if not self.next_face_detected:
            return FrameFeatures(face_detected=False)

        tx, ty = self.next_target
        yaw = self.next_head_yaw
        pitch = self.next_head_pitch
        vec = np.zeros(FEATURE_DIM, dtype=np.float64)
        vec[0] = (tx - 0.5) * 0.28 - 0.45 * yaw + self.next_corrupt_shift
        vec[1] = (ty - 0.5) * 0.24 - 0.40 * pitch + self.next_corrupt_shift
        vec[2] = (ty - 0.5) * 0.16 - 0.35 * pitch + self.next_corrupt_shift
        vec[3] = (tx - 0.5) * 0.70 - 0.90 * yaw + self.next_corrupt_shift
        vec[4] = (ty - 0.5) * 0.60 - 0.85 * pitch + self.next_corrupt_shift
        vec[5] = yaw
        vec[6] = pitch
        vec[7] = 0.0
        vec[8] = 0.50
        vec[9] = 0.50
        vec[10] = 0.22
        vec += self._rng.normal(0.0, 0.002, size=FEATURE_DIM)

        blink_val = 0.85 if self.next_blinking else 0.05
        return FrameFeatures(
            face_detected=True,
            feature_vector=vec,
            blink_left=blink_val,
            blink_right=blink_val,
            is_blinking=blink_val >= self.blink_threshold,
            head_pose=(float(vec[5]), float(vec[6]), float(vec[7])),
            iris_centers=((0.42, 0.45), (0.58, 0.45)),
        )

    def close(self) -> None:
        pass


def _dummy_bgr_frame() -> np.ndarray:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    frame[:, :] = (30, 40, 50)
    return frame


def test_end_to_end_calibration_blink_freeze_and_websocket():
    extractor = MockFeatureExtractor()
    engine = EyeTrackingEngine(
        extractor=extractor,
        mirror_frame=False,
        blink_hold_seconds=0.10,
    )
    app = create_app(engine=engine, auto_start_camera=False, ws_hz=60.0)

    frame = _dummy_bgr_frame()
    t = 100.0

    with TestClient(app) as client:
        # 1. Static frontend and health endpoints
        index_res = client.get("/")
        assert index_res.status_code == 200
        assert "EyeGaze" in index_res.text

        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["calibrated"] is False

        # 2. Run 9-point calibration via REST API while feeding mocked camera frames
        assert client.post("/api/calibration/start").status_code == 200

        grid = [(x, y) for y in (0.10, 0.50, 0.90) for x in (0.10, 0.50, 0.90)]
        for idx, (tx, ty) in enumerate(grid):
            point_id = f"p{idx}"
            res = client.post(
                "/api/calibration/point",
                json={"target_x": tx, "target_y": ty, "point_id": point_id, "collecting": True},
            )
            assert res.status_code == 200

            extractor.next_target = (tx, ty)
            extractor.next_blinking = False
            extractor.next_corrupt_shift = 0.0
            for _ in range(18):
                t += 1.0 / 30.0
                engine.process_frame(frame, timestamp=t)

            # Inject a blink frame during calibration — must be rejected
            extractor.next_blinking = True
            extractor.next_corrupt_shift = 2.0
            t += 1.0 / 30.0
            engine.process_frame(frame, timestamp=t)

            # Advance past post-blink hold before next dot
            extractor.next_blinking = False
            extractor.next_corrupt_shift = 0.0
            t += 0.2
            client.post(
                "/api/calibration/point",
                json={"target_x": tx, "target_y": ty, "point_id": point_id, "collecting": False},
            )

        # 2b. Run head-movement sweep phase at center (0.5, 0.5)
        sweep_start = client.post(
            "/api/calibration/point",
            json={
                "target_x": 0.5,
                "target_y": 0.5,
                "point_id": "head_sweep",
                "collecting": True,
                "is_head_sweep": True,
            },
        )
        assert sweep_start.status_code == 200
        extractor.next_target = (0.5, 0.5)
        for k in range(45):
            ang = 2.0 * np.pi * k / 45.0
            extractor.next_head_yaw = 0.20 * float(np.sin(ang))
            extractor.next_head_pitch = 0.12 * float(np.cos(ang))
            t += 1.0 / 30.0
            engine.process_frame(frame, timestamp=t)
        extractor.next_head_yaw = 0.0
        extractor.next_head_pitch = 0.0
        client.post(
            "/api/calibration/point",
            json={"target_x": 0.5, "target_y": 0.5, "point_id": "head_sweep", "collecting": False},
        )

        fit_res = client.post("/api/calibration/fit")
        assert fit_res.status_code == 200
        metrics = fit_res.json()["metrics"]
        assert metrics["num_points"] == 9
        assert metrics["head_compensation_active"] is True
        assert metrics["head_sweep_samples"] >= 35
        assert metrics["rejected_blinks"] == 9
        assert metrics["cv_error_norm"] < 0.06

        # 3. Verify gaze tracking WITH a 10-degree head turn AND blink freeze!
        extractor.next_target = (0.25, 0.75)
        extractor.next_head_yaw = 0.17
        extractor.next_head_pitch = -0.10
        extractor.next_blinking = False
        extractor.next_corrupt_shift = 0.0
        for _ in range(35):
            t += 1.0 / 30.0
            stable_state = engine.process_frame(frame, timestamp=t)

        assert stable_state["calibrated"] is True
        assert abs(stable_state["x"] - 0.25) < 0.07
        assert abs(stable_state["y"] - 0.75) < 0.07
        frozen_x, frozen_y = stable_state["x"], stable_state["y"]

        # Trigger a blink with wildly shifted eye features — gaze cursor MUST stay frozen!
        extractor.next_target = (0.95, 0.05)
        extractor.next_blinking = True
        extractor.next_corrupt_shift = 1.5
        t += 1.0 / 30.0
        blink_state = engine.process_frame(frame, timestamp=t)

        assert blink_state["is_blinking"] is True
        assert blink_state["x"] == frozen_x
        assert blink_state["y"] == frozen_y

        # Immediately after blink ends (within 100 ms hold window), cursor stays frozen
        extractor.next_blinking = False
        t += 0.03
        hold_state = engine.process_frame(frame, timestamp=t)
        assert hold_state["is_blinking"] is True
        assert hold_state["x"] == frozen_x
        assert hold_state["y"] == frozen_y

        # Resume after hold window expires on a new target — gaze updates smoothly
        extractor.next_target = (0.80, 0.20)
        extractor.next_blinking = False
        extractor.next_corrupt_shift = 0.0
        t += 0.15
        for _ in range(40):
            t += 1.0 / 30.0
            resumed_state = engine.process_frame(frame, timestamp=t)
        assert resumed_state["is_blinking"] is False
        assert abs(resumed_state["x"] - 0.80) < 0.08
        assert abs(resumed_state["y"] - 0.20) < 0.08

        # 4. Verify config update endpoint
        cfg_res = client.post(
            "/api/config",
            json={"min_cutoff": 1.5, "beta": 0.12, "blink_threshold": 0.5},
        )
        assert cfg_res.status_code == 200
        cfg = cfg_res.json()
        assert cfg["min_cutoff"] == 1.5
        assert cfg["beta"] == 0.12
        assert cfg["blink_threshold"] == 0.5

        # 5. Verify WebSocket gaze stream + live thumbnail toggle
        with client.websocket_connect("/ws/gaze") as ws:
            msg1 = ws.receive_json()
            assert "x" in msg1 and "y" in msg1
            assert msg1["calibrated"] is True
            assert msg1["face_detected"] is True
            assert "thumbnail" not in msg1

            ws.send_json({"type": "set_thumbnail", "enabled": True})
            for _ in range(5):
                ws.receive_json()
            t += 0.25
            engine.process_frame(frame, timestamp=t)

            msg_thumb = ws.receive_json()
            assert "thumbnail" in msg_thumb
            assert msg_thumb["thumbnail"].startswith("data:image/jpeg;base64,")

        # 6. Verify calibration reset
        reset_res = client.post("/api/calibration/reset")
        assert reset_res.status_code == 200
        assert client.get("/api/health").json()["calibrated"] is False
