"""Unit tests for MediaPipe feature extraction, head pose, blink detection, and model loader."""

from __future__ import annotations

import io
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from backend.config import MIN_MODEL_SIZE_BYTES
from backend.features import (
    EYE_LOOK_BLENDSHAPE_NAMES,
    FEATURE_DIM,
    LEFT_EYE_INNER,
    LEFT_EYE_LOWER,
    LEFT_EYE_OUTER,
    LEFT_EYE_UPPER,
    LEFT_IRIS_INDICES,
    RIGHT_EYE_INNER,
    RIGHT_EYE_LOWER,
    RIGHT_EYE_OUTER,
    RIGHT_EYE_UPPER,
    RIGHT_IRIS_INDICES,
    extract_eye_iris_features,
    extract_features_from_result,
    extract_head_pose,
)
from backend.model_loader import ensure_face_landmarker_model


def _make_rotation_matrix_4x4(yaw: float, pitch: float, roll: float) -> np.ndarray:
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)

    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float64)
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]], dtype=np.float64)

    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = ry @ rx @ rz
    return mat


def _make_mock_landmarks(
    left_iris_offset=(0.0, 0.0),
    right_iris_offset=(0.0, 0.0),
    roll_rad: float = 0.0,
    aspect_ratio: float = 1.0,
):
    lms = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(478)]

    def rot_iso(pt, center):
        # Rotate in isotropic (x * aspect_ratio, y) space then convert back to normalized (x, y)
        c, s = math.cos(roll_rad), math.sin(roll_rad)
        dx = (pt[0] - center[0]) * aspect_ratio
        dy = pt[1] - center[1]
        rx_iso = center[0] * aspect_ratio + c * dx - s * dy
        ry = center[1] + s * dx + c * dy
        return (rx_iso / aspect_ratio, ry)

    # Left eye centered at (0.65, 0.40), width 0.10, height 0.04
    lc = (0.65, 0.40)
    for idx, pt in [
        (LEFT_EYE_OUTER, (0.70, 0.40)),
        (LEFT_EYE_INNER, (0.60, 0.40)),
        (LEFT_EYE_UPPER, (0.65, 0.38)),
        (LEFT_EYE_LOWER, (0.65, 0.42)),
    ]:
        rx, ry = rot_iso(pt, lc)
        lms[idx] = SimpleNamespace(x=rx, y=ry, z=0.0)

    # 5-point symmetric left iris cluster around offset
    iris_ring = [(0.0, 0.0), (0.005, 0.0), (-0.005, 0.0), (0.0, 0.005), (0.0, -0.005)]
    for idx, (ox, oy) in zip(LEFT_IRIS_INDICES, iris_ring):
        pt = (0.65 + left_iris_offset[0] + ox, 0.40 + left_iris_offset[1] + oy)
        rx, ry = rot_iso(pt, lc)
        lms[idx] = SimpleNamespace(x=rx, y=ry, z=0.0)

    # Right eye centered at (0.35, 0.40), width 0.10, height 0.04
    rc = (0.35, 0.40)
    for idx, pt in [
        (RIGHT_EYE_OUTER, (0.30, 0.40)),
        (RIGHT_EYE_INNER, (0.40, 0.40)),
        (RIGHT_EYE_UPPER, (0.35, 0.38)),
        (RIGHT_EYE_LOWER, (0.35, 0.42)),
    ]:
        rx, ry = rot_iso(pt, rc)
        lms[idx] = SimpleNamespace(x=rx, y=ry, z=0.0)

    for idx, (ox, oy) in zip(RIGHT_IRIS_INDICES, iris_ring):
        pt = (0.35 + right_iris_offset[0] + ox, 0.40 + right_iris_offset[1] + oy)
        rx, ry = rot_iso(pt, rc)
        lms[idx] = SimpleNamespace(x=rx, y=ry, z=0.0)

    return lms


def test_extract_head_pose_round_trip():
    yaw, pitch, roll = 0.25, -0.18, 0.12
    mat = _make_rotation_matrix_4x4(yaw, pitch, roll)
    out_yaw, out_pitch, out_roll = extract_head_pose(mat)

    assert math.isclose(out_yaw, yaw, abs_tol=1e-6)
    assert math.isclose(out_pitch, pitch, abs_tol=1e-6)
    assert math.isclose(out_roll, roll, abs_tol=1e-6)


def test_eye_iris_features_roll_and_aspect_ratio_invariant():
    ar = 1280.0 / 720.0
    lms_flat = _make_mock_landmarks(
        left_iris_offset=(0.02, 0.01),
        right_iris_offset=(0.02, 0.01),
        roll_rad=0.0,
        aspect_ratio=ar,
    )
    lms_tilted = _make_mock_landmarks(
        left_iris_offset=(0.02, 0.01),
        right_iris_offset=(0.02, 0.01),
        roll_rad=0.35,
        aspect_ratio=ar,
    )

    f_left_flat = extract_eye_iris_features(
        lms_flat,
        LEFT_EYE_INNER,
        LEFT_EYE_OUTER,
        LEFT_EYE_UPPER,
        LEFT_EYE_LOWER,
        LEFT_IRIS_INDICES,
        aspect_ratio=ar,
    )
    f_left_tilted = extract_eye_iris_features(
        lms_tilted,
        LEFT_EYE_INNER,
        LEFT_EYE_OUTER,
        LEFT_EYE_UPPER,
        LEFT_EYE_LOWER,
        LEFT_IRIS_INDICES,
        aspect_ratio=ar,
    )
    f_right_flat = extract_eye_iris_features(
        lms_flat,
        RIGHT_EYE_INNER,
        RIGHT_EYE_OUTER,
        RIGHT_EYE_UPPER,
        RIGHT_EYE_LOWER,
        RIGHT_IRIS_INDICES,
        aspect_ratio=ar,
    )

    assert np.allclose(f_left_flat, f_left_tilted, atol=1e-6)
    # Both eyes must agree in sign (+0.2 along +x, +0.25 along +y)
    assert np.allclose(f_left_flat, f_right_flat, atol=1e-6)
    assert math.isclose(f_left_flat[0], 0.2, abs_tol=1e-6)
    assert math.isclose(f_left_flat[1], 0.25, abs_tol=1e-6)


def test_extract_features_from_result_and_blink_detection():
    lms = _make_mock_landmarks(left_iris_offset=(0.02, 0.0), right_iris_offset=(0.02, 0.0))
    blendshapes = [
        SimpleNamespace(category_name="eyeBlinkLeft", score=0.72),
        SimpleNamespace(category_name="eyeBlinkRight", score=0.10),
        *(
            SimpleNamespace(category_name=name, score=0.1 * (i + 1))
            for i, name in enumerate(EYE_LOOK_BLENDSHAPE_NAMES)
        ),
    ]
    result = SimpleNamespace(
        face_landmarks=[lms],
        face_blendshapes=[blendshapes],
        facial_transformation_matrixes=[_make_rotation_matrix_4x4(0.1, -0.05, 0.02)],
    )

    feats = extract_features_from_result(result, blink_threshold=0.38)
    assert feats.face_detected is True
    assert feats.feature_vector is not None
    assert feats.feature_vector.shape == (FEATURE_DIM,)
    assert feats.is_blinking is True
    assert math.isclose(feats.blink_left, 0.72, abs_tol=1e-6)
    assert math.isclose(feats.blink_right, 0.10, abs_tol=1e-6)
    assert feats.iris_centers is not None
    # Binocular avg_iris_x = +0.2
    assert math.isclose(feats.feature_vector[0], 0.2, abs_tol=1e-6)
    # avg_look_h = 0.5 * ((0.5 - 0.3) + (0.4 - 0.6)) = 0.0
    assert math.isclose(feats.feature_vector[3], 0.0, abs_tol=1e-6)
    # avg_look_v = 0.5 * ((0.1 - 0.7) + (0.2 - 0.8)) = -0.6
    assert math.isclose(feats.feature_vector[4], -0.6, abs_tol=1e-6)
    # 3D head position proxies: outer corners at (0.70, 0.40) and (0.30, 0.40)
    assert math.isclose(feats.feature_vector[8], 0.50, abs_tol=1e-6)  # face_cx
    assert math.isclose(feats.feature_vector[9], 0.40, abs_tol=1e-6)  # face_cy
    assert math.isclose(feats.feature_vector[10], 0.40, abs_tol=1e-6)  # face_iod

    # No face detected case
    empty = SimpleNamespace(face_landmarks=[])
    empty_feats = extract_features_from_result(empty)
    assert empty_feats.face_detected is False
    assert empty_feats.feature_vector is None


def test_model_loader_skips_when_present_and_downloads_when_missing(tmp_path: Path):
    existing = tmp_path / "existing.task"
    existing.write_bytes(b"0" * (MIN_MODEL_SIZE_BYTES + 10))
    assert ensure_face_landmarker_model(existing) == existing

    target = tmp_path / "downloaded.task"
    fake_payload = b"M" * (MIN_MODEL_SIZE_BYTES + 50)

    class _FakeResponse(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            self.close()

    with patch(
        "backend.model_loader.urllib.request.urlopen",
        return_value=_FakeResponse(fake_payload),
    ):
        out = ensure_face_landmarker_model(target, url="https://example.test/model.task")
    assert out == target
    assert target.read_bytes() == fake_payload


def test_backend_uses_mediapipe_tasks_not_deprecated_solutions():
    backend_dir = Path(__file__).resolve().parent.parent / "backend"
    for py_file in backend_dir.glob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        assert "solutions.face_mesh" not in src
        assert "mp.solutions" not in src
