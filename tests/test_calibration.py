"""Unit tests for polynomial Ridge calibration, outlier rejection, and VOR head invariance."""

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from backend.calibration import GazeCalibrator
from backend.features import FEATURE_DIM


def _sim_3d_gaze_features(
    tx: float,
    ty: float,
    rng: np.random.Generator,
    *,
    hx: float = 0.0,
    hy: float = 0.0,
    hz: float = 55.0,
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
    noise_scale: float = 1.0,
) -> np.ndarray:
    """Physically grounded 3D webcam eye-tracking feature generator (11D).

    Models exact VOR eye counter-rotation when head rotates (yaw, pitch, roll)
    or translates (hx, hy, hz in cm) while fixating screen point (tx, ty).
    """
    sx = (tx - 0.5) * 34.0
    sy = (0.5 - ty) * 22.0
    dx, dy, dz = sx - hx, sy - hy, -hz
    world_yaw = float(np.arctan2(dx, -dz))
    world_pitch = float(np.arctan2(dy, -dz))
    eye_yaw = world_yaw - yaw
    eye_pitch = world_pitch - pitch

    vec = np.zeros(FEATURE_DIM, dtype=np.float64)
    vec[0] = 0.65 * eye_yaw + 0.08 * eye_yaw * eye_pitch + rng.normal(0, 0.005 * noise_scale)
    vec[1] = -0.55 * eye_pitch + 0.05 * eye_yaw**2 + rng.normal(0, 0.007 * noise_scale)
    vec[2] = -0.45 * eye_pitch + 0.04 * eye_yaw**2 + rng.normal(0, 0.005 * noise_scale)
    vec[3] = 1.60 * eye_yaw + rng.normal(0, 0.015 * noise_scale)
    vec[4] = -1.40 * eye_pitch + rng.normal(0, 0.015 * noise_scale)
    vec[5] = yaw + rng.normal(0, 0.002 * noise_scale)
    vec[6] = pitch + rng.normal(0, 0.002 * noise_scale)
    vec[7] = roll + rng.normal(0, 0.002 * noise_scale)
    vec[8] = 0.5 + hx / (hz * 0.9) + rng.normal(0, 0.0015 * noise_scale)
    vec[9] = 0.5 - hy / (hz * 0.6) + rng.normal(0, 0.0015 * noise_scale)
    vec[10] = 12.0 / hz + rng.normal(0, 0.0015 * noise_scale)
    return vec


def test_calibrator_fits_9_point_grid_and_rejects_blinks_and_outliers():
    rng = np.random.default_rng(123)
    cal = GazeCalibrator(alpha=1.0, std_threshold=2.0)

    grid = [(x, y) for y in (0.10, 0.50, 0.90) for x in (0.10, 0.50, 0.90)]

    for idx, (tx, ty) in enumerate(grid):
        point_id = f"pt_{idx}"
        for _ in range(25):
            feats = _sim_3d_gaze_features(tx, ty, rng, noise_scale=0.6)
            cal.add_sample(feats, tx, ty, is_blinking=False, point_id=point_id)
        for _ in range(2):
            bad = rng.normal(5.0, 1.0, size=FEATURE_DIM)
            cal.add_sample(bad, tx, ty, is_blinking=True, point_id=point_id)
        outlier = _sim_3d_gaze_features(tx, ty, rng, noise_scale=0.6) + 3.0
        cal.add_sample(outlier, tx, ty, is_blinking=False, point_id=point_id)

    metrics = cal.fit()

    assert cal.is_fitted
    assert metrics.num_points == 9
    assert metrics.head_compensation_active is False
    assert metrics.rejected_blinks == 18
    assert metrics.rejected_outliers >= 9
    assert metrics.cv_error_norm < 0.05
    assert metrics.quality_label == "Excellent"

    probe = _sim_3d_gaze_features(0.30, 0.70, rng, noise_scale=0.2)
    px, py = cal.predict(probe)
    assert 0.0 <= px <= 1.0
    assert 0.0 <= py <= 1.0
    assert abs(px - 0.30) < 0.04
    assert abs(py - 0.70) < 0.04


def test_25_point_plus_head_sweep_stays_accurate_under_large_head_movements():
    """VOR head-pose compensation must keep error low across ±10 deg turns & ±6 cm shifts."""
    rng = np.random.default_rng(42)
    cal = GazeCalibrator(std_threshold=2.0, auto_tune_alpha=True)

    # 25-point 5x5 grid with natural slight head drift
    grid25 = [
        (x, y)
        for y in np.linspace(0.06, 0.94, 5)
        for x in np.linspace(0.06, 0.94, 5)
    ]
    for idx, (tx, ty) in enumerate(grid25):
        hx, hy, hz = rng.normal(0, 0.5), rng.normal(0, 0.5), 55.0 + rng.normal(0, 0.7)
        yaw, pitch, roll = rng.normal(0, 0.01), rng.normal(0, 0.01), rng.normal(0, 0.01)
        for _ in range(20):
            feats = _sim_3d_gaze_features(
                tx, ty, rng, hx=hx, hy=hy, hz=hz, yaw=yaw, pitch=pitch, roll=roll
            )
            cal.add_sample(feats, tx, ty, point_id=f"g25_{idx}")

    # Guided 8s head-movement sweep fixating center (0.5, 0.5)
    for k in range(180):
        ang = 2.0 * np.pi * k / 180.0
        feats = _sim_3d_gaze_features(
            0.5,
            0.5,
            rng,
            hx=6.0 * np.cos(ang * 2),
            hy=3.5 * np.cos(ang * 3),
            hz=55.0 + 7.0 * np.sin(ang),
            yaw=0.22 * np.sin(ang * 2),
            pitch=0.14 * np.sin(ang * 3),
            roll=0.08 * np.sin(ang),
        )
        cal.add_sample(feats, 0.5, 0.5, point_id="head_sweep", is_head_sweep=True)

    # Inject glance-away outlier + blink during sweep — must be filtered out
    cal.add_sample(
        _sim_3d_gaze_features(0.95, 0.05, rng, yaw=0.0, pitch=0.0),
        0.5,
        0.5,
        point_id="head_sweep",
        is_head_sweep=True,
    )
    cal.add_sample(
        np.full(FEATURE_DIM, 4.0),
        0.5,
        0.5,
        is_blinking=True,
        point_id="head_sweep",
        is_head_sweep=True,
    )

    metrics = cal.fit()
    assert metrics.num_points == 25
    assert metrics.head_compensation_active is True
    assert metrics.head_sweep_samples >= 150
    assert metrics.cv_error_norm < 0.05

    # Evaluate across the full screen under LARGE simultaneous 6-DoF head movements!
    errs = []
    for tx in np.linspace(0.12, 0.88, 6):
        for ty in np.linspace(0.15, 0.88, 5):
            probe = _sim_3d_gaze_features(
                tx,
                ty,
                rng,
                hx=rng.uniform(-6.0, 6.0),
                hy=rng.uniform(-3.5, 3.5),
                hz=rng.uniform(49.0, 62.0),
                yaw=rng.uniform(-0.18, 0.18),   # ±10.3 deg
                pitch=rng.uniform(-0.12, 0.12), # ±6.9 deg
                roll=rng.uniform(-0.08, 0.08),
            )
            px, py = cal.predict(probe)
            errs.append(np.hypot(px - tx, py - ty))

    assert float(np.mean(errs)) < 0.07


def test_calibrator_pipeline_steps_match_spec():
    rng = np.random.default_rng(7)
    cal = GazeCalibrator(alpha=1.0, auto_tune_alpha=False)
    for tx, ty in [(0.1, 0.1), (0.9, 0.1), (0.5, 0.5), (0.1, 0.9), (0.9, 0.9)]:
        for _ in range(8):
            cal.add_sample(_sim_3d_gaze_features(tx, ty, rng), tx, ty)
    cal.fit()

    assert cal._model_x is not None
    assert cal._model_y is not None
    step_names = [name for name, _ in cal._model_x.steps]
    assert step_names == ["scaler", "poly", "ridge"]
    assert isinstance(cal._model_x.named_steps["scaler"], StandardScaler)
    assert cal._model_x.named_steps["poly"].degree == 2
    assert cal._model_x.named_steps["ridge"].alpha == 1.0


def test_calibrator_raises_when_insufficient_samples():
    cal = GazeCalibrator()
    cal.add_sample(np.zeros(FEATURE_DIM), 0.5, 0.5, is_blinking=True)
    with pytest.raises(ValueError):
        cal.fit()
