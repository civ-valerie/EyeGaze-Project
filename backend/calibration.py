"""Polynomial Ridge calibration model with VOR head-pose compensation and LOPO-CV."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Optional, Sequence

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from backend.config import (
    CALIBRATION_TRIM_HEAD_FRAMES,
    DEFAULT_CALIBRATION_STD_THRESHOLD,
    DEFAULT_RIDGE_ALPHA,
    DEFAULT_RIDGE_ALPHAS,
    MIN_CALIBRATION_SAMPLES,
)
from backend.features import (
    FEATURE_DIM,
    FEATURE_MIN_SCALES,
    GAZE_FEATURE_COUNT,
    HEAD_FEATURE_COUNT,
)

MIN_HEAD_SWEEP_SAMPLES = 15


class SafeStandardScaler(StandardScaler):
    """StandardScaler with a physical minimum scale floor and z-score clipping.

    Prevents low-variance features (such as head pose axes that didn't move
    during calibration) from being amplified 100x+ and exploding quadratically
    inside ``PolynomialFeatures(degree=2)``.
    """

    def __init__(
        self,
        min_scales: Optional[Sequence[float]] = None,
        clip_z: float = 3.5,
    ) -> None:
        super().__init__()
        self.min_scales = min_scales
        self.clip_z = float(clip_z)

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None, sample_weight=None):
        super().fit(X, y, sample_weight=sample_weight)
        if self.scale_ is not None:
            if self.min_scales is not None and len(self.min_scales) == len(self.scale_):
                floor = np.asarray(self.min_scales, dtype=np.float64)
            elif len(self.scale_) == len(FEATURE_MIN_SCALES):
                floor = FEATURE_MIN_SCALES
            elif len(self.scale_) == GAZE_FEATURE_COUNT:
                floor = FEATURE_MIN_SCALES[:GAZE_FEATURE_COUNT]
            else:
                floor = np.full_like(self.scale_, 0.03, dtype=np.float64)
            self.scale_ = np.maximum(self.scale_, floor)
        return self

    def transform(self, X: np.ndarray, copy: Optional[bool] = None) -> np.ndarray:
        z = super().transform(X, copy=copy)
        if self.clip_z > 0:
            z = np.clip(z, -self.clip_z, self.clip_z)
        return z


@dataclass
class CalibrationSample:
    """Single calibration observation captured while fixating a target dot."""

    features: np.ndarray
    target_x: float
    target_y: float
    is_blinking: bool = False
    point_id: Optional[str] = None
    is_head_sweep: bool = False


@dataclass
class CalibrationMetrics:
    """Fit quality, cross-validation accuracy, head compensation, and outlier summary."""

    total_samples: int
    kept_samples: int
    rejected_blinks: int
    rejected_outliers: int
    num_points: int
    mean_error_norm: float
    cv_error_norm: float
    rmse_x: float
    rmse_y: float
    selected_alpha_x: float
    selected_alpha_y: float
    head_compensation_active: bool
    head_sweep_samples: int
    per_point_errors: list[dict[str, float | int | str]]
    quality_label: str

    def to_dict(self) -> dict:
        return asdict(self)


def _build_regression_pipeline(alpha: float = DEFAULT_RIDGE_ALPHA) -> Pipeline:
    """Create the StandardScaler -> Poly(2) -> Ridge pipeline."""
    return Pipeline(
        [
            ("scaler", SafeStandardScaler()),
            ("poly", PolynomialFeatures(degree=2)),
            ("ridge", Ridge(alpha=alpha)),
        ]
    )


def _build_vor_pipeline(alpha: float = 2.0) -> Pipeline:
    """Create the linear Ridge VOR head-pose -> eye-shift compensator."""
    return Pipeline(
        [
            (
                "scaler",
                SafeStandardScaler(
                    min_scales=FEATURE_MIN_SCALES[GAZE_FEATURE_COUNT:].tolist(),
                    clip_z=4.0,
                ),
            ),
            ("ridge", Ridge(alpha=alpha)),
        ]
    )


def _quality_label(error_norm: float) -> str:
    if error_norm <= 0.065:
        return "Excellent"
    if error_norm <= 0.105:
        return "Good"
    if error_norm <= 0.15:
        return "Fair"
    return "Needs Recalibration"


class GazeCalibrator:
    """Collects calibration frames, learns VOR head compensation, and fits (x, y) regressors."""

    def __init__(
        self,
        alpha: float = DEFAULT_RIDGE_ALPHA,
        std_threshold: float = DEFAULT_CALIBRATION_STD_THRESHOLD,
        auto_tune_alpha: bool = True,
        candidate_alphas: Sequence[float] = DEFAULT_RIDGE_ALPHAS,
        trim_head_frames: int = CALIBRATION_TRIM_HEAD_FRAMES,
    ) -> None:
        self.alpha = float(alpha)
        self.std_threshold = float(std_threshold)
        self.auto_tune_alpha = bool(auto_tune_alpha)
        self.candidate_alphas = tuple(float(a) for a in candidate_alphas)
        self.trim_head_frames = max(0, int(trim_head_frames))

        self._samples: list[CalibrationSample] = []
        self._vor_model: Optional[Pipeline] = None
        self._head_ref: Optional[np.ndarray] = None
        self._vor_zero: Optional[np.ndarray] = None
        self._model_x: Optional[Pipeline] = None
        self._model_y: Optional[Pipeline] = None
        self._metrics: Optional[CalibrationMetrics] = None

    @property
    def is_fitted(self) -> bool:
        return self._model_x is not None and self._model_y is not None

    @property
    def head_compensation_active(self) -> bool:
        return self._vor_model is not None and self._head_ref is not None

    @property
    def sample_count(self) -> int:
        return len(self._samples)

    @property
    def metrics(self) -> Optional[CalibrationMetrics]:
        return self._metrics

    def clear_samples(self) -> None:
        """Clear pending samples without discarding an existing fitted model."""
        self._samples.clear()

    def reset(self) -> None:
        """Reset all samples, VOR compensator, and fitted calibration model."""
        self._samples.clear()
        self._vor_model = None
        self._head_ref = None
        self._vor_zero = None
        self._model_x = None
        self._model_y = None
        self._metrics = None

    def add_sample(
        self,
        features: np.ndarray,
        target_x: float,
        target_y: float,
        is_blinking: bool = False,
        point_id: Optional[str] = None,
        is_head_sweep: bool = False,
    ) -> None:
        vec = np.asarray(features, dtype=np.float64).ravel()
        key = point_id or (
            "head_sweep" if is_head_sweep else f"{target_x:.4f},{target_y:.4f}"
        )
        self._samples.append(
            CalibrationSample(
                features=vec,
                target_x=float(target_x),
                target_y=float(target_y),
                is_blinking=bool(is_blinking),
                point_id=key,
                is_head_sweep=bool(is_head_sweep),
            )
        )

    def _filter_samples(
        self,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        list[str],
        np.ndarray,
        int,
        int,
    ]:
        """Split grid vs head-sweep samples, reject blinks, trim saccade tails, drop outliers."""
        grouped: dict[str, list[CalibrationSample]] = defaultdict(list)
        sweep_features: list[np.ndarray] = []
        rejected_blinks = 0

        for sample in self._samples:
            if sample.is_blinking:
                rejected_blinks += 1
                continue
            if not np.all(np.isfinite(sample.features)):
                continue
            if sample.is_head_sweep:
                sweep_features.append(sample.features)
                continue
            key = sample.point_id or f"{sample.target_x:.4f},{sample.target_y:.4f}"
            grouped[key].append(sample)

        kept_features: list[np.ndarray] = []
        kept_tx: list[float] = []
        kept_ty: list[float] = []
        kept_keys: list[str] = []
        rejected_outliers = 0

        for key, pt_samples in grouped.items():
            # Trim initial frames per dot if plenty were captured (avoids late saccades)
            if (
                self.trim_head_frames > 0
                and len(pt_samples) > self.trim_head_frames + 5
            ):
                pt_samples = pt_samples[self.trim_head_frames :]

            mat = np.vstack([s.features for s in pt_samples])
            if len(pt_samples) >= 3:
                median_vec = np.median(mat, axis=0)
                dists = np.linalg.norm(mat - median_vec, axis=1)
                dist_median = float(np.median(dists))
                dist_std = float(np.std(dists))

                if dist_std > 1e-9:
                    cutoff = dist_median + self.std_threshold * dist_std
                    mask = dists <= cutoff
                    if not np.any(mask):
                        mask[int(np.argmin(dists))] = True
                else:
                    mask = np.ones(len(pt_samples), dtype=bool)
            else:
                mask = np.ones(len(pt_samples), dtype=bool)

            for sample, keep in zip(pt_samples, mask):
                if keep:
                    kept_features.append(sample.features)
                    kept_tx.append(sample.target_x)
                    kept_ty.append(sample.target_y)
                    kept_keys.append(key)
                else:
                    rejected_outliers += 1

        X_sweep = (
            np.vstack(sweep_features)
            if sweep_features
            else np.empty((0, 0), dtype=np.float64)
        )

        if not kept_features:
            return (
                np.empty((0, 0), dtype=np.float64),
                np.empty((0,), dtype=np.float64),
                np.empty((0,), dtype=np.float64),
                [],
                X_sweep,
                rejected_blinks,
                rejected_outliers,
            )

        return (
            np.vstack(kept_features),
            np.array(kept_tx, dtype=np.float64),
            np.array(kept_ty, dtype=np.float64),
            kept_keys,
            X_sweep,
            rejected_blinks,
            rejected_outliers,
        )

    def _fit_vor_compensator(
        self,
        X_grid: np.ndarray,
        X_sweep: np.ndarray,
    ) -> tuple[Optional[Pipeline], Optional[np.ndarray], Optional[np.ndarray], int, int]:
        """Learn linear VOR head->eye compensation from fixed-target head-sweep frames.

        Returns ``(vor_model, head_ref, vor_zero, kept_sweep_count, rejected_sweep_outliers)``.
        """
        if (
            len(X_sweep) < MIN_HEAD_SWEEP_SAMPLES
            or X_grid.shape[1] != FEATURE_DIM
            or X_sweep.shape[1] != FEATURE_DIM
        ):
            return (None, None, None, 0, 0)

        head_ref = np.median(X_grid[:, GAZE_FEATURE_COUNT:], axis=0)
        E_sw = X_sweep[:, :GAZE_FEATURE_COUNT]
        H_sw = X_sweep[:, GAZE_FEATURE_COUNT:] - head_ref

        # Initial fit + residual-based outlier rejection (catches accidental glances off-center)
        vor_init = _build_vor_pipeline(alpha=2.0)
        vor_init.fit(H_sw, E_sw)
        residuals = np.linalg.norm(E_sw - vor_init.predict(H_sw), axis=1)
        res_med = float(np.median(residuals))
        res_std = float(np.std(residuals))

        if res_std > 1e-9:
            mask = residuals <= (res_med + self.std_threshold * res_std)
            if int(np.sum(mask)) >= MIN_HEAD_SWEEP_SAMPLES:
                H_clean = H_sw[mask]
                E_clean = E_sw[mask]
                rejected_sw = int(np.sum(~mask))
            else:
                H_clean, E_clean, rejected_sw = H_sw, E_sw, 0
        else:
            H_clean, E_clean, rejected_sw = H_sw, E_sw, 0

        vor = _build_vor_pipeline(alpha=2.0)
        vor.fit(H_clean, E_clean)
        vor_zero = vor.predict(np.zeros((1, HEAD_FEATURE_COUNT), dtype=np.float64))
        return (vor, head_ref, vor_zero, int(len(H_clean)), rejected_sw)

    @staticmethod
    def _apply_vor(
        X: np.ndarray,
        vor_model: Optional[Pipeline],
        head_ref: Optional[np.ndarray],
        vor_zero: Optional[np.ndarray],
    ) -> np.ndarray:
        """Subtract learned VOR eye counter-rotation so gaze features are head-invariant."""
        if vor_model is None or head_ref is None or vor_zero is None:
            return X
        E_raw = X[:, :GAZE_FEATURE_COUNT]
        H_rel = X[:, GAZE_FEATURE_COUNT:] - head_ref
        vor_shift = vor_model.predict(H_rel) - vor_zero
        return E_raw - vor_shift

    def _select_alpha_lopo(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        """Choose the Ridge alpha minimizing Leave-One-Point-Out CV error."""
        alphas = self.candidate_alphas if self.auto_tune_alpha else (self.alpha,)
        unique_groups = np.unique(groups)
        if len(unique_groups) < 5:
            pipe = _build_regression_pipeline(alpha=self.alpha).fit(X, y)
            return self.alpha, np.clip(pipe.predict(X), 0.0, 1.0)

        logo = LeaveOneGroupOut()
        best_alpha = self.alpha
        best_mse = float("inf")
        best_oof = np.zeros_like(y, dtype=np.float64)

        for alpha in alphas:
            oof = np.zeros_like(y, dtype=np.float64)
            for tr_idx, va_idx in logo.split(X, y, groups):
                pipe = _build_regression_pipeline(alpha=alpha)
                pipe.fit(X[tr_idx], y[tr_idx])
                oof[va_idx] = np.clip(pipe.predict(X[va_idx]), 0.0, 1.0)
            mse = float(np.mean((oof - y) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_alpha = alpha
                best_oof = oof

        return best_alpha, best_oof

    def fit(self) -> CalibrationMetrics:
        """Filter samples, fit optional VOR head compensator, tune & fit (x, y) models."""
        (
            X_grid,
            y_x,
            y_y,
            keys,
            X_sweep,
            rejected_blinks,
            rejected_outliers,
        ) = self._filter_samples()

        unique_points = sorted(set(keys))
        if len(X_grid) < MIN_CALIBRATION_SAMPLES or len(unique_points) < 3:
            raise ValueError(
                f"Not enough valid calibration samples ({len(X_grid)} kept across "
                f"{len(unique_points)} points). Ensure your face is visible and "
                "re-run calibration."
            )

        vor_model, head_ref, vor_zero, sweep_kept, sweep_rejected = (
            self._fit_vor_compensator(X_grid, X_sweep)
        )
        rejected_outliers += sweep_rejected

        X_model = self._apply_vor(X_grid, vor_model, head_ref, vor_zero)

        keys_arr = np.array(keys)
        alpha_x, oof_x = self._select_alpha_lopo(X_model, y_x, keys_arr)
        alpha_y, oof_y = self._select_alpha_lopo(X_model, y_y, keys_arr)

        model_x = _build_regression_pipeline(alpha=alpha_x)
        model_y = _build_regression_pipeline(alpha=alpha_y)
        model_x.fit(X_model, y_x)
        model_y.fit(X_model, y_y)

        pred_x = np.clip(model_x.predict(X_model), 0.0, 1.0)
        pred_y = np.clip(model_y.predict(X_model), 0.0, 1.0)

        err_x = pred_x - y_x
        err_y = pred_y - y_y
        euclid = np.hypot(err_x, err_y)
        cv_euclid = np.hypot(oof_x - y_x, oof_y - y_y)

        rmse_x = float(np.sqrt(np.mean((oof_x - y_x) ** 2)))
        rmse_y = float(np.sqrt(np.mean((oof_y - y_y) ** 2)))
        mean_error_norm = float(np.mean(euclid))
        cv_error_norm = float(np.mean(cv_euclid))

        per_point_errors: list[dict[str, float | int | str]] = []
        for pt_key in unique_points:
            idx = keys_arr == pt_key
            per_point_errors.append(
                {
                    "point_id": pt_key,
                    "target_x": float(y_x[idx][0]),
                    "target_y": float(y_y[idx][0]),
                    "mean_pred_x": float(np.mean(pred_x[idx])),
                    "mean_pred_y": float(np.mean(pred_y[idx])),
                    "mean_error_norm": float(np.mean(euclid[idx])),
                    "cv_error_norm": float(np.mean(cv_euclid[idx])),
                    "samples_kept": int(np.sum(idx)),
                }
            )

        self._vor_model = vor_model
        self._head_ref = head_ref
        self._vor_zero = vor_zero
        self._model_x = model_x
        self._model_y = model_y
        self._metrics = CalibrationMetrics(
            total_samples=len(self._samples),
            kept_samples=int(len(X_grid) + sweep_kept),
            rejected_blinks=int(rejected_blinks),
            rejected_outliers=int(rejected_outliers),
            num_points=len(unique_points),
            mean_error_norm=mean_error_norm,
            cv_error_norm=cv_error_norm,
            rmse_x=rmse_x,
            rmse_y=rmse_y,
            selected_alpha_x=float(alpha_x),
            selected_alpha_y=float(alpha_y),
            head_compensation_active=vor_model is not None,
            head_sweep_samples=sweep_kept,
            per_point_errors=per_point_errors,
            quality_label=_quality_label(cv_error_norm),
        )
        return self._metrics

    def predict(self, features: np.ndarray) -> tuple[float, float]:
        """Predict clamped normalized screen coordinates ``(x, y)`` in ``[0, 1]``."""
        if not self.is_fitted or self._model_x is None or self._model_y is None:
            raise RuntimeError("Calibrator has not been fitted yet.")
        row = np.asarray(features, dtype=np.float64).reshape(1, -1)
        row_comp = self._apply_vor(
            row, self._vor_model, self._head_ref, self._vor_zero
        )
        x = float(np.clip(self._model_x.predict(row_comp)[0], 0.0, 1.0))
        y = float(np.clip(self._model_y.predict(row_comp)[0], 0.0, 1.0))
        return (x, y)
