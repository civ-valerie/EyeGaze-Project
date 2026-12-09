"""One-Euro Filter implementation for low-latency gaze smoothing.

Reference:
    Géry Casiez, Nicolas Roussel, Daniel Vogel. "1€ Filter: A Simple Speed-based
    Low-pass Filter for Noisy Input in Interactive Systems", CHI 2012.
"""

from __future__ import annotations

import math
from typing import Optional

from backend.config import (
    DEFAULT_ONE_EURO_BETA,
    DEFAULT_ONE_EURO_D_CUTOFF,
    DEFAULT_ONE_EURO_MIN_CUTOFF,
)


class _LowPassFilter:
    """First-order exponential low-pass filter."""

    def __init__(self) -> None:
        self._initialized = False
        self._y = 0.0

    @property
    def last_value(self) -> float:
        return self._y

    def reset(self) -> None:
        self._initialized = False
        self._y = 0.0

    def filter(self, value: float, alpha: float) -> float:
        if not self._initialized:
            self._y = value
            self._initialized = True
        else:
            self._y = alpha * value + (1.0 - alpha) * self._y
        return self._y


class OneEuroFilter:
    """1D One-Euro Filter balancing fixation stability and saccade responsiveness."""

    def __init__(
        self,
        min_cutoff: float = DEFAULT_ONE_EURO_MIN_CUTOFF,
        beta: float = DEFAULT_ONE_EURO_BETA,
        d_cutoff: float = DEFAULT_ONE_EURO_D_CUTOFF,
    ) -> None:
        if min_cutoff <= 0 or d_cutoff <= 0 or beta < 0:
            raise ValueError("min_cutoff and d_cutoff must be > 0, and beta >= 0.")
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)

        self._x_filter = _LowPassFilter()
        self._dx_filter = _LowPassFilter()
        self._last_timestamp: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self._x_filter.reset()
        self._dx_filter.reset()
        self._last_timestamp = None

    def update_params(
        self,
        min_cutoff: Optional[float] = None,
        beta: Optional[float] = None,
        d_cutoff: Optional[float] = None,
    ) -> None:
        if min_cutoff is not None:
            if min_cutoff <= 0:
                raise ValueError("min_cutoff must be > 0")
            self.min_cutoff = float(min_cutoff)
        if beta is not None:
            if beta < 0:
                raise ValueError("beta must be >= 0")
            self.beta = float(beta)
        if d_cutoff is not None:
            if d_cutoff <= 0:
                raise ValueError("d_cutoff must be > 0")
            self.d_cutoff = float(d_cutoff)

    def filter(self, value: float, timestamp: float) -> float:
        """Filter a single scalar sample at ``timestamp`` (seconds)."""
        if self._last_timestamp is None:
            self._last_timestamp = timestamp
            self._dx_filter.filter(0.0, alpha=1.0)
            return self._x_filter.filter(value, alpha=1.0)

        dt = max(float(timestamp - self._last_timestamp), 1e-4)
        self._last_timestamp = timestamp

        dx = (value - self._x_filter.last_value) / dt
        edx = self._dx_filter.filter(dx, alpha=self._alpha(self.d_cutoff, dt))

        cutoff = self.min_cutoff + self.beta * abs(edx)
        return self._x_filter.filter(value, alpha=self._alpha(cutoff, dt))


class OneEuroFilter2D:
    """2D One-Euro Filter for normalized gaze (x, y) coordinates."""

    def __init__(
        self,
        min_cutoff: float = DEFAULT_ONE_EURO_MIN_CUTOFF,
        beta: float = DEFAULT_ONE_EURO_BETA,
        d_cutoff: float = DEFAULT_ONE_EURO_D_CUTOFF,
    ) -> None:
        self._fx = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self._fy = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)

    @property
    def min_cutoff(self) -> float:
        return self._fx.min_cutoff

    @property
    def beta(self) -> float:
        return self._fx.beta

    @property
    def d_cutoff(self) -> float:
        return self._fx.d_cutoff

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()

    def update_params(
        self,
        min_cutoff: Optional[float] = None,
        beta: Optional[float] = None,
        d_cutoff: Optional[float] = None,
    ) -> None:
        self._fx.update_params(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self._fy.update_params(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)

    def filter(self, x: float, y: float, timestamp: float) -> tuple[float, float]:
        return (
            self._fx.filter(x, timestamp),
            self._fy.filter(y, timestamp),
        )
