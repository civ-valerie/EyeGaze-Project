"""Unit tests for the 1D and 2D One-Euro Filter."""

import numpy as np
import pytest

from backend.smoothing import OneEuroFilter, OneEuroFilter2D


def test_one_euro_reduces_fixation_jitter():
    rng = np.random.default_rng(42)
    f = OneEuroFilter(min_cutoff=0.8, beta=0.05, d_cutoff=1.0)

    raw = 0.5 + rng.normal(0.0, 0.03, size=120)
    filtered = [f.filter(float(val), t / 30.0) for t, val in enumerate(raw)]

    # Ignore warm-up frames and compare variance
    assert np.std(filtered[15:]) < np.std(raw[15:]) * 0.5


def test_one_euro_saccade_responsiveness_with_beta():
    """Higher beta should track a sudden saccade step noticeably faster."""
    slow = OneEuroFilter(min_cutoff=0.5, beta=0.0, d_cutoff=1.0)
    adaptive = OneEuroFilter(min_cutoff=0.5, beta=0.3, d_cutoff=1.0)

    dt = 1.0 / 30.0
    for i in range(15):
        t = i * dt
        slow.filter(0.2, t)
        adaptive.filter(0.2, t)

    # Sudden saccade from 0.2 -> 0.8
    for i in range(15, 22):
        t = i * dt
        y_slow = slow.filter(0.8, t)
        y_adaptive = adaptive.filter(0.8, t)

    assert y_adaptive > y_slow
    assert abs(0.8 - y_adaptive) < abs(0.8 - y_slow)


def test_one_euro_2d_reset_and_param_update():
    f2d = OneEuroFilter2D(min_cutoff=1.0, beta=0.05, d_cutoff=1.0)
    x0, y0 = f2d.filter(0.25, 0.75, 1.0)
    assert (x0, y0) == (0.25, 0.75)

    f2d.update_params(min_cutoff=2.0, beta=0.1, d_cutoff=1.5)
    assert f2d.min_cutoff == 2.0
    assert f2d.beta == 0.1
    assert f2d.d_cutoff == 1.5

    f2d.reset()
    x1, y1 = f2d.filter(0.9, 0.1, 2.0)
    assert (x1, y1) == (0.9, 0.1)


def test_one_euro_rejects_invalid_params():
    with pytest.raises(ValueError):
        OneEuroFilter(min_cutoff=0.0)
    with pytest.raises(ValueError):
        OneEuroFilter(beta=-0.1)
    with pytest.raises(ValueError):
        OneEuroFilter(d_cutoff=-1.0)
