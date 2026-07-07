"""SI-SDR / SNR / SI-SDRi 指标测试。"""

from __future__ import annotations

import numpy as np

from voxsieve.metrics import si_sdr, si_sdr_improvement, snr


def test_si_sdr_perfect_is_high():
    x = np.random.default_rng(0).standard_normal(2000)
    assert si_sdr(x, x) > 100.0


def test_si_sdr_scale_invariant():
    rng = np.random.default_rng(1)
    ref = rng.standard_normal(2000)
    est = ref + 0.3 * rng.standard_normal(2000)  # 带真实误差，避开 noise≈0 的退化情形
    assert abs(si_sdr(3.5 * est, ref) - si_sdr(est, ref)) < 1e-6


def test_snr_matches_when_equal():
    x = np.random.default_rng(2).standard_normal(1000)
    assert snr(x, x) > 100.0


def test_si_sdr_improvement_sign():
    rng = np.random.default_rng(3)
    ref = rng.standard_normal(2000)
    mixture = ref + 2.0 * rng.standard_normal(2000)
    est = ref + 0.2 * rng.standard_normal(2000)
    assert si_sdr_improvement(est, ref, mixture) > 0.0
