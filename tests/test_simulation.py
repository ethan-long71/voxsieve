"""合成信号与混合工具测试。"""

from __future__ import annotations

import numpy as np

from voxsieve.metrics import si_sdr
from voxsieve.simulation import (
    PRESET_SPEAKERS,
    mix_at_snr,
    pink_noise,
    synth_speaker,
)

SR = 16000


def test_synth_speaker_length_and_range():
    wav = synth_speaker(PRESET_SPEAKERS["alto"], duration=1.0, sample_rate=SR)
    assert len(wav) == SR
    assert np.max(np.abs(wav)) <= 1.0


def test_synth_deterministic():
    a = synth_speaker(PRESET_SPEAKERS["bass"], 0.5, SR)
    b = synth_speaker(PRESET_SPEAKERS["bass"], 0.5, SR)
    assert np.allclose(a, b)


def test_distinct_speakers_differ():
    a = synth_speaker(PRESET_SPEAKERS["alto"], 1.0, SR)
    b = synth_speaker(PRESET_SPEAKERS["bass"], 1.0, SR)
    assert not np.allclose(a, b)


def test_mix_at_snr_controls_ratio():
    target = synth_speaker(PRESET_SPEAKERS["alto"], 1.0, SR)
    interferer = synth_speaker(PRESET_SPEAKERS["bass"], 1.0, SR)
    # 目标对干扰的 SI-SDR 应随设定 SNR 单调上升
    low = si_sdr(mix_at_snr(target, interferer, -5.0), target)
    high = si_sdr(mix_at_snr(target, interferer, 5.0), target)
    assert high > low


def test_pink_noise_length():
    assert len(pink_noise(4000, seed=1)) == 4000
