"""pytest 共享夹具。"""

from __future__ import annotations

import numpy as np
import pytest

from voxsieve.simulation import PRESET_SPEAKERS, mix_at_snr, synth_speaker

SR = 16000


@pytest.fixture(scope="session")
def sample_rate() -> int:
    return SR


@pytest.fixture()
def target_wav() -> np.ndarray:
    return synth_speaker(PRESET_SPEAKERS["alto"], duration=1.5, sample_rate=SR)


@pytest.fixture()
def reference_wav() -> np.ndarray:
    # 与 target 同一说话人，但不同实现（不同时长），模拟真实注册场景
    return synth_speaker(PRESET_SPEAKERS["alto"], duration=1.0, sample_rate=SR)


@pytest.fixture()
def interferer_wav() -> np.ndarray:
    return synth_speaker(PRESET_SPEAKERS["bass"], duration=1.5, sample_rate=SR)


@pytest.fixture()
def mixture_wav(target_wav: np.ndarray, interferer_wav: np.ndarray) -> np.ndarray:
    return mix_at_snr(target_wav, interferer_wav, snr_db=0.0)
