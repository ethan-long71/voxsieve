"""VAD 与配置校验测试。"""

from __future__ import annotations

import numpy as np
import pytest

from voxsieve.config import ExtractConfig, NMFConfig, STFTConfig
from voxsieve.exceptions import ConfigError
from voxsieve.vad import energy_vad, frame_energy


def test_vad_detects_speech_gap():
    sr = 16000
    speech = np.random.default_rng(5).standard_normal(sr) * 0.5
    silence = np.zeros(sr // 2)
    wav = np.concatenate([silence, speech, silence])
    mask = energy_vad(wav, hop=128)
    assert mask.any()
    assert not mask.all()  # 静音段应被判为非语音


def test_frame_energy_length():
    wav = np.zeros(16000)
    e = frame_energy(wav, hop=128)
    assert len(e) == int(np.ceil(16000 / 128))


def test_vad_empty_input():
    # 空输入不应崩溃，且不应判出任何语音帧
    mask = energy_vad(np.zeros(0), hop=128)
    assert not mask.any()


def test_config_rejects_bad_hop():
    with pytest.raises(ConfigError):
        STFTConfig(n_fft=256, hop_length=512)


def test_config_rejects_bad_beta():
    with pytest.raises(ConfigError):
        NMFConfig(beta=1.5)


def test_extract_config_mask_floor_bounds():
    with pytest.raises(ConfigError):
        ExtractConfig(mask_floor=1.5)


def test_stft_config_n_freq():
    assert STFTConfig(n_fft=512).n_freq == 257
