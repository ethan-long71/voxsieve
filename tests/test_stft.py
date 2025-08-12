"""STFT 完美重建与形状测试。"""

from __future__ import annotations

import numpy as np
import pytest

from voxsieve.config import STFTConfig
from voxsieve.exceptions import AudioShapeError
from voxsieve.stft import STFT


def test_forward_shape():
    stft = STFT(STFTConfig(n_fft=512, hop_length=128))
    wav = np.random.default_rng(0).standard_normal(16000)
    spec = stft.forward(wav)
    assert spec.shape[0] == 512 // 2 + 1
    assert np.iscomplexobj(spec)


def test_perfect_reconstruction():
    stft = STFT(STFTConfig(n_fft=512, hop_length=128))
    rng = np.random.default_rng(1)
    wav = rng.standard_normal(8000)
    spec = stft.forward(wav)
    rec = stft.inverse(spec, length=len(wav))
    # COLA 加权重叠相加应能高精度重建
    assert np.max(np.abs(rec - wav)) < 1e-6


def test_reconstruction_various_hops():
    for hop in (64, 128, 256):
        stft = STFT(STFTConfig(n_fft=512, hop_length=hop))
        wav = np.sin(2 * np.pi * 220 * np.arange(4000) / 16000)
        rec = stft.inverse(stft.forward(wav), length=len(wav))
        assert np.max(np.abs(rec - wav)) < 1e-6


def test_magnitude_nonnegative():
    stft = STFT()
    wav = np.random.default_rng(2).standard_normal(4000)
    mag = stft.magnitude(wav)
    assert np.all(mag >= 0.0)


def test_forward_rejects_2d():
    stft = STFT()
    with pytest.raises(AudioShapeError):
        stft.forward(np.zeros((2, 100)))


def test_window_readonly_copy():
    stft = STFT()
    w = stft.window
    w[:] = 0.0
    assert not np.allclose(stft.window, 0.0)
