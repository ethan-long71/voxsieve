"""WAV 读写往返测试。"""

from __future__ import annotations

import numpy as np

from voxsieve.io import load_wav, save_wav
from voxsieve.simulation import PRESET_SPEAKERS, synth_speaker


def test_wav_roundtrip(tmp_path):
    sr = 16000
    wav = synth_speaker(PRESET_SPEAKERS["tenor"], duration=0.5, sample_rate=sr)
    path = tmp_path / "x.wav"
    save_wav(path, wav, sr)
    loaded, sr2 = load_wav(path)
    assert sr2 == sr
    assert np.max(np.abs(loaded - wav)) < 2e-4  # 16-bit 量化误差应很小


def test_save_clips_out_of_range(tmp_path):
    sr = 16000
    loud = np.full(1000, 3.0)  # 越界应被截幅而非溢出
    path = tmp_path / "loud.wav"
    save_wav(path, loud, sr)
    back, _ = load_wav(path)
    assert np.all(np.abs(back) <= 1.0)
