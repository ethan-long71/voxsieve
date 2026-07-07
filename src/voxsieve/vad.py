"""简单的能量 VAD（语音活动检测）。

用于注册阶段裁掉静音。做法很朴素：逐帧算短时能量，取相对最大能量的
自适应阈值，再做一点形态学平滑，避免把爆破音之间的停顿误切掉。
"""

from __future__ import annotations

import numpy as np

from .typing import Waveform

_EPS = 1e-9


def frame_energy(wav: Waveform, hop: int, frame_len: int | None = None) -> np.ndarray:
    """逐帧短时能量（dB），帧数 = ceil(len / hop)。"""
    wav = np.asarray(wav, dtype=np.float64)
    frame_len = frame_len or 2 * hop
    n_frames = max(1, int(np.ceil(len(wav) / hop)))
    energy = np.zeros(n_frames)
    for i in range(n_frames):
        seg = wav[i * hop : i * hop + frame_len]
        energy[i] = np.sum(seg**2) + _EPS
    return 10.0 * np.log10(energy)
