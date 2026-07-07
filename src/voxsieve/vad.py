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


def energy_vad(
    wav: Waveform,
    hop: int,
    *,
    threshold_db: float = 25.0,
    smooth: int = 3,
) -> np.ndarray:
    """返回逐帧的布尔语音掩蔽。

    Args:
        wav: 输入波形。
        hop: 帧移，需与后续 STFT 一致，方便把帧掩蔽映射回样本。
        threshold_db: 相对峰值能量往下 ``threshold_db`` dB 以内算作语音。
        smooth: 形态学闭运算的半径（帧），填平短暂的能量凹陷。

    Returns:
        形状 (n_frames,) 的布尔数组。
    """
    wav = np.asarray(wav, dtype=np.float64)
    if wav.size == 0:
        return np.zeros(0, dtype=bool)
    energy = frame_energy(wav, hop)
    if len(energy) == 0:
        return np.zeros(0, dtype=bool)
    peak = np.max(energy)
    active = energy > (peak - threshold_db)
    if smooth > 0:
        active = _binary_close(active, smooth)
    return active


def _binary_close(mask: np.ndarray, radius: int) -> np.ndarray:
    """一维二值闭运算（先膨胀后腐蚀），平滑掉细小的空洞。"""
    dilated = _dilate(mask, radius)
    return _erode(dilated, radius)


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    out = mask.copy()
    for shift in range(1, radius + 1):
        out[shift:] |= mask[:-shift]
        out[:-shift] |= mask[shift:]
    return out


def _erode(mask: np.ndarray, radius: int) -> np.ndarray:
    out = mask.copy()
    for shift in range(1, radius + 1):
        out[shift:] &= mask[:-shift]
        out[:-shift] &= mask[shift:]
    return out
