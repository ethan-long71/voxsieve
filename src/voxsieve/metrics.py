"""分离 / 提取质量指标。

核心是 SI-SDR（尺度不变信号失真比），语音分离领域的事实标准；另附普通 SNR
与"提升量" SI-SDRi。所有函数只接收一维波形。
"""

from __future__ import annotations

import numpy as np

from .exceptions import AudioShapeError
from .typing import Waveform

_EPS = 1e-9


def _check_pair(est: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    est = np.asarray(est, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    if est.ndim != 1 or ref.ndim != 1:
        raise AudioShapeError("指标函数只接受一维波形")
    n = min(len(est), len(ref))
    return est[:n], ref[:n]


def si_sdr(estimate: Waveform, reference: Waveform) -> float:
    """尺度不变 SDR（dB）。

    把估计投影到参考方向，用投影分量与误差分量的能量比，消除整体幅度缩放的
    影响。数值越大越好。
    """
    est, ref = _check_pair(estimate, reference)
    ref = ref - ref.mean()
    est = est - est.mean()
    alpha = np.dot(est, ref) / (np.dot(ref, ref) + _EPS)
    target = alpha * ref
    noise = est - target
    ratio = np.sum(target**2) / (np.sum(noise**2) + _EPS)
    return float(10.0 * np.log10(ratio + _EPS))


def snr(estimate: Waveform, reference: Waveform) -> float:
    """普通信噪比（dB），对幅度缩放敏感。"""
    est, ref = _check_pair(estimate, reference)
    noise = est - ref
    ratio = np.sum(ref**2) / (np.sum(noise**2) + _EPS)
    return float(10.0 * np.log10(ratio + _EPS))


def si_sdr_improvement(
    estimate: Waveform,
    reference: Waveform,
    mixture: Waveform,
) -> float:
    """SI-SDR 提升量：提取后相对于原混合的 SI-SDR 增益（dB）。"""
    return si_sdr(estimate, reference) - si_sdr(mixture, reference)
