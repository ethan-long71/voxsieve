"""离线合成语音 —— 让示例与测试无需任何外部数据集。

用简单的源-滤波器模型合成"伪说话人"：一个带轻微抖动的基频脉冲串（声带）
经过若干共振峰滤波（声道）。不同说话人 = 不同基频 + 不同共振峰。虽然不是真人
语音，但它有稳定、可区分的谱包络，足以驱动注册 / 提取 / 评估的完整链路，并且
完全确定、可复现。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .typing import Waveform


@dataclass(frozen=True)
class SyntheticSpeaker:
    """一个伪说话人的声学参数。

    Attributes:
        f0: 基频（Hz）。
        formants: 共振峰中心频率（Hz）列表。
        jitter: 基频相对抖动，模拟自然嗓音的不稳定。
        seed: 该说话人的随机种子。
    """

    f0: float
    formants: tuple[float, ...]
    jitter: float = 0.02
    seed: int = 0


#: 几个预设的伪说话人，基频与共振峰刻意拉开距离，便于区分。
PRESET_SPEAKERS: dict[str, SyntheticSpeaker] = {
    "alto": SyntheticSpeaker(f0=180.0, formants=(600, 1000, 2400), seed=1),
    "bass": SyntheticSpeaker(f0=110.0, formants=(400, 900, 2100), seed=2),
    "tenor": SyntheticSpeaker(f0=140.0, formants=(500, 1500, 2600), seed=3),
    "soprano": SyntheticSpeaker(f0=240.0, formants=(700, 1200, 2900), seed=4),
}


def synth_speaker(
    speaker: SyntheticSpeaker,
    duration: float,
    sample_rate: int = 16000,
) -> Waveform:
    """合成一段指定时长（秒）的伪说话人语音。"""
    rng = np.random.default_rng(speaker.seed)
    n = int(duration * sample_rate)
    t = np.arange(n) / sample_rate

    # 带抖动的瞬时相位 → 基频脉冲串（声带激励）
    jitter = 1.0 + speaker.jitter * rng.standard_normal(n)
    phase = 2 * np.pi * np.cumsum(speaker.f0 * jitter) / sample_rate
    excitation = np.zeros(n)
    for k in range(1, 25):  # 谐波叠加，1/k 衰减
        excitation += np.sin(k * phase) / k

    # 共振峰：二阶带通的和，模拟声道传输
    voiced = np.zeros(n)
    for fc in speaker.formants:
        voiced += _formant_filter(excitation, fc, bw=90.0, sample_rate=sample_rate)

    # 加一点缓慢的幅度包络（音节起伏）
    env = 0.6 + 0.4 * np.sin(2 * np.pi * 3.0 * t + speaker.seed)
    out = voiced * env
    return _normalize(out)


def _formant_filter(x: np.ndarray, fc: float, bw: float, sample_rate: int) -> np.ndarray:
    """二阶谐振器（共振峰）滤波，纯 numpy 递推实现。"""
    r = np.exp(-np.pi * bw / sample_rate)
    theta = 2 * np.pi * fc / sample_rate
    a1 = -2 * r * np.cos(theta)
    a2 = r * r
    y = np.zeros_like(x)
    for i in range(len(x)):
        y[i] = x[i] - a1 * (y[i - 1] if i >= 1 else 0.0) - a2 * (y[i - 2] if i >= 2 else 0.0)
    return y


def pink_noise(n: int, seed: int = 0) -> Waveform:
    """近似粉红噪声（1/f），比白噪更接近真实环境噪声。"""
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(n)
    # 一阶 IIR 近似 1/f
    out = np.zeros(n)
    b = 0.0
    for i in range(n):
        b = 0.99 * b + 0.1 * white[i]
        out[i] = b
    return _normalize(out)


def mix_at_snr(
    target: Waveform,
    interference: Waveform,
    snr_db: float,
) -> Waveform:
    """按目标 SNR（dB）把干扰混到目标上，返回等长混合。"""
    n = min(len(target), len(interference))
    target, interference = target[:n], interference[:n]
    p_t = np.mean(target**2) + 1e-12
    p_i = np.mean(interference**2) + 1e-12
    scale = np.sqrt(p_t / (p_i * 10 ** (snr_db / 10.0)))
    return target + scale * interference


def _normalize(x: np.ndarray) -> np.ndarray:
    peak = np.max(np.abs(x)) + 1e-12
    return x / peak * 0.9
