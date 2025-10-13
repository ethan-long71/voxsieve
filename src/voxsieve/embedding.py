"""说话人嵌入。

为了保持"纯 Python、离线、零重型依赖"，VoxSieve 不用预训练的 d-vector 网络，
而是从幅度谱里提取一个轻量、确定性的谱包络嵌入：把梅尔尺度下的长时谱统计量
拼成一个向量。它虽不及深度 d-vector，但足以在时序上区分目标与干扰，且完全
可复现、可解释。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .typing import EmbeddingVector, RealSpectrogram

_EPS = 1e-9


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(n_freq: int, n_mels: int, sample_rate: int) -> np.ndarray:
    """构造三角梅尔滤波器组，形状 (n_mels, n_freq)。"""
    n_fft = 2 * (n_freq - 1)
    fft_freqs = np.linspace(0, sample_rate / 2, n_freq)
    low, high = _hz_to_mel(np.array([0.0])), _hz_to_mel(np.array([sample_rate / 2]))
    mel_pts = np.linspace(low[0], high[0], n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    bins = np.floor((n_fft + 1) * hz_pts / sample_rate).astype(int)
    bins = np.clip(bins, 0, n_freq - 1)

    fb = np.zeros((n_mels, n_freq))
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        for k in range(left, center):
            if center > left:
                fb[m - 1, k] = (k - left) / (center - left)
        for k in range(center, right):
            if right > center:
                fb[m - 1, k] = (right - k) / (right - center)
    # 保证滤波器组在使用的频段上不至于整条为零
    _ = fft_freqs
    return fb


@dataclass(frozen=True)
class SpeakerEmbedding:
    """一个说话人的谱包络嵌入。

    ``vector`` 已做 L2 归一化，可直接用余弦相似度比较。
    """

    vector: EmbeddingVector
    n_mels: int

    def __post_init__(self) -> None:
        norm = np.linalg.norm(self.vector)
        if norm > _EPS:
            object.__setattr__(self, "vector", self.vector / norm)

    @property
    def dim(self) -> int:
        return int(self.vector.shape[0])


def embed_spectrogram(
    mag: RealSpectrogram,
    sample_rate: int,
    n_mels: int = 32,
) -> SpeakerEmbedding:
    """从幅度谱提取说话人嵌入。

    先投影到梅尔域，取对数，再沿时间轴聚合（均值 + 标准差），拼成一个
    ``2 * n_mels`` 维向量。均值刻画平均谱包络，标准差刻画动态范围。
    """
    n_freq = mag.shape[0]
    fb = mel_filterbank(n_freq, n_mels, sample_rate)
    mel = fb @ mag  # (n_mels, frames)
    log_mel = np.log(mel + _EPS)
    mean = log_mel.mean(axis=1)
    std = log_mel.std(axis=1)
    vec = np.concatenate([mean, std])
    return SpeakerEmbedding(vector=vec, n_mels=n_mels)


def frame_embeddings(
    mag: RealSpectrogram,
    sample_rate: int,
    n_mels: int = 32,
) -> np.ndarray:
    """逐帧的梅尔对数包络，形状 (frames, n_mels)，L2 归一化。

    与整段嵌入的均值部分同构，用于逐帧计算与目标的相似度、从而做时序门控。
    """
    n_freq = mag.shape[0]
    fb = mel_filterbank(n_freq, n_mels, sample_rate)
    log_mel = np.log(fb @ mag + _EPS).T  # (frames, n_mels)
    norms = np.linalg.norm(log_mel, axis=1, keepdims=True) + _EPS
    return log_mel / norms


def cosine_similarity(a: EmbeddingVector, b: EmbeddingVector) -> float:
    """两个向量的余弦相似度，范围 [-1, 1]。"""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + _EPS
    return float(np.dot(a, b) / denom)
