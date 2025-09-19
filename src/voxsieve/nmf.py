"""半监督非负矩阵分解（NMF）。

给定幅度谱 ``V ≈ W @ H``，其中 W 是频谱基（字典），H 是随时间变化的激活。
半监督的含义：把 W 拆成两块 —— 目标说话人字典 ``W_t``（注册阶段学好后**固定**）
与自由字典 ``W_f``（在混合谱上现学，用来吸收干扰与噪声）。分解后，目标分量
就是 ``W_t @ H_t``。

支持 β 散度（β=1 为 KL，β=2 为欧氏，β=0 为 Itakura-Saito），用标准乘法更新，
可选 H 上的 L1 稀疏惩罚。
"""

from __future__ import annotations

import numpy as np

from .config import NMFConfig
from .typing import RealSpectrogram

_EPS = 1e-9


def _beta_divergence(v: np.ndarray, wh: np.ndarray, beta: float) -> float:
    """计算 β 散度 D_β(V || WH)，用于监控收敛。"""
    v = v + _EPS
    wh = wh + _EPS
    if beta == 1.0:  # KL
        return float(np.sum(v * np.log(v / wh) - v + wh))
    if beta == 2.0:  # 欧氏
        return float(0.5 * np.sum((v - wh) ** 2))
    # Itakura-Saito (beta == 0)
    return float(np.sum(v / wh - np.log(v / wh) - 1.0))


def _mu_exponent(beta: float) -> float:
    """β 散度乘法更新里的指数因子。"""
    if beta < 1.0:
        return 1.0 / (2.0 - beta)
    if beta > 2.0:
        return 1.0 / (beta - 1.0)
    return 1.0


def learn_dictionary(
    v: RealSpectrogram,
    n_bases: int,
    config: NMFConfig,
) -> np.ndarray:
    """在幅度谱 V 上无监督地学一部字典 W。

    用于注册阶段：从目标说话人的参考音里提取一组频谱基。返回形状
    ``(n_freq, n_bases)`` 且列已做 L1 归一化的字典。
    """
    rng = np.random.default_rng(config.seed)
    n_freq, n_frames = v.shape
    w = rng.random((n_freq, n_bases)) + _EPS
    h = rng.random((n_bases, n_frames)) + _EPS
    gamma = _mu_exponent(config.beta)

    prev = np.inf
    for it in range(config.max_iter):
        wh = w @ h + _EPS
        # 更新 H
        num_h = w.T @ (wh ** (config.beta - 2.0) * v)
        den_h = w.T @ (wh ** (config.beta - 1.0)) + config.l1_activation + _EPS
        h *= (num_h / den_h) ** gamma
        # 更新 W
        wh = w @ h + _EPS
        num_w = (wh ** (config.beta - 2.0) * v) @ h.T
        den_w = (wh ** (config.beta - 1.0)) @ h.T + _EPS
        w *= (num_w / den_w) ** gamma
        # 列归一化，避免 W、H 之间的尺度漂移
        w /= np.linalg.norm(w, ord=1, axis=0, keepdims=True) + _EPS

        if it % 10 == 0 or it == config.max_iter - 1:
            div = _beta_divergence(v, w @ h, config.beta)
            if prev - div < config.tol * max(prev, _EPS):
                break
            prev = div
    return w
