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


def decompose(
    v: RealSpectrogram,
    w_target: np.ndarray,
    config: NMFConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """半监督分解混合谱 V。

    固定目标字典 ``w_target``，另学一部 ``n_free_bases`` 的自由字典，联合拟合 V。

    Returns:
        (H_target, W_free, H_free)：目标激活、自由字典、自由激活。
        目标分量可由 ``w_target @ H_target`` 复原。
    """
    rng = np.random.default_rng(config.seed + 1)
    n_freq, n_frames = v.shape
    k_t = w_target.shape[1]

    h_t = rng.random((k_t, n_frames)) + _EPS
    if config.n_free_bases > 0:
        w_f = rng.random((n_freq, config.n_free_bases)) + _EPS
        h_f = rng.random((config.n_free_bases, n_frames)) + _EPS
    else:  # 退化为纯监督重构
        w_f = np.zeros((n_freq, 0))
        h_f = np.zeros((0, n_frames))

    gamma = _mu_exponent(config.beta)
    # TODO: 每次迭代都重算 hstack/vstack 与 W@H，大谱下可以缓存 w_target 部分提速
    for _ in range(config.max_iter):
        w = np.hstack([w_target, w_f])
        h = np.vstack([h_t, h_f])
        wh = w @ h + _EPS

        # 更新全部激活（目标 + 自由）
        num_h = w.T @ (wh ** (config.beta - 2.0) * v)
        den_h = w.T @ (wh ** (config.beta - 1.0)) + config.l1_activation + _EPS
        h *= (num_h / den_h) ** gamma
        h_t, h_f = h[:k_t], h[k_t:]

        # 只更新自由字典（目标字典保持固定）
        if config.n_free_bases > 0:
            wh = np.hstack([w_target, w_f]) @ np.vstack([h_t, h_f]) + _EPS
            num_w = (wh ** (config.beta - 2.0) * v) @ h_f.T
            den_w = (wh ** (config.beta - 1.0)) @ h_f.T + _EPS
            w_f *= (num_w / den_w) ** gamma
            w_f /= np.linalg.norm(w_f, ord=1, axis=0, keepdims=True) + _EPS

    return h_t, w_f, h_f
