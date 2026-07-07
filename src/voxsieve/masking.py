"""由 NMF 分量构造软掩蔽。

分解得到目标能量 ``|W_t H_t|`` 与残差能量 ``|W_f H_f|`` 后，用维纳式比值构造
掩蔽，再可选地用说话人嵌入的逐帧相似度做时序门控 —— 当某一帧整体更像目标
说话人时，放大其掩蔽；更像干扰时，压低。
"""

from __future__ import annotations

import numpy as np

from .config import ExtractConfig
from .typing import RealSpectrogram

_EPS = 1e-9


def wiener_mask(
    target_energy: RealSpectrogram,
    residual_energy: RealSpectrogram,
    exponent: float = 1.0,
    floor: float = 0.0,
) -> RealSpectrogram:
    """维纳式比值掩蔽 ``T / (T + R)``。

    Args:
        target_energy: 目标分量幅度谱（或功率谱）。
        residual_energy: 残差（干扰 + 噪声）分量。
        exponent: 锐化指数，>1 更激进地抑制干扰。
        floor: 掩蔽下限，避免完全静音。
    """
    mask = target_energy / (target_energy + residual_energy + _EPS)
    if exponent != 1.0:
        mask = mask**exponent
    if floor > 0.0:
        mask = floor + (1.0 - floor) * mask
    # clip 到 [0,1]，避免数值误差导致的越界
    return np.clip(mask, 0.0, 1.0)
