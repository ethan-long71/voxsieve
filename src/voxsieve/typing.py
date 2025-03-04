"""公共类型别名。

VoxSieve 全程使用 numpy 数组。这里给几个语义化别名，让函数签名读起来
更接近论文里的记号：波形是一维实数组，谱是二维复数组，掩蔽是二维实数组。
"""

from __future__ import annotations

from typing import Union

import numpy as np
from numpy.typing import NDArray

#: 一维实值波形，形状 (samples,)。
Waveform = NDArray[np.floating]

#: 复数谱，形状 (freq_bins, frames)。
ComplexSpectrogram = NDArray[np.complexfloating]

#: 实值幅度谱 / 掩蔽，形状 (freq_bins, frames)。
RealSpectrogram = NDArray[np.floating]

#: 说话人嵌入向量，形状 (embed_dim,)。
EmbeddingVector = NDArray[np.floating]

#: 允许 int 或 float 作为标量参数传入。
Scalar = Union[int, float]
