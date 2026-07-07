"""VoxSieve —— 基于参考音注册的目标说话人提取框架（纯 Python 参考实现）。

VoxSieve 用经典信号处理方法，从含噪、重叠的混合语音中提取目标说话人。
整个流程只依赖 numpy / scipy，离线可运行，便于复现与教学。
"""

from __future__ import annotations

from .config import ExtractConfig, NMFConfig, STFTConfig
from .io import load_wav, save_wav
from .metrics import si_sdr, si_sdr_improvement, snr
from .stft import STFT

__all__ = [
    "ExtractConfig",
    "NMFConfig",
    "STFTConfig",
    "load_wav",
    "save_wav",
    "si_sdr",
    "si_sdr_improvement",
    "snr",
    "STFT",
]

__version__ = "0.1.0"
