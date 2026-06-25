"""VoxSieve —— 基于参考音注册的目标说话人提取框架（纯 Python 参考实现）。

VoxSieve 用经典信号处理方法，从含噪、重叠的混合语音中提取目标说话人：

1. 用一段参考音（enrollment）为目标说话人学习一部谱字典与说话人嵌入；
2. 在混合语音上做半监督 NMF —— 固定目标字典，另外学习一组自由基去
   拟合干扰说话人与背景噪声；
3. 由目标分量与残差分量构造软掩蔽（mask），并用说话人嵌入做时序门控；
4. 借助混合信号的相位重建目标波形。

整个流程只依赖 numpy / scipy，离线可运行，便于复现与教学。
"""

from __future__ import annotations

from .config import ExtractConfig, NMFConfig, STFTConfig
from .embedding import SpeakerEmbedding, cosine_similarity
from .enroll import SpeakerProfile, enroll
from .extract import Extractor, extract
from .io import load_wav, save_wav
from .metrics import si_sdr, si_sdr_improvement, snr
from .stft import STFT

__all__ = [
    "STFT",
    "ExtractConfig",
    "Extractor",
    "NMFConfig",
    "STFTConfig",
    "SpeakerEmbedding",
    "SpeakerProfile",
    "cosine_similarity",
    "enroll",
    "extract",
    "load_wav",
    "save_wav",
    "si_sdr",
    "si_sdr_improvement",
    "snr",
]

__version__ = "0.3.0"
