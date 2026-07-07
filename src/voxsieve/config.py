"""配置对象。

用 dataclass 集中管理超参数，既方便序列化，也让默认值一目了然。所有配置在
构造时做一次校验（``__post_init__``），把非法参数尽早挡在门外。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .exceptions import ConfigError


@dataclass(frozen=True)
class STFTConfig:
    """短时傅里叶变换的参数。

    Attributes:
        n_fft: FFT 点数，同时是分析窗长度。
        hop_length: 帧移（样本数）。默认取 ``n_fft // 4``。
        window: 窗类型，传给 :func:`scipy.signal.get_window`。
        center: 是否对信号两端做居中填充，使第 t 帧以 ``t * hop`` 为中心。
        sample_rate: 采样率（Hz），仅用于把帧数换算成时间。
    """

    n_fft: int = 512
    hop_length: int = 128
    window: str = "hann"
    center: bool = True
    sample_rate: int = 16000

    def __post_init__(self) -> None:
        if self.n_fft <= 0:
            raise ConfigError(f"n_fft 必须为正，收到 {self.n_fft}")
        if self.hop_length <= 0:
            raise ConfigError(f"hop_length 必须为正，收到 {self.hop_length}")
        if self.hop_length > self.n_fft:
            raise ConfigError(
                f"hop_length ({self.hop_length}) 不应大于 n_fft ({self.n_fft})，"
                "否则相邻帧之间会漏掉样本"
            )
        if self.sample_rate <= 0:
            raise ConfigError(f"sample_rate 必须为正，收到 {self.sample_rate}")

    @property
    def n_freq(self) -> int:
        """单边谱的频点数。"""
        return self.n_fft // 2 + 1


@dataclass(frozen=True)
class NMFConfig:
    """半监督 NMF 的参数。

    Attributes:
        n_target_bases: 目标说话人字典的基向量个数。
        n_free_bases: 拟合干扰 / 噪声的自由基个数。
        max_iter: 乘法更新的最大迭代次数。
        tol: 相对重构误差的收敛阈值。
        beta: β 散度的阶数（1=KL，2=欧氏，0=IS）。
        l1_activation: 激活矩阵 H 上的 L1 稀疏惩罚系数。
        seed: 随机初始化用的种子，保证可复现。
    """

    n_target_bases: int = 32
    n_free_bases: int = 16
    max_iter: int = 200
    tol: float = 1e-4
    beta: float = 1.0
    l1_activation: float = 0.0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.n_target_bases <= 0:
            raise ConfigError("n_target_bases 必须为正")
        if self.n_free_bases < 0:
            raise ConfigError("n_free_bases 不能为负")
        if self.max_iter <= 0:
            raise ConfigError("max_iter 必须为正")
        if self.beta not in (0.0, 1.0, 2.0):
            raise ConfigError("beta 目前仅支持 0（IS）、1（KL）、2（欧氏）")
        if self.l1_activation < 0:
            raise ConfigError("l1_activation 不能为负")


@dataclass(frozen=True)
class ExtractConfig:
    """一次目标说话人提取的顶层配置。

    把 STFT、NMF 与掩蔽相关的旋钮聚合在一起，方便整体传递与序列化。
    """

    stft: STFTConfig = field(default_factory=STFTConfig)
    nmf: NMFConfig = field(default_factory=NMFConfig)
    #: 软掩蔽的锐化指数，>1 更激进地抑制干扰。
    mask_exponent: float = 1.0
    #: 掩蔽下限，避免完全静音导致的音质空洞。
    mask_floor: float = 0.0
    #: 是否用说话人嵌入相似度对掩蔽做时序门控。
    use_embedding_gate: bool = True
    #: 门控温度，越小越接近硬门控。
    gate_temperature: float = 0.1

    def __post_init__(self) -> None:
        if self.mask_exponent <= 0:
            raise ConfigError("mask_exponent 必须为正")
        if not 0.0 <= self.mask_floor < 1.0:
            raise ConfigError("mask_floor 应落在 [0, 1) 区间")
        if self.gate_temperature <= 0:
            raise ConfigError("gate_temperature 必须为正")
