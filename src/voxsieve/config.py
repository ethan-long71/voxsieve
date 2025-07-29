"""配置对象。

用 dataclass 集中管理超参数，既方便序列化，也让默认值一目了然。所有配置在
构造时做一次校验（``__post_init__``），把非法参数尽早挡在门外。
"""

from __future__ import annotations

from dataclasses import dataclass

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
