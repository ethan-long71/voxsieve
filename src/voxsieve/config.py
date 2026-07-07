"""配置对象。

用 dataclass 集中管理超参数。所有配置在构造时做一次校验，把非法参数尽早挡住。
"""

from __future__ import annotations

from dataclasses import dataclass

from .exceptions import ConfigError


@dataclass(frozen=True)
class STFTConfig:
    """短时傅里叶变换的参数。"""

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
                f"hop_length ({self.hop_length}) 不应大于 n_fft ({self.n_fft})"
            )
        if self.sample_rate <= 0:
            raise ConfigError(f"sample_rate 必须为正，收到 {self.sample_rate}")

    @property
    def n_freq(self) -> int:
        """单边谱的频点数。"""
        return self.n_fft // 2 + 1
