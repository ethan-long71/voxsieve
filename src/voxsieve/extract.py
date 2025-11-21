"""目标说话人提取的主流程。

把注册档案（:class:`SpeakerProfile`）与一段混合语音送进来，输出提取到的目标
波形。内部串起四步：STFT → 半监督 NMF → 组装掩蔽 → 用混合相位做 iSTFT。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import ExtractConfig
from .embedding import frame_embeddings
from .enroll import SpeakerProfile
from .exceptions import AudioShapeError
from .masking import build_mask
from .nmf import decompose
from .stft import STFT
from .typing import RealSpectrogram, Waveform

_EPS = 1e-9


@dataclass(frozen=True)
class ExtractionResult:
    """一次提取的完整产物，便于诊断与可视化。

    Attributes:
        waveform: 提取到的目标波形。
        mask: 最终使用的时频掩蔽。
        target_energy: NMF 复原的目标幅度谱。
        residual_energy: NMF 复原的残差幅度谱。
    """

    waveform: Waveform
    mask: RealSpectrogram
    target_energy: RealSpectrogram
    residual_energy: RealSpectrogram


class Extractor:
    """可复用的目标说话人提取器。

    一个实例绑定一份注册档案与一套配置，可对多段混合语音反复调用。
    """

    def __init__(self, profile: SpeakerProfile, config: ExtractConfig | None = None) -> None:
        self.profile = profile
        self.config = config or ExtractConfig()
        self.stft = STFT(self.config.stft)
        if profile.sample_rate != self.config.stft.sample_rate:
            raise AudioShapeError(
                f"注册采样率 {profile.sample_rate} 与提取配置 "
                f"{self.config.stft.sample_rate} 不一致"
            )

    def __call__(self, mixture: Waveform) -> ExtractionResult:
        return self.run(mixture)

    def run(self, mixture: Waveform) -> ExtractionResult:
        """对一段混合语音执行提取，返回完整结果。"""
        mix = np.asarray(mixture, dtype=np.float64)
        if mix.ndim != 1:
            raise AudioShapeError(f"mixture 必须是一维波形，收到 {mix.ndim} 维")

        spec = self.stft.forward(mix)
        mag = np.abs(spec)
        phase = spec / (mag + _EPS)

        h_t, w_f, h_f = decompose(mag, self.profile.dictionary, self.config.nmf)
        target_energy = self.profile.dictionary @ h_t
        residual_energy = w_f @ h_f if w_f.shape[1] > 0 else np.zeros_like(target_energy)

        similarity = self._frame_similarity(mag) if self.config.use_embedding_gate else None
        mask = build_mask(target_energy, residual_energy, similarity, self.config)

        target_spec = mask * mag * phase
        waveform = self.stft.inverse(target_spec, length=len(mix))
        return ExtractionResult(
            waveform=waveform,
            mask=mask,
            target_energy=target_energy,
            residual_energy=residual_energy,
        )

    def _frame_similarity(self, mag: RealSpectrogram) -> np.ndarray:
        """逐帧包络与目标嵌入均值部分的余弦相似度。"""
        frames = frame_embeddings(mag, self.config.stft.sample_rate, self.profile.embedding.n_mels)
        ref = self.profile.embedding.vector[: self.profile.embedding.n_mels]
        ref = ref / (np.linalg.norm(ref) + _EPS)
        return frames @ ref


def extract(
    mixture: Waveform,
    profile: SpeakerProfile,
    config: ExtractConfig | None = None,
) -> Waveform:
    """便捷函数：一次性提取目标波形。

    只想拿到波形时用它；需要掩蔽 / 中间谱等细节时用 :class:`Extractor`。
    """
    return Extractor(profile, config).run(mixture).waveform
