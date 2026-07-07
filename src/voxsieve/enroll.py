"""参考音注册（enrollment）。

把一段（或多段）目标说话人的干净参考音，转成一个 :class:`SpeakerProfile`：
包含在参考音上学到的**固定目标字典**与**说话人嵌入**。之后所有提取都以此为条件。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import ExtractConfig
from .embedding import SpeakerEmbedding, embed_spectrogram
from .exceptions import EnrollmentError
from .nmf import learn_dictionary
from .stft import STFT
from .typing import Waveform
from .vad import energy_vad

_EPS = 1e-9


@dataclass(frozen=True)
class SpeakerProfile:
    """目标说话人档案。

    Attributes:
        dictionary: 固定的目标谱字典，形状 (n_freq, n_target_bases)。
        embedding: 说话人嵌入，用于提取时的时序门控。
        sample_rate: 注册所用采样率，提取时须一致。
        n_enroll_frames: 参与注册的有效语音帧数（便于诊断）。
    """

    dictionary: np.ndarray
    embedding: SpeakerEmbedding
    sample_rate: int
    n_enroll_frames: int

    @property
    def n_bases(self) -> int:
        return int(self.dictionary.shape[1])


def enroll(
    reference: Waveform,
    config: ExtractConfig | None = None,
    *,
    apply_vad: bool = True,
) -> SpeakerProfile:
    """从参考音注册一个目标说话人。

    Args:
        reference: 目标说话人的干净参考波形（单声道）。
        config: 提取配置；只用到其中的 STFT 与 NMF 部分。
        apply_vad: 是否用能量 VAD 去掉静音段，让字典更聚焦于有声段。

    Returns:
        可复用的 :class:`SpeakerProfile`。

    Raises:
        EnrollmentError: 有效语音过短，无法稳定地学到字典。
    """
    config = config or ExtractConfig()
    stft = STFT(config.stft)
    ref = np.asarray(reference, dtype=np.float64)

    if apply_vad:
        mask = energy_vad(ref, config.stft.hop_length)
        if mask.any():
            ref = ref[np.repeat(mask, config.stft.hop_length)[: len(ref)]]

    mag = stft.magnitude(ref)
    if mag.shape[1] < 4:
        raise EnrollmentError(
            f"参考音有效帧数过少（{mag.shape[1]} 帧），" "请提供至少数百毫秒的清晰语音"
        )

    dictionary = learn_dictionary(mag, config.nmf.n_target_bases, config.nmf)
    embedding = embed_spectrogram(mag, config.stft.sample_rate)
    return SpeakerProfile(
        dictionary=dictionary,
        embedding=embedding,
        sample_rate=config.stft.sample_rate,
        n_enroll_frames=mag.shape[1],
    )
