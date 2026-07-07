"""WAV 读写。

只用标准库 ``wave`` + numpy，避免引入 soundfile / librosa 这类重依赖。支持 16-bit
PCM 单声道读写；多声道读入时取平均降为单声道（本框架处理单通道）。
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from .exceptions import AudioShapeError
from .typing import Waveform

_INT16_MAX = 32767.0


def load_wav(path: str | Path) -> tuple[Waveform, int]:
    """读取 WAV，返回 (波形[float64, -1..1], 采样率)。

    多声道会取通道平均降为单声道。
    """
    path = Path(path)
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(n_frames)

    if sampwidth != 2:
        raise AudioShapeError(f"目前仅支持 16-bit PCM，收到 {sampwidth * 8}-bit")

    data = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / _INT16_MAX
    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)
    return data, sample_rate


def save_wav(path: str | Path, wav: Waveform, sample_rate: int) -> None:
    """把 float 波形写成 16-bit PCM 单声道 WAV。

    超出 [-1, 1] 的样本会被截幅，避免整型溢出产生爆音。
    """
    wav = np.asarray(wav, dtype=np.float64)
    if wav.ndim != 1:
        raise AudioShapeError(f"save_wav 只接受一维波形，收到 {wav.ndim} 维")

    clipped = np.clip(wav, -1.0, 1.0)
    pcm = (clipped * _INT16_MAX).astype(np.int16)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
