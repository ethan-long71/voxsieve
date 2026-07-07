"""STFT / iSTFT，满足 COLA 的加权重叠相加。

只依赖 numpy 与 scipy.signal.get_window。实现刻意保持直白：分析端做加窗 +
rfft，合成端做 irfft + 加窗叠加，再除以窗平方的重叠相加（COLA）归一化因子，
从而在数值意义上做到完美重建。
"""

from __future__ import annotations

import numpy as np
from scipy.signal import get_window

from .config import STFTConfig
from .exceptions import AudioShapeError
from .typing import ComplexSpectrogram, RealSpectrogram, Waveform


class STFT:
    """短时傅里叶变换器。

    一个实例封装一组固定的 STFT 参数，可反复用于正变换 / 逆变换，保证
    分析与合成用的是同一套窗和帧移。
    """

    def __init__(self, config: STFTConfig | None = None) -> None:
        self.config = config or STFTConfig()
        self._window = get_window(self.config.window, self.config.n_fft, fftbins=True).astype(
            np.float64
        )

    @property
    def window(self) -> np.ndarray:
        """分析窗（只读副本）。"""
        return self._window.copy()

    def forward(self, wav: Waveform) -> ComplexSpectrogram:
        """波形 → 复数谱，形状 (n_freq, n_frames)。"""
        wav = np.asarray(wav, dtype=np.float64)
        if wav.ndim != 1:
            raise AudioShapeError(f"forward 只接受一维波形，收到 {wav.ndim} 维")

        cfg = self.config
        if cfg.center:
            pad = cfg.n_fft // 2
            wav = np.pad(wav, pad, mode="reflect")

        frames = self._frame(wav, cfg.n_fft, cfg.hop_length)
        windowed = frames * self._window[None, :]
        spec = np.fft.rfft(windowed, n=cfg.n_fft, axis=1)
        return spec.T.astype(np.complex128)

    def inverse(self, spec: ComplexSpectrogram, length: int | None = None) -> Waveform:
        """复数谱 → 波形，配合 :meth:`forward` 做完美重建。"""
        spec = np.asarray(spec, dtype=np.complex128)
        if spec.ndim != 2:
            raise AudioShapeError(f"inverse 只接受二维谱，收到 {spec.ndim} 维")

        cfg = self.config
        frames = np.fft.irfft(spec.T, n=cfg.n_fft, axis=1)
        n_frames = frames.shape[0]
        expected = cfg.n_fft + cfg.hop_length * (n_frames - 1)

        out = np.zeros(expected, dtype=np.float64)
        win_sum = np.zeros(expected, dtype=np.float64)
        win = self._window
        win_sq = win**2
        for i in range(n_frames):
            start = i * cfg.hop_length
            out[start : start + cfg.n_fft] += frames[i] * win
            win_sum[start : start + cfg.n_fft] += win_sq

        # COLA 归一化：除以窗平方的重叠相加，避开除零。
        nonzero = win_sum > 1e-10
        out[nonzero] /= win_sum[nonzero]

        if cfg.center:
            pad = cfg.n_fft // 2
            out = out[pad:-pad] if pad > 0 else out

        if length is not None:
            out = self._fit_length(out, length)
        return out

    def magnitude(self, wav: Waveform) -> RealSpectrogram:
        """便捷方法：直接得到幅度谱。"""
        return np.abs(self.forward(wav))

    @staticmethod
    def _frame(wav: np.ndarray, frame_len: int, hop: int) -> np.ndarray:
        """把一维信号切成 (n_frames, frame_len) 的重叠帧。

        末尾不足一帧的部分会零填充补齐，保证每个样本都被至少一帧覆盖，
        这样逆变换才能完整重建整段信号。
        """
        if len(wav) < frame_len:
            wav = np.pad(wav, (0, frame_len - len(wav)))
        n_frames = 1 + int(np.ceil((len(wav) - frame_len) / hop))
        pad = (n_frames - 1) * hop + frame_len - len(wav)
        if pad > 0:
            wav = np.pad(wav, (0, pad))
        idx = np.arange(frame_len)[None, :] + hop * np.arange(n_frames)[:, None]
        return wav[idx]

    @staticmethod
    def _fit_length(wav: np.ndarray, length: int) -> np.ndarray:
        """把波形裁剪或零填充到目标长度。"""
        if len(wav) >= length:
            return wav[:length]
        return np.pad(wav, (0, length - len(wav)))
