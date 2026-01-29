"""示例 02：噪声环境下的鲁棒性——在重叠语音上再叠加粉红噪声。

运行：
    python examples/02_noisy_extraction.py
"""

from __future__ import annotations

from voxsieve import Extractor, enroll, si_sdr
from voxsieve.simulation import PRESET_SPEAKERS, mix_at_snr, pink_noise, synth_speaker

SR = 16000


def main() -> None:
    target = synth_speaker(PRESET_SPEAKERS["tenor"], duration=2.0, sample_rate=SR)
    interferer = synth_speaker(PRESET_SPEAKERS["soprano"], duration=2.0, sample_rate=SR)
    reference = synth_speaker(PRESET_SPEAKERS["tenor"], duration=1.5, sample_rate=SR)

    overlap = mix_at_snr(target, interferer, snr_db=0.0)

    profile = enroll(reference)
    print(f"{'噪声 SNR':>10} | {'混合':>7} | {'提取':>7} | {'提升':>7}")
    print("-" * 42)
    for noise_snr in (15.0, 10.0, 5.0, 0.0):
        noise = pink_noise(len(overlap), seed=11)
        noisy = mix_at_snr(overlap, noise, snr_db=noise_snr)
        est = Extractor(profile).run(noisy).waveform
        before = si_sdr(noisy, target)
        after = si_sdr(est, target)
        print(f"{noise_snr:>8.0f}dB | {before:>6.2f} | {after:>6.2f} | {after - before:>6.2f}")


if __name__ == "__main__":
    main()
