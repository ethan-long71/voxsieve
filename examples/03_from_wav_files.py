"""示例 03：从磁盘上的 WAV 文件做提取（参考音 + 混合音 → 目标）。

先合成三段 WAV 落盘，再走"读文件→注册→提取→写文件"的完整链路，等价于
命令行 `voxsieve extract`。

运行：
    python examples/03_from_wav_files.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from voxsieve import Extractor, enroll, load_wav, save_wav, si_sdr_improvement
from voxsieve.simulation import PRESET_SPEAKERS, mix_at_snr, synth_speaker

SR = 16000


def main() -> None:
    workdir = Path(tempfile.mkdtemp(prefix="voxsieve_"))
    target = synth_speaker(PRESET_SPEAKERS["alto"], 2.0, SR)
    interferer = synth_speaker(PRESET_SPEAKERS["bass"], 2.0, SR)
    reference = synth_speaker(PRESET_SPEAKERS["alto"], 1.5, SR)
    mixture = mix_at_snr(target, interferer, snr_db=-3.0)

    save_wav(workdir / "reference.wav", reference, SR)
    save_wav(workdir / "mixture.wav", mixture, SR)
    save_wav(workdir / "target.wav", target, SR)
    print(f"素材已写入 {workdir}")

    ref, _ = load_wav(workdir / "reference.wav")
    mix, _ = load_wav(workdir / "mixture.wav")
    clean, _ = load_wav(workdir / "target.wav")

    profile = enroll(ref)
    est = Extractor(profile).run(mix).waveform
    save_wav(workdir / "extracted.wav", est, SR)

    imp = si_sdr_improvement(est, clean, mix)
    print(f"提取结果已写入 {workdir / 'extracted.wav'}")
    print(f"SI-SDRi: {imp:.2f} dB")


if __name__ == "__main__":
    main()
