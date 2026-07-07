"""示例 01：合成两个说话人重叠，注册后提取目标。

运行：
    python examples/01_synthetic_overlap.py

无需任何外部数据，全部离线合成。
"""

from __future__ import annotations

import numpy as np

from voxsieve import Extractor, enroll, si_sdr
from voxsieve.simulation import PRESET_SPEAKERS, mix_at_snr, synth_speaker

SR = 16000


def main() -> None:
    # 目标（alto）与干扰（bass）各合成 2 秒
    target = synth_speaker(PRESET_SPEAKERS["alto"], duration=2.0, sample_rate=SR)
    interferer = synth_speaker(PRESET_SPEAKERS["bass"], duration=2.0, sample_rate=SR)
    mixture = mix_at_snr(target, interferer, snr_db=0.0)

    # 用另一段 alto 语音做注册（模拟"参考音≠混合中的那一句"）
    reference = synth_speaker(PRESET_SPEAKERS["alto"], duration=1.5, sample_rate=SR)
    profile = enroll(reference)
    print(f"注册完成：字典 {profile.dictionary.shape}，嵌入维度 {profile.embedding.dim}")

    result = Extractor(profile).run(mixture)
    before = si_sdr(mixture, target)
    after = si_sdr(result.waveform, target)
    print(f"混合 SI-SDR : {before:6.2f} dB")
    print(f"提取 SI-SDR : {after:6.2f} dB")
    print(f"提升 SI-SDRi: {after - before:6.2f} dB")

    assert after > before, "提取应当改善 SI-SDR"
    print("✓ 目标说话人提取成功")
    _ = np  # 保留 numpy 供交互式扩展


if __name__ == "__main__":
    main()
