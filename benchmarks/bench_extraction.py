"""基准脚本：扫过一组输入 SNR，统计平均 SI-SDR 提升与运行耗时。

运行：
    python benchmarks/bench_extraction.py --trials 5

结果只用于横向比较不同配置，不代表真人语音上的绝对性能。
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from voxsieve import Extractor, enroll, si_sdr
from voxsieve.config import ExtractConfig, NMFConfig
from voxsieve.simulation import PRESET_SPEAKERS, mix_at_snr, synth_speaker

SR = 16000
SPEAKER_PAIRS = [("alto", "bass"), ("tenor", "soprano"), ("alto", "tenor")]


def run_once(snr_db: float, config: ExtractConfig, seed: int) -> tuple[float, float]:
    tgt_name, itf_name = SPEAKER_PAIRS[seed % len(SPEAKER_PAIRS)]
    target = synth_speaker(PRESET_SPEAKERS[tgt_name], 2.0, SR)
    interferer = synth_speaker(PRESET_SPEAKERS[itf_name], 2.0, SR)
    reference = synth_speaker(PRESET_SPEAKERS[tgt_name], 1.5, SR)
    mixture = mix_at_snr(target, interferer, snr_db=snr_db)

    profile = enroll(reference, config)
    est = Extractor(profile, config).run(mixture).waveform
    return si_sdr(mixture, target), si_sdr(est, target)


def main() -> None:
    parser = argparse.ArgumentParser(description="VoxSieve 提取基准")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--free-bases", type=int, default=16)
    args = parser.parse_args()

    config = ExtractConfig(nmf=NMFConfig(n_free_bases=args.free_bases))
    print(f"{'输入SNR':>8} | {'提升(dB)':>10} | {'耗时(s)':>8}")
    print("-" * 34)
    for snr_db in (-5.0, 0.0, 5.0):
        gains, times = [], []
        for k in range(args.trials):
            t0 = time.perf_counter()
            before, after = run_once(snr_db, config, seed=k)
            times.append(time.perf_counter() - t0)
            gains.append(after - before)
        print(f"{snr_db:>6.0f}dB | {np.mean(gains):>10.2f} | {np.mean(times):>8.3f}")


if __name__ == "__main__":
    main()
