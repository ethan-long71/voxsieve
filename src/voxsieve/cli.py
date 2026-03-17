"""命令行入口 —— ``voxsieve`` 命令。

提供三个子命令：
- ``demo``   合成一段重叠语音并跑通提取，打印 SI-SDR 提升；
- ``extract``从参考音 + 混合音提取目标，写出 WAV；
- ``info``   打印版本与默认配置。

只用标准库 argparse，保持零额外依赖。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from . import __version__
from .config import ExtractConfig
from .enroll import enroll
from .extract import Extractor
from .io import load_wav, save_wav
from .metrics import si_sdr, si_sdr_improvement
from .simulation import PRESET_SPEAKERS, mix_at_snr, pink_noise, synth_speaker


def _cmd_demo(args: argparse.Namespace) -> int:
    sr = 16000
    target = synth_speaker(PRESET_SPEAKERS["alto"], duration=2.0, sample_rate=sr)
    interferer = synth_speaker(PRESET_SPEAKERS["bass"], duration=2.0, sample_rate=sr)
    ref = synth_speaker(PRESET_SPEAKERS["alto"], duration=1.5, sample_rate=sr)

    mixture = mix_at_snr(target, interferer, snr_db=args.snr)
    if args.noise_snr is not None:
        noise = pink_noise(len(mixture), seed=7)
        mixture = mix_at_snr(mixture, noise, snr_db=args.noise_snr)

    profile = enroll(ref)
    result = Extractor(profile).run(mixture)

    before = si_sdr(mixture, target)
    after = si_sdr(result.waveform, target)
    print(f"混合 SI-SDR : {before:6.2f} dB")
    print(f"提取 SI-SDR : {after:6.2f} dB")
    print(f"提升 SI-SDRi: {after - before:6.2f} dB")
    if args.out:
        save_wav(args.out, result.waveform, sr)
        print(f"已写出: {args.out}")
    return 0


def _cmd_extract(args: argparse.Namespace) -> int:
    ref, sr_ref = load_wav(args.reference)
    mix, sr_mix = load_wav(args.mixture)
    if sr_ref != sr_mix:
        print(f"错误：参考音 {sr_ref}Hz 与混合音 {sr_mix}Hz 采样率不一致", file=sys.stderr)
        return 2

    config = ExtractConfig()
    profile = enroll(ref, config)
    result = Extractor(profile, config).run(mix)
    save_wav(args.out, result.waveform, sr_mix)
    print(f"已写出提取结果: {args.out}")
    if args.target:
        clean, _ = load_wav(args.target)
        imp = si_sdr_improvement(result.waveform, clean, mix)
        print(f"SI-SDRi: {imp:.2f} dB")
    return 0


def _cmd_info(_: argparse.Namespace) -> int:
    cfg = ExtractConfig()
    print(f"VoxSieve v{__version__}")
    print(f"  n_fft={cfg.stft.n_fft} hop={cfg.stft.hop_length} sr={cfg.stft.sample_rate}")
    print(f"  target_bases={cfg.nmf.n_target_bases} free_bases={cfg.nmf.n_free_bases}")
    print(f"  beta={cfg.nmf.beta} max_iter={cfg.nmf.max_iter}")
    print(f"  预设伪说话人: {', '.join(PRESET_SPEAKERS)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voxsieve",
        description="基于参考音注册的目标说话人提取（纯 Python 参考实现）",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="合成重叠语音并演示提取")
    p_demo.add_argument("--snr", type=float, default=0.0, help="目标/干扰 SNR (dB)")
    p_demo.add_argument("--noise-snr", type=float, default=None, help="附加背景噪声 SNR (dB)")
    p_demo.add_argument("--out", type=Path, default=None, help="可选：写出提取的 WAV")
    p_demo.set_defaults(func=_cmd_demo)

    p_ext = sub.add_parser("extract", help="从参考音 + 混合音提取目标")
    p_ext.add_argument("--reference", type=Path, required=True, help="目标说话人参考音 WAV")
    p_ext.add_argument("--mixture", type=Path, required=True, help="待分离的混合音 WAV")
    p_ext.add_argument("--out", type=Path, required=True, help="输出 WAV 路径")
    p_ext.add_argument("--target", type=Path, default=None, help="可选：干净目标，用于算 SI-SDRi")
    p_ext.set_defaults(func=_cmd_extract)

    p_info = sub.add_parser("info", help="打印版本与默认配置")
    p_info.set_defaults(func=_cmd_info)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    np.seterr(all="ignore")  # NMF 中的 0^neg 等由 _EPS 兜底，静默过程性告警
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
