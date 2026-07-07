#!/usr/bin/env bash
# 快速演示：合成一段重叠语音，跑一遍提取，并把结果写到 out.wav。
set -euo pipefail
voxsieve demo --snr "${1:-0}" --noise-snr "${2:-5}" --out out.wav
echo "结果已写到 out.wav"
