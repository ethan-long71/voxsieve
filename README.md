# VoxSieve

[![CI](https://github.com/ethan-long71/voxsieve/actions/workflows/ci.yml/badge.svg)](https://github.com/ethan-long71/voxsieve/actions/workflows/ci.yml)
[![CodeQL](https://github.com/ethan-long71/voxsieve/actions/workflows/codeql.yml/badge.svg)](https://github.com/ethan-long71/voxsieve/actions/workflows/codeql.yml)
[![Python](https://img.shields.io/badge/python-3.9%20--%203.13-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

**基于参考音注册的目标说话人提取框架。** 给一段目标说话人的参考音，VoxSieve
就能从含噪、重叠的混合语音里把这个人"筛"出来——纯 Python 实现，离线优先，
只依赖 numpy 与 scipy。

> 设计初衷：目标说话人提取（TSE）的主流做法都离不开预训练的深度 d-vector 与
> GPU。VoxSieve 走另一条路——用**半监督 NMF + 说话人条件化掩蔽**，把"如何
> 把目标身份注入分离过程"这件事做成一套**可复现、可解释、零重型依赖**的参考
> 实现。装完即可离线跑通全部示例，无需任何数据集或显卡，适合教学、快速实验，
> 以及作为深度方法的基线。

## 它是怎么工作的

```
参考音 ──► 注册（学一部固定的目标谱字典 + 说话人嵌入）
                                │
混合音 ──► STFT ──► 半监督 NMF（固定目标字典，另学自由基拟合干扰/噪声）
                                │
                     目标能量 / 残差能量 ──► 维纳掩蔽 × 逐帧说话人门控
                                │
                     借混合相位做 iSTFT ──► 提取出的目标波形
```

四个阶段各自独立、可单测、可对着谱图肉眼验证。详见
[`docs/architecture.md`](docs/architecture.md)。

## 特性

- **参考音注册**：一段参考音 → 固定目标字典 + 说话人嵌入，之后所有提取以此为条件。
- **半监督 NMF**：固定目标字典 `W_t`，现学自由基 `W_f` 吸收干扰与噪声；支持
  KL / 欧氏 / IS 三种 β 散度。
- **说话人条件化掩蔽**：维纳式软掩蔽 + 基于嵌入相似度的逐帧门控，抑制"偶然相似"的干扰帧。
- **对噪声与重叠鲁棒**：0 dB 重叠 + 附加噪声下仍有稳定的 SI-SDR 提升（见下）。
- **完美重建 STFT**：满足 COLA 的加权重叠相加，数值意义上无损。
- **离线数据合成**：内置源-滤波器伪说话人与按 SNR 混合，示例 / 测试无需外部数据。
- **纯 Python、零重型依赖**：只要 numpy + scipy，无 PyTorch、无 GPU、无预训练权重。
- **命令行工具**：`voxsieve demo` / `voxsieve extract` / `voxsieve info`。

## 安装

```bash
pip install voxsieve            # 仅核心（numpy + scipy）
pip install "voxsieve[dev]"     # 附带测试 / lint / 类型检查
```

## 快速上手

```python
from voxsieve import enroll, extract, load_wav, save_wav

reference, sr = load_wav("target_reference.wav")   # 目标说话人的参考音
profile = enroll(reference)                        # 注册

mixture, _ = load_wav("mixture.wav")               # 含噪、重叠的混合音
estimate = extract(mixture, profile)               # 提取目标
save_wav("extracted.wav", estimate, sr)
```

命令行一行体验（全离线合成，无需任何文件）：

```bash
voxsieve demo --snr 0 --noise-snr 5
```

## 效果

合成的两说话人重叠（alto 目标 + bass 干扰），在不同条件下的 SI-SDR 提升
（用 `examples/02_noisy_extraction.py` 可复现）：

| 条件 | 混合 SI-SDR | 提取 SI-SDR | 提升 |
|---|---|---|---|
| 0 dB 重叠 | −0.01 dB | 8.34 dB | **+8.35 dB** |
| 0 dB 重叠 + 10 dB 噪声 | −0.75 dB | 10.53 dB | **+11.28 dB** |
| 0 dB 重叠 + 5 dB 噪声 | −2.07 dB | 8.85 dB | **+10.92 dB** |

> 说明：这些数字基于**合成伪说话人**，只反映方法的相对行为，不等同于真人语音
> 上的绝对性能。VoxSieve 的定位是参考实现与基线，而非 SOTA 系统。

## 文档

- [架构](docs/architecture.md) — 流水线与模块职责
- [使用指南](docs/usage.md) — 安装、API、调参
- [设计笔记](docs/design-notes.md) — 关键取舍与经验值
- [API 参考](docs/api-reference.md) — 公共接口清单

## 路线图

- [ ] 复数比值掩蔽（cIRM），同时修复相位
- [ ] 多参考音注册（对同一说话人的多段参考做字典融合）
- [ ] 可选的 Griffin-Lim 相位重建
- [ ] 在公开数据集（如 WSJ0-2mix）上的评估脚本

## 许可证

[MIT](LICENSE) © Xu Beihan
