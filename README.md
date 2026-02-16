# VoxSieve

[![Python](https://img.shields.io/badge/python-3.9%20--%203.13-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**基于参考音注册的目标说话人提取框架。** 给一段目标说话人的参考音，VoxSieve
就能从含噪、重叠的混合语音里把这个人"筛"出来——纯 Python 实现，离线优先，
只依赖 numpy 与 scipy。

## 它是怎么工作的

```
参考音 ──► 注册（学一部固定的目标谱字典 + 说话人嵌入）
混合音 ──► STFT ──► 半监督 NMF ──► 掩蔽 ──► iSTFT ──► 目标波形
```

## 安装

```bash
pip install -e ".[dev]"
```

## 快速上手

```python
from voxsieve import enroll, extract, load_wav, save_wav

reference, sr = load_wav("target_reference.wav")
profile = enroll(reference)

mixture, _ = load_wav("mixture.wav")
estimate = extract(mixture, profile)
save_wav("extracted.wav", estimate, sr)
```

## 许可证

[MIT](LICENSE) © Xu Beihan
