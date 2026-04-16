# 使用指南

## 安装

```bash
pip install voxsieve            # 仅核心（numpy + scipy）
pip install "voxsieve[dev]"     # 附带测试 / lint / 类型检查工具
```

或从源码安装：

```bash
git clone https://github.com/ethan-long71/voxsieve.git
cd voxsieve
pip install -e ".[dev]"
```

## 三步上手

```python
from voxsieve import enroll, extract, load_wav, save_wav

# 1) 用参考音注册目标说话人
reference, sr = load_wav("target_reference.wav")
profile = enroll(reference)

# 2) 从混合音中提取目标
mixture, _ = load_wav("mixture.wav")
estimate = extract(mixture, profile)

# 3) 写出结果
save_wav("extracted.wav", estimate, sr)
```

## 需要中间结果时用 `Extractor`

`extract` 只返回波形；若想拿到掩蔽、目标 / 残差谱等中间量（做可视化或诊断），
用 `Extractor`：

```python
from voxsieve import Extractor, enroll

profile = enroll(reference)
result = Extractor(profile).run(mixture)

result.waveform         # 提取波形
result.mask             # 时频掩蔽 (n_freq, n_frames)
result.target_energy    # NMF 复原的目标幅度谱
result.residual_energy  # 残差（干扰 + 噪声）幅度谱
```

## 调参

所有旋钮都在 `ExtractConfig` 里：

```python
from voxsieve import ExtractConfig, NMFConfig, STFTConfig, Extractor, enroll

config = ExtractConfig(
    stft=STFTConfig(n_fft=1024, hop_length=256),
    nmf=NMFConfig(n_target_bases=48, n_free_bases=24, beta=1.0),
    mask_exponent=1.5,        # >1 更激进地抑制干扰
    use_embedding_gate=True,  # 打开逐帧说话人门控
    gate_temperature=0.1,
)
profile = enroll(reference, config)
estimate = Extractor(profile, config).run(mixture).waveform
```

常见取舍：

- **`n_target_bases`**：越大字典越有表现力，但过大会开始拟合干扰。32–64 通常够用。
- **`n_free_bases`**：越大越能吸收复杂噪声，但太大会"抢走"目标能量。约取目标基的一半。
- **`mask_exponent`**：>1 让掩蔽更硬、干扰更干净，代价是目标可能出现空洞。
- **`beta`**：`1.0`（KL）对语音谱通常最稳；`2.0`（欧氏）更快但对能量差异更敏感。

## 命令行

```bash
voxsieve info                       # 版本与默认配置
voxsieve demo --snr 0 --noise-snr 5 # 合成演示，打印 SI-SDRi
voxsieve extract \
    --reference ref.wav \
    --mixture mix.wav \
    --out out.wav \
    --target clean.wav              # 传了 --target 会额外打印 SI-SDRi
```

## 评估

```python
from voxsieve import si_sdr, si_sdr_improvement

si_sdr(estimate, clean_target)                  # 尺度不变 SDR
si_sdr_improvement(estimate, clean_target, mix) # 相对混合的提升量
```
