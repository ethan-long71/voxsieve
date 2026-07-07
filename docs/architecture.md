# 架构

VoxSieve 把"目标说话人提取"拆成四个可独立测试的阶段，数据在其间以 numpy
数组流动。本文自顶向下描述这条流水线，以及每个模块的职责边界。

```
参考音 ──► [注册 enroll] ──► SpeakerProfile ─┐
                                            │
混合音 ──► [STFT] ──► 幅度谱 ──► [半监督 NMF] ──► 目标/残差能量
                        │                        │
                        │                        ▼
                        │                   [掩蔽 masking]
                        │                        │
                        └─── 相位 ──────────► [iSTFT] ──► 目标波形
```

## 模块职责

| 模块 | 职责 | 关键类型 |
|---|---|---|
| `config` | 超参数与校验（STFT / NMF / 提取） | `ExtractConfig` |
| `stft` | 满足 COLA 的 STFT / iSTFT | `STFT` |
| `vad` | 注册前的能量语音活动检测 | `energy_vad` |
| `nmf` | 字典学习与半监督分解 | `learn_dictionary` / `decompose` |
| `embedding` | 梅尔谱包络说话人嵌入 | `SpeakerEmbedding` |
| `enroll` | 参考音 → 目标字典 + 嵌入 | `SpeakerProfile` |
| `masking` | 维纳掩蔽 + 嵌入门控 | `build_mask` |
| `extract` | 串起整条流水线 | `Extractor` |
| `metrics` | SI-SDR / SNR / SI-SDRi | `si_sdr` |
| `simulation` | 离线合成伪说话人与混合 | `synth_speaker` |
| `io` | 16-bit PCM WAV 读写 | `load_wav` / `save_wav` |

## 为什么是半监督 NMF

目标说话人提取的核心难点是"如何把先验的目标身份注入到分离过程"。深度方法用
d-vector 条件化网络；VoxSieve 走一条经典、可解释的路：

- **注册阶段**在参考音上学一部**固定的目标谱字典** `W_t`，它刻画了目标说话人
  反复出现的谱形（共振峰结构、谐波包络）；
- **提取阶段**固定 `W_t`，只额外学一小组**自由基** `W_f` 去拟合混合里"不像
  目标"的部分（干扰说话人 + 噪声）；
- 分解后，`W_t H_t` 就是重建出来的目标能量，`W_f H_f` 是残差能量，两者的比值
  天然构成一个维纳式软掩蔽。

这套设计的好处是：**没有训练、没有数据集依赖、完全确定**，每一步都能对着谱图
肉眼验证，非常适合教学与作为深度方法的基线。

## 嵌入门控

仅靠字典有时会把干扰里偶然相似的帧也吸进目标。为此我们再算一个逐帧的说话人
相似度：把每一帧的梅尔对数包络与目标嵌入做余弦相似度，经 logistic 映射成 [0,1]
的增益，逐帧缩放掩蔽。当整帧都不像目标时，即使字典有响应也会被压低。详见
`docs/design-notes.md`。
