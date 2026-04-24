# API 参考

本页覆盖 `voxsieve` 顶层导出的公共接口。完整签名以源码 docstring 为准。

## 注册

### `enroll(reference, config=None, *, apply_vad=True) -> SpeakerProfile`

从参考波形注册目标说话人。`reference` 为一维 `float64` 数组（`-1..1`）。
`apply_vad=True` 会先用能量 VAD 去掉静音段。有效语音过短会抛 `EnrollmentError`。

### `SpeakerProfile`

冻结 dataclass。字段：

- `dictionary: np.ndarray` — 固定目标字典，`(n_freq, n_target_bases)`
- `embedding: SpeakerEmbedding` — 说话人嵌入
- `sample_rate: int` — 注册采样率
- `n_enroll_frames: int` — 参与注册的有效帧数
- `n_bases: int`（属性）— 字典基数量

## 提取

### `extract(mixture, profile, config=None) -> np.ndarray`

便捷函数，返回提取到的目标波形（与 `mixture` 等长）。

### `Extractor(profile, config=None)`

可复用的提取器。`run(mixture)` / `__call__(mixture)` 返回 `ExtractionResult`：

- `waveform` — 提取波形
- `mask` — 时频掩蔽 `(n_freq, n_frames)`，取值 `[0,1]`
- `target_energy` / `residual_energy` — NMF 复原的目标 / 残差幅度谱

## 配置

### `STFTConfig(n_fft=512, hop_length=128, window="hann", center=True, sample_rate=16000)`

`n_freq`（属性）返回单边谱频点数 `n_fft // 2 + 1`。

### `NMFConfig(n_target_bases=32, n_free_bases=16, max_iter=200, tol=1e-4, beta=1.0, l1_activation=0.0, seed=0)`

`beta` 仅支持 `0.0`（IS）/ `1.0`（KL）/ `2.0`（欧氏）。

### `ExtractConfig(stft=..., nmf=..., mask_exponent=1.0, mask_floor=0.0, use_embedding_gate=True, gate_temperature=0.1)`

非法参数在构造时抛 `ConfigError`。

## 嵌入

### `SpeakerEmbedding`

字段 `vector`（已 L2 归一化）、`n_mels`；属性 `dim`。

### `cosine_similarity(a, b) -> float`

两个向量的余弦相似度，范围 `[-1, 1]`。

## 指标

### `si_sdr(estimate, reference) -> float`

尺度不变 SDR（dB）。

### `snr(estimate, reference) -> float`

普通信噪比（dB）。

### `si_sdr_improvement(estimate, reference, mixture) -> float`

提取后相对原混合的 SI-SDR 增益（dB）。

## I/O

### `load_wav(path) -> tuple[np.ndarray, int]`

读取 16-bit PCM WAV，返回 `(波形, 采样率)`；多声道取平均降为单声道。

### `save_wav(path, wav, sample_rate) -> None`

写出 16-bit PCM 单声道 WAV，越界样本自动截幅。

## 异常

`VoxSieveError`（基类）、`ConfigError`、`AudioShapeError`、`EnrollmentError`、
`ConvergenceWarning`。
