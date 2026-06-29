# 更新日志

本项目遵循 [语义化版本](https://semver.org/lang/zh-CN/)，格式参考
[Keep a Changelog](https://keepachangelog.com/zh-CN/1.0.0/)。

## [Unreleased]

## [0.3.0] - 2026-07-07

### Added
- 逐帧说话人嵌入门控（`use_embedding_gate`），抑制偶然相似的干扰帧。
- 能量 VAD，注册前自动裁掉静音段，让目标字典更聚焦。
- `benchmarks/bench_extraction.py`：扫 SNR 的提升 / 耗时基准。
- `docs/api-reference.md` 与 `docs/design-notes.md`。

### Changed
- `Extractor.run` 现在返回 `ExtractionResult`，携带掩蔽与中间谱，便于诊断。
- 掩蔽默认改为维纳式比值，`mask_exponent` 可调锐化程度。

## [0.2.0] - 2026-07-07

### Added
- 半监督 NMF 分解（固定目标字典 + 自由基），支持 KL / 欧氏 / IS 三种 β 散度。
- 说话人嵌入（梅尔谱包络）与余弦相似度。
- 命令行 `voxsieve`（`demo` / `extract` / `info`）。
- 三个离线示例与示例 README。

### Changed
- STFT 帧切分改为覆盖末尾不足一帧的部分，保证完美重建。

## [0.1.0] - 2026-07-07

### Added
- 满足 COLA 的 STFT / iSTFT。
- SI-SDR / SNR / SI-SDRi 指标。
- 16-bit PCM WAV 读写。
- 离线合成伪说话人与按 SNR 混合。
- 初始的项目脚手架与 CI。

[Unreleased]: https://github.com/ethan-long71/voxsieve/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/ethan-long71/voxsieve/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/ethan-long71/voxsieve/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/ethan-long71/voxsieve/releases/tag/v0.1.0
