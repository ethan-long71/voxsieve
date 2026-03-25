# 更新日志

本项目遵循 [语义化版本](https://semver.org/lang/zh-CN/)，格式参考
[Keep a Changelog](https://keepachangelog.com/zh-CN/1.0.0/)。

## [Unreleased]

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

[Unreleased]: https://github.com/ethan-long71/voxsieve/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/ethan-long71/voxsieve/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/ethan-long71/voxsieve/releases/tag/v0.1.0
