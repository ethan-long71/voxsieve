# 示例

以下示例全部离线运行，不依赖任何外部数据集或 GPU。先安装本包：

```bash
pip install -e ".[dev]"
```

| 文件 | 说明 |
|---|---|
| `01_synthetic_overlap.py` | 合成两说话人重叠，注册目标后提取，打印 SI-SDR 提升 |
| `02_noisy_extraction.py` | 在重叠语音上叠加不同强度的粉红噪声，观察鲁棒性 |
| `03_wav_pipeline.py` | 完整的"读 WAV → 注册 → 提取 → 写 WAV"文件流程 |
| `04_visualize_mask.py` | 用 ASCII 热力图直观看提取用的时频掩蔽 |

运行任意一个：

```bash
python examples/01_synthetic_overlap.py
```

想直接用命令行，也可以：

```bash
voxsieve demo --snr 0 --noise-snr 5
```
