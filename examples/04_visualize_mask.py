"""示例 04：可视化提取用的时频掩蔽（无需 matplotlib，用 ASCII 打印）。

把掩蔽按频带 / 时间下采样成一张小图，直观看到"目标在哪些时频点被保留"。

运行：
    python examples/04_visualize_mask.py
"""

from __future__ import annotations

import numpy as np

from voxsieve import Extractor, enroll
from voxsieve.simulation import PRESET_SPEAKERS, mix_at_snr, synth_speaker

SR = 16000
RAMP = " .:-=+*#%@"


def ascii_heatmap(mask: np.ndarray, rows: int = 12, cols: int = 60) -> str:
    """把掩蔽下采样成 rows×cols 的 ASCII 热力图。"""
    f, t = mask.shape
    fr = np.linspace(0, f - 1, rows).astype(int)
    tc = np.linspace(0, t - 1, cols).astype(int)
    small = mask[np.ix_(fr, tc)]
    lines = []
    for r in range(rows - 1, -1, -1):  # 低频在下
        row = "".join(RAMP[min(len(RAMP) - 1, int(v * (len(RAMP) - 1)))] for v in small[r])
        lines.append(row)
    return "\n".join(lines)


def main() -> None:
    target = synth_speaker(PRESET_SPEAKERS["alto"], 2.0, SR)
    interferer = synth_speaker(PRESET_SPEAKERS["bass"], 2.0, SR)
    reference = synth_speaker(PRESET_SPEAKERS["alto"], 1.5, SR)
    mixture = mix_at_snr(target, interferer, snr_db=0.0)

    result = Extractor(enroll(reference)).run(mixture)
    print("目标说话人掩蔽（低频在下，越亮=越保留）：")
    print(ascii_heatmap(result.mask))


if __name__ == "__main__":
    main()
