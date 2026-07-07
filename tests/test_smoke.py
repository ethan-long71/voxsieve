"""最初的冒烟测试：包能导入、版本号存在。"""

from __future__ import annotations

import voxsieve


def test_version_present():
    assert isinstance(voxsieve.__version__, str)
    assert voxsieve.__version__.count(".") == 2


def test_stft_magnitude_shape():
    import numpy as np

    from voxsieve import STFT

    mag = STFT().magnitude(np.zeros(4096))
    assert mag.shape[0] == 257
