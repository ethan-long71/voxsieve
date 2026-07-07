"""掩蔽构造测试。"""

from __future__ import annotations

import numpy as np

from voxsieve.config import ExtractConfig
from voxsieve.masking import apply_gate, build_mask, embedding_gate, wiener_mask


def test_wiener_mask_range():
    t = np.abs(np.random.default_rng(0).standard_normal((20, 30)))
    r = np.abs(np.random.default_rng(1).standard_normal((20, 30)))
    m = wiener_mask(t, r)
    assert m.min() >= 0.0 and m.max() <= 1.0


def test_wiener_mask_target_dominates():
    t = np.ones((4, 4)) * 10.0
    r = np.ones((4, 4)) * 0.1
    m = wiener_mask(t, r)
    assert np.all(m > 0.9)  # 目标远强于残差时掩蔽接近 1


def test_mask_floor_applied():
    t = np.zeros((3, 3))
    r = np.ones((3, 3))
    m = wiener_mask(t, r, floor=0.2)
    assert np.all(m >= 0.2 - 1e-9)


def test_embedding_gate_monotonic():
    sim = np.array([-0.5, 0.0, 0.5, 1.0])
    gate = embedding_gate(sim, temperature=0.1)
    assert np.all(np.diff(gate) >= 0)


def test_apply_gate_broadcast():
    mask = np.ones((5, 4))
    gate = np.array([0.0, 0.5, 1.0, 0.25])
    out = apply_gate(mask, gate)
    assert np.allclose(out[0], gate)


def test_build_mask_with_and_without_gate():
    t = np.abs(np.random.default_rng(2).standard_normal((10, 8)))
    r = np.abs(np.random.default_rng(3).standard_normal((10, 8)))
    sim = np.random.default_rng(4).standard_normal(8)
    gated = build_mask(t, r, sim, ExtractConfig(use_embedding_gate=True))
    plain = build_mask(t, r, sim, ExtractConfig(use_embedding_gate=False))
    assert gated.shape == plain.shape == (10, 8)
