"""NMF 分解的基本性质测试。"""

from __future__ import annotations

import numpy as np

from voxsieve.config import NMFConfig
from voxsieve.nmf import decompose, learn_dictionary


def _rank_r_spectrogram(n_freq=40, n_frames=60, rank=4, seed=0):
    rng = np.random.default_rng(seed)
    w = np.abs(rng.standard_normal((n_freq, rank)))
    h = np.abs(rng.standard_normal((rank, n_frames)))
    return w @ h, w, h


def test_learn_dictionary_shape():
    v, _, _ = _rank_r_spectrogram()
    cfg = NMFConfig(n_target_bases=8, max_iter=50)
    w = learn_dictionary(v, cfg.n_target_bases, cfg)
    assert w.shape == (40, 8)
    assert np.all(w >= 0.0)


def test_dictionary_columns_normalized():
    v, _, _ = _rank_r_spectrogram()
    cfg = NMFConfig(n_target_bases=6, max_iter=40)
    w = learn_dictionary(v, cfg.n_target_bases, cfg)
    col_sums = np.linalg.norm(w, ord=1, axis=0)
    assert np.allclose(col_sums, 1.0, atol=1e-6)


def test_decompose_reduces_error():
    v, _w_true, _ = _rank_r_spectrogram(rank=4)
    cfg = NMFConfig(n_target_bases=4, n_free_bases=4, max_iter=100)
    w_t = learn_dictionary(v, cfg.n_target_bases, cfg)
    h_t, w_f, h_f = decompose(v, w_t, cfg)
    recon = w_t @ h_t + (w_f @ h_f if w_f.shape[1] else 0.0)
    rel_err = np.linalg.norm(v - recon) / np.linalg.norm(v)
    assert rel_err < 0.25


def test_decompose_no_free_bases():
    v, _, _ = _rank_r_spectrogram()
    cfg = NMFConfig(n_target_bases=6, n_free_bases=0, max_iter=30)
    w_t = learn_dictionary(v, cfg.n_target_bases, cfg)
    h_t, w_f, h_f = decompose(v, w_t, cfg)
    assert w_f.shape[1] == 0
    assert h_f.shape[0] == 0
    assert h_t.shape == (6, v.shape[1])


def test_beta_euclidean_runs():
    v, _, _ = _rank_r_spectrogram()
    cfg = NMFConfig(n_target_bases=5, beta=2.0, max_iter=30)
    w = learn_dictionary(v, cfg.n_target_bases, cfg)
    assert np.all(np.isfinite(w))
