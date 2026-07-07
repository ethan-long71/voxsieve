"""说话人嵌入测试。"""

from __future__ import annotations

import numpy as np

from voxsieve.embedding import cosine_similarity, embed_spectrogram, frame_embeddings
from voxsieve.simulation import PRESET_SPEAKERS, synth_speaker
from voxsieve.stft import STFT

SR = 16000


def test_embedding_similarity_same_vs_diff():
    stft = STFT()
    a = embed_spectrogram(stft.magnitude(synth_speaker(PRESET_SPEAKERS["alto"], 1.0, SR)), SR)
    a2 = embed_spectrogram(stft.magnitude(synth_speaker(PRESET_SPEAKERS["alto"], 1.2, SR)), SR)
    b = embed_spectrogram(stft.magnitude(synth_speaker(PRESET_SPEAKERS["bass"], 1.0, SR)), SR)
    same = cosine_similarity(a.vector, a2.vector)
    diff = cosine_similarity(a.vector, b.vector)
    assert same > diff


def test_embedding_is_normalized():
    stft = STFT()
    emb = embed_spectrogram(stft.magnitude(synth_speaker(PRESET_SPEAKERS["tenor"], 1.0, SR)), SR)
    assert abs(np.linalg.norm(emb.vector) - 1.0) < 1e-6


def test_frame_embeddings_normalized():
    stft = STFT()
    wav = np.random.default_rng(4).standard_normal(8000)
    fe = frame_embeddings(stft.magnitude(wav), SR, n_mels=16)
    norms = np.linalg.norm(fe, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6)


def test_cosine_similarity_range():
    rng = np.random.default_rng(9)
    a, b = rng.standard_normal(20), rng.standard_normal(20)
    s = cosine_similarity(a, b)
    assert -1.0 <= s <= 1.0
