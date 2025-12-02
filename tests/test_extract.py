"""端到端提取测试：提取应比原混合更接近目标。"""

from __future__ import annotations

import numpy as np

from voxsieve.config import ExtractConfig
from voxsieve.enroll import enroll
from voxsieve.extract import Extractor, extract
from voxsieve.metrics import si_sdr
from voxsieve.simulation import PRESET_SPEAKERS, mix_at_snr, pink_noise, synth_speaker

SR = 16000


def test_extract_improves_si_sdr(target_wav, interferer_wav, reference_wav):
    mixture = mix_at_snr(target_wav, interferer_wav, snr_db=0.0)
    profile = enroll(reference_wav)
    est = extract(mixture, profile)
    before = si_sdr(mixture, target_wav)
    after = si_sdr(est, target_wav)
    assert after > before


def test_extractor_result_fields(target_wav, interferer_wav, reference_wav):
    mixture = mix_at_snr(target_wav, interferer_wav, snr_db=0.0)
    profile = enroll(reference_wav)
    result = Extractor(profile).run(mixture)
    assert result.waveform.shape == mixture.shape
    assert result.mask.min() >= 0.0
    assert result.mask.max() <= 1.0
