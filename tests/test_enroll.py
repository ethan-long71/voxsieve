"""注册（enrollment）测试。"""

from __future__ import annotations

import numpy as np
import pytest

from voxsieve.enroll import SpeakerProfile, enroll
from voxsieve.exceptions import EnrollmentError
from voxsieve.simulation import PRESET_SPEAKERS, synth_speaker

SR = 16000


def test_enroll_returns_profile():
    ref = synth_speaker(PRESET_SPEAKERS["alto"], 1.0, SR)
    profile = enroll(ref)
    assert isinstance(profile, SpeakerProfile)
    assert profile.dictionary.shape[0] == 257
    assert profile.n_bases == 32


def test_enroll_dictionary_nonnegative():
    ref = synth_speaker(PRESET_SPEAKERS["tenor"], 1.0, SR)
    profile = enroll(ref)
    assert np.all(profile.dictionary >= 0.0)


def test_enroll_too_short_raises():
    with pytest.raises(EnrollmentError):
        enroll(np.zeros(64))


def test_enroll_without_vad():
    ref = synth_speaker(PRESET_SPEAKERS["soprano"], 1.0, SR)
    profile = enroll(ref, apply_vad=False)
    assert profile.n_enroll_frames > 0
