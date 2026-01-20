"""命令行冒烟测试。"""

from __future__ import annotations

from voxsieve.cli import main
from voxsieve.io import save_wav
from voxsieve.simulation import PRESET_SPEAKERS, synth_speaker

SR = 16000


def test_cli_info(capsys):
    rc = main(["info"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "VoxSieve" in out


def test_cli_demo(capsys):
    rc = main(["demo", "--snr", "0"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "SI-SDRi" in out


def test_cli_demo_with_noise(capsys):
    rc = main(["demo", "--snr", "0", "--noise-snr", "5"])
    assert rc == 0
    assert "SI-SDRi" in capsys.readouterr().out


def test_cli_extract_roundtrip(tmp_path):
    ref = synth_speaker(PRESET_SPEAKERS["alto"], 1.0, SR)
    mix = synth_speaker(PRESET_SPEAKERS["alto"], 1.2, SR)
    ref_p, mix_p, out_p = tmp_path / "r.wav", tmp_path / "m.wav", tmp_path / "o.wav"
    save_wav(ref_p, ref, SR)
    save_wav(mix_p, mix, SR)
    rc = main(["extract", "--reference", str(ref_p), "--mixture", str(mix_p), "--out", str(out_p)])
    assert rc == 0
    assert out_p.exists()
