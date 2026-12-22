"""Lightweight unit tests for DrowsinessNet architecture and inference helpers."""
import wave
from pathlib import Path

import pytest


def test_drowsiness_net_output_shape():
    torch = pytest.importorskip("torch")
    from pyt2 import DrowsinessNet

    model = DrowsinessNet(input_channels=1, num_classes=2, img_size=80)
    x = torch.randn(4, 1, 80, 80)
    out = model(x)
    assert out.shape == (4, 2)
    assert torch.isfinite(out).all()


def test_drowsiness_net_custom_img_size():
    torch = pytest.importorskip("torch")
    from pyt2 import DrowsinessNet

    model = DrowsinessNet(input_channels=1, num_classes=2, img_size=64)
    out = model(torch.randn(2, 1, 64, 64))
    assert out.shape == (2, 2)


def test_generate_beep_wav_and_fps_tracker(tmp_path):
    pytest.importorskip("cv2")
    from ocv import FPSTracker, _generate_beep_wav

    wav_path = tmp_path / "beep.wav"
    _generate_beep_wav(str(wav_path), frequency=1500, duration_s=0.1, sample_rate=16000)
    assert wav_path.exists()
    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 16000
        assert wf.getnframes() == 1600

    tracker = FPSTracker(window_size=5)
    assert tracker.fps == 0.0
    tracker.tick()
    tracker.tick()
    assert tracker.fps >= 0.0
