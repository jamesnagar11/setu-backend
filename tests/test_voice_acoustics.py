"""Local acoustic regression with the installed Swift model and ESC-50 clips."""
from pathlib import Path
import wave

import numpy as np
import pytest

from app import voice

def read_clip(path):
    with wave.open(str(path), "rb") as recording:
        samples = np.frombuffer(recording.readframes(recording.getnframes()), "<i2").astype(float)
        positions = np.arange(0, len(samples), recording.getframerate() / 16000)
        return np.interp(positions, np.arange(len(samples)), samples)

def test_noise_and_pauses(monkeypatch):
    directory = Path("models")
    paths = [directory / f"test-{name}.wav" for name in ("keyboard_typing", "rain", "vacuum_cleaner")]
    speech_path = directory / "hinglish-verification.wav"
    if not all(p.is_file() for p in [*paths, speech_path, directory / "silero_vad.onnx", directory / "hi-hinglish-swift/decoder.int8.onnx"]):
        pytest.skip("Local speech model and acoustic fixtures required")
    monkeypatch.setattr(voice, "model", voice.HinglishModel(str(directory / "hi-hinglish-swift")))

    def replay(samples):
        capture = voice.Capture("test", "hands-free")
        data = np.r_[samples, np.zeros(64000)].clip(-32768, 32767).astype("<i2").tobytes()
        data += bytes(-len(data) % 640)
        events = [event for i in range(0, len(data), 3200) for event in capture.feed(data[i:i+3200])]
        finals = [event["text"] for event in events if event.get("final")]
        print(finals)
        return finals

    keyboard, rain, vacuum = map(read_clip, paths)
    for noise in (np.zeros(80000), keyboard, rain, vacuum):
        assert replay(noise) == []
    speech = read_clip(speech_path)
    rain = np.resize(rain, len(speech))
    mixed = speech + rain * np.std(speech) / np.std(rain) / 3.16
    words = replay(mixed)
    assert len(words) == 1 and "scholarship" in words[0].lower()
    split = min(range(int(len(speech)*.4), int(len(speech)*.6), 160), key=lambda i: np.mean(speech[i:i+160]**2))
    assert len(replay(np.r_[speech[:split], np.zeros(32000), speech[split:]])) == 1
    assert len(replay(np.r_[speech, np.zeros(32000), speech])) == 2
