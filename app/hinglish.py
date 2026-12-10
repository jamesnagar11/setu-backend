"""Local Hindi-English recognition with periodic provisional decoding."""

from pathlib import Path

import numpy as np
import sherpa_onnx

SAMPLE_RATE = 16000
BYTES_PER_SECOND = SAMPLE_RATE * 2
PARTIAL_INTERVAL = BYTES_PER_SECOND
WINDOW_BYTES = 18 * BYTES_PER_SECOND


class HinglishModel:
    def __init__(self, directory: str):
        path = Path(directory)
        encoder, decoder, tokens = (
            path / name for name in ("encoder.int8.onnx", "decoder.int8.onnx", "tokens.txt")
        )
        for asset in (encoder, decoder, tokens):
            if not asset.is_file():
                raise FileNotFoundError(f"Missing Hinglish Swift model file: {asset}")
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=str(encoder),
            decoder=str(decoder),
            tokens=str(tokens),
            # The fine-tune uses the English prompt for Romanized Hinglish.
            language="en",
            task="transcribe",
            num_threads=2,
            provider="cpu",
        )

    def decode(self, pcm: bytes | bytearray) -> str:
        if not pcm:
            return ""
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        stream = self.recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, samples)
        self.recognizer.decode_stream(stream)
        return stream.result.text.strip()


class HinglishStream:
    def __init__(self, model: HinglishModel):
        self.model = model
        self.audio = bytearray()
        self.completed = []
        self.partial = ""
        self.last_partial_size = 0

    def feed(self, pcm: bytes) -> None:
        self.audio.extend(pcm)
        if len(self.audio) >= WINDOW_BYTES:
            self.completed.append(self.model.decode(self.audio[:WINDOW_BYTES]))
            del self.audio[:WINDOW_BYTES]
            self.partial = ""
            self.last_partial_size = 0

    def transcript(self, final: bool) -> str:
        delta = len(self.audio) - self.last_partial_size
        # Show the first words early. Space later decodes as the prefix grows.
        interval = PARTIAL_INTERVAL if not self.last_partial_size else min(
            3 * BYTES_PER_SECOND, PARTIAL_INTERVAL + self.last_partial_size // 5
        )
        if delta and (final or delta >= interval):
            self.partial = self.model.decode(self.audio)
            self.last_partial_size = len(self.audio)
        return " ".join(filter(None, [*self.completed, self.partial]))

    def seal_phrase(self):
        # At a natural pause the current suffix has already been decoded.
        if len(self.audio) >= 6 * BYTES_PER_SECOND and self.partial:
            self.completed.append(self.partial)
            self.audio.clear()
            self.partial = ""
            self.last_partial_size = 0


class SpeechGate:
    """Stateful neural speech detection for one microphone capture."""

    def __init__(self, path):
        cfg = sherpa_onnx.VadModelConfig()
        cfg.silero_vad.model = str(path)
        cfg.silero_vad.threshold = 0.65
        cfg.silero_vad.min_speech_duration = 0.16
        cfg.silero_vad.min_silence_duration = 0.12
        self.detector = sherpa_onnx.VoiceActivityDetector(cfg, 90)

    def is_speech(self, pcm, rate):
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        self.detector.accept_waveform(samples)
        while not self.detector.empty():
            self.detector.pop()
        if not self.detector.is_speech_detected():
            return False
        # Reject narrow high-frequency motor whistles that can excite the neural gate.
        power = np.abs(np.fft.rfft(samples * np.hanning(len(samples)))) ** 2
        strongest = int(np.argmax(power))
        motor_tone = strongest * rate / len(samples) > 3200 and power[strongest] > 0.20 * power.sum()
        return not motor_tone

