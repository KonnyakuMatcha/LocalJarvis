"""Local CPU audio security gate: Silero VAD (barge-in + segmentation) & CAMPPlus voiceprint."""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hub.config import AudioGateConfig, resolve_path

logger = logging.getLogger("localjarvis.audio_gate")

try:
    import sherpa_onnx
except ImportError:
    sherpa_onnx = None  # type: ignore[assignment]


def pcm16_bytes_to_float32(pcm: bytes) -> np.ndarray:
    if not pcm:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def float32_to_pcm16_bytes(samples: np.ndarray) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16).tobytes()


@dataclass
class VADEvent:
    barge_in: bool = False
    utterance_pcm: bytes | None = None
    speech_active: bool = False


class StreamingVAD:
    """Backend centralized VAD supporting both Silero ONNX (via sherpa-onnx) and energy fallback.

    Maintains a pre-roll ring buffer so the first syllable is never clipped,
    detects sustained speech for barge-in (>= barge_in_ms), and segments complete utterances.
    """

    def __init__(self, cfg: AudioGateConfig) -> None:
        self.cfg = cfg
        self.sample_rate = cfg.sample_rate
        self._vad = None
        self._use_silero = False

        model_path = resolve_path(cfg.vad_model_path)
        if sherpa_onnx is not None and model_path.exists():
            try:
                silero_cfg = sherpa_onnx.SileroVadModelConfig(
                    model=str(model_path),
                    threshold=cfg.vad_threshold,
                    min_silence_duration=cfg.min_silence_sec,
                    min_speech_duration=cfg.min_speech_sec,
                    window_size=512,
                )
                vad_cfg = sherpa_onnx.VadModelConfig(
                    silero_vad=silero_cfg,
                    sample_rate=self.sample_rate,
                    num_threads=1,
                    provider="cpu",
                )
                self._vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=60)
                self._use_silero = True
                logger.info("Loaded Silero VAD ONNX from %s", model_path)
            except Exception as exc:
                logger.warning("Failed to init Silero VAD (%s); using RMS energy fallback", exc)
        else:
            logger.info("Silero VAD model not found at %s; using adaptive RMS energy VAD fallback", model_path)

        # State tracking for barge-in and fallback segmentation
        self._in_speech = False
        self._speech_samples = 0
        self._silence_samples = 0
        self._barge_in_fired = False
        self._barge_in_samples = int(self.sample_rate * cfg.barge_in_ms / 1000.0)
        self._pre_roll_max_samples = int(self.sample_rate * cfg.pre_roll_ms / 1000.0)
        self._pre_roll: deque[np.ndarray] = deque()
        self._pre_roll_len = 0
        self._fallback_buf: list[np.ndarray] = []
        self._silero_window_buf = np.zeros(0, dtype=np.float32)

    @property
    def backend_name(self) -> str:
        return "silero_onnx" if self._use_silero else "rms_fallback"

    def reset(self) -> None:
        if self._vad is not None:
            self._vad.reset()
        self._in_speech = False
        self._speech_samples = 0
        self._silence_samples = 0
        self._barge_in_fired = False
        self._pre_roll.clear()
        self._pre_roll_len = 0
        self._fallback_buf.clear()
        self._silero_window_buf = np.zeros(0, dtype=np.float32)

    def _push_preroll(self, samples: np.ndarray) -> None:
        self._pre_roll.append(samples)
        self._pre_roll_len += len(samples)
        while self._pre_roll_len > self._pre_roll_max_samples and self._pre_roll:
            old = self._pre_roll.popleft()
            self._pre_roll_len -= len(old)

    def feed(self, pcm16: bytes, ai_is_speaking: bool = False) -> VADEvent:
        samples = pcm16_bytes_to_float32(pcm16)
        if len(samples) == 0:
            return VADEvent()
        if self._use_silero and self._vad is not None:
            return self._feed_silero(samples, ai_is_speaking)
        return self._feed_rms(samples, ai_is_speaking)

    def _feed_silero(self, samples: np.ndarray, ai_is_speaking: bool) -> VADEvent:
        assert self._vad is not None
        self._silero_window_buf = np.concatenate([self._silero_window_buf, samples])
        event = VADEvent()

        while len(self._silero_window_buf) >= 512:
            chunk = self._silero_window_buf[:512]
            self._silero_window_buf = self._silero_window_buf[512:]
            self._vad.accept_waveform(chunk.tolist())

            detected = self._vad.is_speech_detected()
            if detected:
                self._speech_samples += 512
                self._in_speech = True
                if ai_is_speaking and not self._barge_in_fired and self._speech_samples >= self._barge_in_samples:
                    self._barge_in_fired = True
                    event.barge_in = True
            else:
                if not self._in_speech:
                    self._speech_samples = 0

            if not self._vad.empty():
                seg = self._vad.front()
                seg_samples = np.asarray(seg.samples, dtype=np.float32)
                self._vad.pop()
                self._in_speech = False
                self._speech_samples = 0
                self._barge_in_fired = False
                if len(seg_samples) >= int(self.sample_rate * self.cfg.min_speech_sec):
                    event.utterance_pcm = float32_to_pcm16_bytes(seg_samples)

        event.speech_active = self._in_speech
        return event

    def _feed_rms(self, samples: np.ndarray, ai_is_speaking: bool) -> VADEvent:
        rms = float(np.sqrt(np.mean(samples * samples) + 1e-12))
        # Slightly higher threshold when AI is speaking to resist residual room noise
        threshold = 0.025 if ai_is_speaking else 0.015
        is_voice = rms >= threshold
        event = VADEvent()

        if is_voice:
            if not self._in_speech:
                self._in_speech = True
                self._fallback_buf = list(self._pre_roll)
                self._pre_roll.clear()
                self._pre_roll_len = 0
                self._speech_samples = 0
                self._silence_samples = 0
                self._barge_in_fired = False
            self._fallback_buf.append(samples)
            self._speech_samples += len(samples)
            self._silence_samples = 0

            if ai_is_speaking and not self._barge_in_fired and self._speech_samples >= self._barge_in_samples:
                self._barge_in_fired = True
                event.barge_in = True
        else:
            if self._in_speech:
                self._fallback_buf.append(samples)
                self._silence_samples += len(samples)
                # Adaptive pause: slightly more patient for very short phrases ("呃...")
                speech_sec = self._speech_samples / self.sample_rate
                silence_limit = (
                    self.cfg.short_utterance_silence_sec
                    if speech_sec < 1.3
                    else self.cfg.min_silence_sec
                )
                if self._silence_samples >= int(self.sample_rate * silence_limit):
                    full = np.concatenate(self._fallback_buf)
                    self._fallback_buf.clear()
                    self._in_speech = False
                    self._barge_in_fired = False
                    min_samples = int(self.sample_rate * self.cfg.min_speech_sec)
                    if self._speech_samples >= min_samples:
                        event.utterance_pcm = float32_to_pcm16_bytes(full)
                    self._speech_samples = 0
                    self._silence_samples = 0
            else:
                self._push_preroll(samples)

        event.speech_active = self._in_speech
        return event

    def flush(self) -> bytes | None:
        if self._use_silero and self._vad is not None:
            self._vad.flush()
            chunks = []
            while not self._vad.empty():
                seg = self._vad.front()
                chunks.append(np.asarray(seg.samples, dtype=np.float32))
                self._vad.pop()
            self.reset()
            if chunks:
                return float32_to_pcm16_bytes(np.concatenate(chunks))
            return None
        if self._fallback_buf:
            full = np.concatenate(self._fallback_buf)
            self.reset()
            return float32_to_pcm16_bytes(full)
        return None


class VoiceprintGate:
    """Owner speaker verification using sherpa-onnx 3D-Speaker CAMPPlus ONNX.

    Supports multi-template enrollment (e.g. Mac built-in mic + headset + speaker distance)
    stored as an L2-normalized float32 matrix in `data/owner_voiceprint.npy`.
    """

    def __init__(self, cfg: AudioGateConfig) -> None:
        self.cfg = cfg
        self._extractor = None
        self._templates: np.ndarray | None = None
        self._last_verified_at: float = 0.0

        model_path = resolve_path(cfg.voiceprint_model_path)
        if cfg.voiceprint_enabled and sherpa_onnx is not None and model_path.exists():
            try:
                ext_cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                    model=str(model_path),
                    num_threads=2,
                    provider="cpu",
                )
                self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(ext_cfg)
                logger.info("Loaded CAMPPlus voiceprint model from %s (dim=%d)", model_path, self._extractor.dim)
            except Exception as exc:
                logger.warning("Failed to init voiceprint model: %s", exc)
        elif cfg.voiceprint_enabled:
            logger.info("Voiceprint model not found at %s (run scripts/download_models.py)", model_path)

        self.reload_templates()

    @property
    def is_ready(self) -> bool:
        return self._extractor is not None and self._templates is not None and len(self._templates) > 0

    def reload_templates(self) -> bool:
        vp_path = resolve_path(self.cfg.voiceprint_file)
        if not vp_path.exists():
            self._templates = None
            return False
        arr = np.load(vp_path)
        if arr.ndim == 1:
            arr = arr[None, :]
        norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
        self._templates = (arr / norms).astype(np.float32)
        logger.info("Loaded %d owner voiceprint template(s) from %s", len(self._templates), vp_path)
        return True

    def extract_embedding(self, pcm16: bytes, sample_rate: int = 16000) -> np.ndarray | None:
        if self._extractor is None:
            return None
        samples = pcm16_bytes_to_float32(pcm16)
        if len(samples) < int(sample_rate * 0.4):
            return None
        stream = self._extractor.create_stream()
        stream.accept_waveform(sample_rate=sample_rate, waveform=samples.tolist())
        stream.input_finished()
        if not self._extractor.is_ready(stream):
            return None
        emb = np.asarray(self._extractor.compute(stream), dtype=np.float32)
        norm = float(np.linalg.norm(emb)) + 1e-12
        return emb / norm

    def save_templates(self, embeddings: list[np.ndarray]) -> Path:
        vp_path = resolve_path(self.cfg.voiceprint_file)
        vp_path.parent.mkdir(parents=True, exist_ok=True)
        mat = np.stack(embeddings, axis=0).astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
        mat = mat / norms
        np.save(vp_path, mat)
        self._templates = mat
        return vp_path

    def verify(self, pcm16: bytes, strict: bool = False) -> tuple[bool, float, str]:
        """Return (allowed, similarity_score, reason)."""
        if not self.cfg.voiceprint_enabled:
            return True, 1.0, "disabled"
        if not self.is_ready:
            return True, 1.0, "not_enrolled"

        duration_sec = len(pcm16) / (self.cfg.sample_rate * 2)
        # Short utterance grace period for non-strict conversational replies ("好"/"嗯")
        if not strict and duration_sec < 0.8:
            if (time.time() - self._last_verified_at) <= self.cfg.short_reply_trust_sec:
                return True, 1.0, "short_reply_grace"
            return False, 0.0, "too_short_unverified"

        emb = self.extract_embedding(pcm16, self.cfg.sample_rate)
        if emb is None or self._templates is None:
            return False, 0.0, "embedding_failed"

        scores = self._templates @ emb
        best = float(np.max(scores))
        threshold = self.cfg.voiceprint_strict_threshold if strict else self.cfg.voiceprint_threshold
        passed = best >= threshold
        if passed:
            self._last_verified_at = time.time()
        return passed, best, "ok" if passed else "mismatch"
