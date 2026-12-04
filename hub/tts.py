"""Pluggable TTS providers (Edge-TTS built-in + HTTP local clone TTS adapter) and ordered sentence queue."""

from __future__ import annotations

import asyncio
import logging
import re
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from urllib.parse import urlsplit

import edge_tts
import httpx
import miniaudio

from hub.config import TTSConfig

logger = logging.getLogger("localjarvis.tts")

TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1

# Strip accidental markdown / emoji / stage directions before speaking
_CLEAN_RE = re.compile(r"[`*_#>~]|\[[^\]]{1,24}\]")
_SPLIT_RE = re.compile(r"(?<=[。！？；\.\!\?;，,])\s*")
_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

# Common Sino-Japanese / Blue Archive proper-noun fixes when synthesizing JA with IndexTTS-2.5
_JA_PRONUNCIATION_FIXES: tuple[tuple[str, str], ...] = (
    ("老師", "先生"),
    ("老师", "先生"),
    ("杏山和紗", "きょうやま カズサ"),
    ("杏山和纱", "きょうやま カズサ"),
    ("和紗", "カズサ"),
    ("和纱", "カズサ"),
    ("宇澤玲紗", "うざわ レイサ"),
    ("宇泽玲纱", "うざわ レイサ"),
    ("玲紗", "レイサ"),
    ("玲纱", "レイサ"),
)


def normalize_ja_for_indextts(text: str) -> str:
    for wrong, right in _JA_PRONUNCIATION_FIXES:
        text = text.replace(wrong, right)
    return text


def detect_indextts_lang(text: str) -> str:
    """Detect IndexTTS-2.5 language code (JA / ZH / EN) from text script."""
    if _KANA_RE.search(text):
        return "JA"
    if _CJK_RE.search(text):
        return "ZH"
    return "EN"


def clean_for_speech(text: str) -> str:
    cleaned = _CLEAN_RE.sub("", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def decode_audio_to_pcm16(audio_bytes: bytes, target_sr: int = TARGET_SAMPLE_RATE) -> bytes:
    """Decode WAV / MP3 / FLAC / OGG to 16kHz mono signed 16-bit PCM with zero ffmpeg dependency."""
    if not audio_bytes:
        return b""
    decoded = miniaudio.decode(
        audio_bytes,
        output_format=miniaudio.SampleFormat.SIGNED16,
        nchannels=TARGET_CHANNELS,
        sample_rate=target_sr,
    )
    return bytes(decoded.samples)


class TTSProvider(ABC):
    name: str = "base"

    @abstractmethod
    async def synthesize_pcm16(self, text: str, emotion: str = "neutral", lang: str | None = None) -> bytes:
        """Synthesize text into 16kHz mono 16-bit little-endian PCM bytes."""


class EdgeTTSProvider(TTSProvider):
    """Zero-config built-in free TTS fallback powered by Microsoft Edge TTS."""

    name = "edge"

    def __init__(self, voice: str = "zh-CN-XiaoyiNeural", rate: str = "+5%") -> None:
        self.voice = voice
        self.rate = rate

    async def synthesize_pcm16(self, text: str, emotion: str = "neutral", lang: str | None = None) -> bytes:
        spoken = clean_for_speech(text)
        if not spoken:
            return b""
        target_lang = (lang or "").lower()
        voice = "ja-JP-NanamiNeural" if (target_lang == "ja" or (not target_lang and _KANA_RE.search(spoken))) else self.voice
        comm = edge_tts.Communicate(spoken, voice=voice, rate=self.rate)
        mp3_chunks: list[bytes] = []
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                mp3_chunks.append(chunk["data"])
        if not mp3_chunks:
            return b""
        mp3_bytes = b"".join(mp3_chunks)
        return await asyncio.to_thread(decode_audio_to_pcm16, mp3_bytes, TARGET_SAMPLE_RATE)


class HttpCloneTTSProvider(TTSProvider):
    """Pluggable adapter for local GPU voice-cloning servers (GPT-SoVITS v4 / CosyVoice 3 / IndexTTS 2 / OpenAudio S1).

    Automatically falls back to EdgeTTSProvider if the GPU node is offline or times out.
    """

    name = "http_clone"

    def __init__(self, cfg: TTSConfig, fallback: TTSProvider | None = None) -> None:
        self.cfg = cfg
        self.fallback = fallback
        host = (urlsplit(cfg.clone_url).hostname or "").lower()
        is_local = host in {"127.0.0.1", "localhost", "::1"} or host.startswith(("10.", "192.168.", "172."))
        headers = {"X-Tunnel-Skip-AntiPhishing-Page": "1"} if host.endswith(".devtunnels.ms") else {}
        self._client = httpx.AsyncClient(timeout=cfg.clone_timeout_sec, trust_env=not is_local, headers=headers)

    async def synthesize_pcm16(self, text: str, emotion: str = "neutral", lang: str | None = None) -> bytes:
        spoken = clean_for_speech(text)
        if not spoken:
            return b""
        if not self.cfg.clone_url:
            if self.fallback:
                return await self.fallback.synthesize_pcm16(spoken, emotion, lang=lang)
            return b""

        payload = self._build_payload(spoken, emotion, lang_override=lang)
        try:
            resp = await self._client.post(self.cfg.clone_url, json=payload)
            resp.raise_for_status()
            ctype = resp.headers.get("content-type", "").lower()
            raw = resp.content
            if "audio/pcm" in ctype or "application/octet-stream" in ctype:
                return raw
            return await asyncio.to_thread(decode_audio_to_pcm16, raw, TARGET_SAMPLE_RATE)
        except Exception as exc:
            logger.warning("Local clone TTS (%s) unavailable: %s", self.cfg.clone_url, exc)
            if self.cfg.fallback_to_edge and self.fallback is not None:
                return await self.fallback.synthesize_pcm16(spoken, emotion, lang=lang)
            raise

    def _build_payload(self, text: str, emotion: str, lang_override: str | None = None) -> dict:
        engine = self.cfg.clone_engine.lower()
        extra = dict(self.cfg.clone_extra)
        if engine == "indextts":
            # IndexTTS-2.5 server payload with tuned cross-lingual defaults (Recipe A)
            lang_cfg = str(lang_override or extra.pop("lang", "auto"))
            extra.pop("lang", None)
            lang = detect_indextts_lang(text) if lang_cfg.lower() == "auto" else lang_cfg.upper()
            final_text = normalize_ja_for_indextts(text) if lang == "JA" else text
            payload: dict = {
                "text": final_text,
                "lang": lang,
                "temperature": extra.pop("temperature", 0.6),
                "top_p": extra.pop("top_p", 0.7),
                "top_k": extra.pop("top_k", 20),
                "duration_factor": extra.pop("duration_factor", 0.95),
                **extra,
            }
            if not payload.get("spk_audio_prompt"):
                neutral_ref = self.cfg.emotion_refs.get("neutral") or self.cfg.emotion_refs.get("default")
                if neutral_ref and neutral_ref.ref_audio_path:
                    payload["spk_audio_prompt"] = neutral_ref.ref_audio_path
            if emotion and emotion not in {"neutral", "default"}:
                emo_cfg = self.cfg.emotion_refs.get(emotion)
                if emo_cfg is not None:
                    if emo_cfg.emo_vector:
                        payload["emo_vector"] = list(emo_cfg.emo_vector)
                        if emo_cfg.emo_alpha > 0:
                            payload["emo_alpha"] = emo_cfg.emo_alpha
                    elif emo_cfg.ref_audio_path and emo_cfg.emo_alpha > 0:
                        payload["emo_audio_prompt"] = emo_cfg.ref_audio_path
                        payload["emo_alpha"] = emo_cfg.emo_alpha
            return payload
        if engine == "gpt_sovits":
            # GPT-SoVITS v4 api_v2.py payload with emotion-based reference audio routing
            ref_cfg = (
                self.cfg.emotion_refs.get(emotion)
                or self.cfg.emotion_refs.get("neutral")
                or self.cfg.emotion_refs.get("default")
            )
            payload: dict = {
                "text": text,
                "text_lang": extra.pop("text_lang", "zh"),
                "media_type": extra.pop("media_type", "wav"),
                "streaming_mode": False,
                "text_split_method": extra.pop("text_split_method", "cut5"),
                **extra,
            }
            if ref_cfg is not None:
                payload["ref_audio_path"] = ref_cfg.ref_audio_path
                payload["prompt_text"] = ref_cfg.prompt_text
                payload["prompt_lang"] = ref_cfg.prompt_lang
                if ref_cfg.aux_ref_audio_paths:
                    payload["aux_ref_audio_paths"] = list(ref_cfg.aux_ref_audio_paths)
            return payload
        if engine == "openai":
            # OpenAI / OpenAudio S1 compatible /v1/audio/speech payload
            return {
                "model": extra.pop("model", "tts-1"),
                "voice": extra.pop("voice", "default"),
                "input": text,
                "response_format": "wav",
                **extra,
            }
        # Generic / CosyVoice / IndexTTS custom wrapper JSON payload
        return {"text": text, "emotion": emotion, **extra}

    async def aclose(self) -> None:
        await self._client.aclose()


def build_tts_provider(cfg: TTSConfig) -> TTSProvider:
    edge = EdgeTTSProvider(voice=cfg.edge_voice, rate=cfg.edge_rate)
    if cfg.provider == "http_clone" and cfg.clone_url:
        return HttpCloneTTSProvider(cfg, fallback=edge if cfg.fallback_to_edge else None)
    return edge


class SentenceSplitter:
    """Incrementally splits streamed LLM text into speakable clauses on punctuation."""

    def __init__(self, min_chars: int = 6) -> None:
        self.min_chars = min_chars
        self._buf = ""

    def feed(self, delta: str) -> list[str]:
        self._buf += delta
        parts = _SPLIT_RE.split(self._buf)
        if len(parts) <= 1:
            return []
        ready: list[str] = []
        carry = ""
        for part in parts[:-1]:
            candidate = (carry + part).strip()
            if len(clean_for_speech(candidate)) >= self.min_chars:
                ready.append(candidate)
                carry = ""
            else:
                carry = candidate
        self._buf = carry + parts[-1]
        return ready

    def flush(self) -> str | None:
        rem = self._buf.strip()
        self._buf = ""
        return rem if clean_for_speech(rem) else None


@dataclass
class TTSChunkResult:
    seq: int
    text: str
    emotion: str
    pcm16: bytes


class TTSTaskManager:
    """Concurrently synthesizes queued sentences while yielding audio strictly in sequence order.

    Supports immediate cancellation on user barge-in.
    """

    def __init__(self, provider: TTSProvider) -> None:
        self.provider = provider
        self._tasks: list[tuple[int, str, str, asyncio.Task[bytes]]] = []
        self._next_seq = 0
        self._cancelled = False
        self._done_enqueuing = False
        self._new_item = asyncio.Event()

    def enqueue(self, text: str, emotion: str = "neutral", lang: str | None = None) -> int:
        if self._cancelled:
            return -1
        seq = self._next_seq
        self._next_seq += 1
        task = asyncio.create_task(self.provider.synthesize_pcm16(text, emotion, lang=lang))
        self._tasks.append((seq, text, emotion, task))
        self._new_item.set()
        return seq

    def finish(self) -> None:
        self._done_enqueuing = True
        self._new_item.set()

    def cancel(self) -> None:
        self._cancelled = True
        for _, _, _, task in self._tasks:
            if not task.done():
                task.cancel()
        self._new_item.set()

    async def iter_ordered(self) -> AsyncIterator[TTSChunkResult]:
        idx = 0
        while not self._cancelled:
            if idx < len(self._tasks):
                seq, text, emotion, task = self._tasks[idx]
                idx += 1
                try:
                    pcm = await task
                except asyncio.CancelledError:
                    break
                except Exception as exc:
                    logger.error("TTS synthesis failed for seq=%d (%s): %s", seq, text, exc)
                    continue
                if self._cancelled:
                    break
                if pcm:
                    yield TTSChunkResult(seq=seq, text=text, emotion=emotion, pcm16=pcm)
            elif self._done_enqueuing:
                break
            else:
                self._new_item.clear()
                await self._new_item.wait()
