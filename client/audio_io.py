"""Client full-duplex audio I/O abstraction with native macOS hardware AEC support."""

from __future__ import annotations

import logging
import platform
import queue
import struct
import subprocess
import threading
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import sounddevice as sd

from hub.config import ROOT_DIR

logger = logging.getLogger("localjarvis.audio_io")

SAMPLE_RATE = 16000
FRAME_SAMPLES = 320  # 20ms @ 16kHz
FRAME_BYTES = FRAME_SAMPLES * 2
MACOS_BRIDGE_BIN = ROOT_DIR / "client" / "bin" / "macos_aec_bridge"


class BaseAudioIO(ABC):
    name: str = "base"

    @abstractmethod
    def start(self) -> None: ...

    @abstractmethod
    def stop(self) -> None: ...

    @abstractmethod
    def read_mic_frame(self, timeout: float = 0.2) -> bytes | None:
        """Read one ~20ms chunk of 16kHz mono Int16 PCM from mic."""

    @abstractmethod
    def write_playback(self, pcm16: bytes) -> None:
        """Enqueue 16kHz mono Int16 PCM bytes for speaker playback."""

    @abstractmethod
    def clear_playback(self) -> None:
        """Immediately flush queued speaker playback (for <20ms barge-in)."""


class MacOSAECAudioIO(BaseAudioIO):
    """Uses compiled Swift AVAudioEngine VoiceProcessingIO bridge for hardware-grade speaker AEC."""

    name = "macos_hardware_aec"

    def __init__(self, binary_path: Path = MACOS_BRIDGE_BIN) -> None:
        self.binary_path = binary_path
        self._proc: subprocess.Popen[bytes] | None = None
        self._mic_q: queue.Queue[bytes] = queue.Queue(maxsize=250)
        self._running = False
        self._reader_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._write_lock = threading.Lock()

    def start(self) -> None:
        if self._running:
            return
        self._proc = subprocess.Popen(
            [str(self.binary_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self._running = True
        self._reader_thread = threading.Thread(target=self._read_loop, daemon=True)
        self._stderr_thread = threading.Thread(target=self._stderr_loop, daemon=True)
        self._reader_thread.start()
        self._stderr_thread.start()
        logger.info("Started macOS native hardware AEC bridge: %s", self.binary_path)

    def _stderr_loop(self) -> None:
        assert self._proc and self._proc.stderr
        for raw in self._proc.stderr:
            line = raw.decode("utf-8", errors="replace").strip()
            if line:
                logger.info("[macos_aec_bridge] %s", line)

    def _read_loop(self) -> None:
        assert self._proc and self._proc.stdout
        buf = bytearray()
        while self._running:
            chunk = self._proc.stdout.read(FRAME_BYTES)
            if not chunk:
                break
            buf.extend(chunk)
            while len(buf) >= FRAME_BYTES:
                frame = bytes(buf[:FRAME_BYTES])
                del buf[:FRAME_BYTES]
                try:
                    self._mic_q.put_nowait(frame)
                except queue.Full:
                    try:
                        self._mic_q.get_nowait()
                        self._mic_q.put_nowait(frame)
                    except queue.Empty:
                        pass

    def read_mic_frame(self, timeout: float = 0.2) -> bytes | None:
        try:
            return self._mic_q.get(timeout=timeout)
        except queue.Empty:
            return None

    def write_playback(self, pcm16: bytes) -> None:
        if not self._running or not self._proc or not self._proc.stdin or not pcm16:
            return
        packet = b"\x01" + struct.pack(">I", len(pcm16)) + pcm16
        with self._write_lock:
            try:
                self._proc.stdin.write(packet)
                self._proc.stdin.flush()
            except BrokenPipeError:
                pass

    def clear_playback(self) -> None:
        if not self._running or not self._proc or not self._proc.stdin:
            return
        with self._write_lock:
            try:
                self._proc.stdin.write(b"\x02")
                self._proc.stdin.flush()
            except BrokenPipeError:
                pass

    def stop(self) -> None:
        self._running = False
        if self._proc:
            try:
                if self._proc.stdin:
                    self._proc.stdin.write(b"\x03")
                    self._proc.stdin.flush()
            except Exception:
                pass
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2)
            except Exception:
                self._proc.kill()
            self._proc = None


class SoundDeviceAudioIO(BaseAudioIO):
    """Cross-platform full-duplex PortAudio fallback (best for headphones or with external AEC)."""

    name = "sounddevice"

    def __init__(self) -> None:
        self._mic_q: queue.Queue[bytes] = queue.Queue(maxsize=250)
        self._play_buf = bytearray()
        self._play_lock = threading.Lock()
        self._stream: sd.RawStream | None = None

    def _callback(self, indata, outdata, frames, time_info, status) -> None:  # type: ignore[no-untyped-def]
        mic_bytes = bytes(indata)
        try:
            self._mic_q.put_nowait(mic_bytes)
        except queue.Full:
            pass

        need = len(outdata)
        with self._play_lock:
            avail = len(self._play_buf)
            if avail >= need:
                outdata[:] = self._play_buf[:need]
                del self._play_buf[:need]
            elif avail > 0:
                outdata[:avail] = self._play_buf
                outdata[avail:] = bytes(need - avail)
                self._play_buf.clear()
            else:
                outdata[:] = bytes(need)

    def start(self) -> None:
        self._stream = sd.RawStream(
            samplerate=SAMPLE_RATE,
            blocksize=FRAME_SAMPLES,
            channels=1,
            dtype="int16",
            callback=self._callback,
        )
        self._stream.start()
        logger.info("Started cross-platform sounddevice full-duplex stream (16kHz Int16)")

    def read_mic_frame(self, timeout: float = 0.2) -> bytes | None:
        try:
            return self._mic_q.get(timeout=timeout)
        except queue.Empty:
            return None

    def write_playback(self, pcm16: bytes) -> None:
        if not pcm16:
            return
        with self._play_lock:
            self._play_buf.extend(pcm16)

    def clear_playback(self) -> None:
        with self._play_lock:
            self._play_buf.clear()

    def stop(self) -> None:
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None


def create_audio_io(backend: str = "auto") -> BaseAudioIO:
    is_mac = platform.system() == "Darwin"
    if backend in ("auto", "macos_aec") and is_mac and MACOS_BRIDGE_BIN.exists():
        return MacOSAECAudioIO(MACOS_BRIDGE_BIN)
    if backend == "macos_aec" and not MACOS_BRIDGE_BIN.exists():
        logger.warning("macos_aec requested but binary %s not compiled; falling back to sounddevice", MACOS_BRIDGE_BIN)
    return SoundDeviceAudioIO()


def make_chime_pcm16(freq_hz: float = 880.0, duration_ms: int = 120, volume: float = 0.25) -> bytes:
    """Generate a soft pleasant sine chime in 16kHz Int16 PCM (zero external audio files needed)."""
    n = int(SAMPLE_RATE * duration_ms / 1000.0)
    t = np.linspace(0, duration_ms / 1000.0, n, endpoint=False)
    envelope = np.sin(np.pi * np.linspace(0, 1, n))
    wave = np.sin(2 * np.pi * freq_hz * t) * envelope * volume
    return (np.clip(wave, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
