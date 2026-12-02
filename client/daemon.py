"""LocalJarvis Headless Client Daemon (Standby KWS + Hotkey + Hardware AEC + Remote Action Executor)."""

from __future__ import annotations

import asyncio
import json
import logging
import platform
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import websockets

from client.audio_io import BaseAudioIO, SAMPLE_RATE, create_audio_io, make_chime_pcm16
from hub.audio_gate import VoiceprintGate, pcm16_bytes_to_float32
from hub.config import ClientConfig, load_devices, load_settings, resolve_path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("localjarvis.client")

try:
    import sherpa_onnx
except ImportError:
    sherpa_onnx = None  # type: ignore[assignment]


class LocalWakeWordSpotter:
    """Offline Chinese custom wake-word detector powered by sherpa-onnx KWS (wenetspeech-3.3M)."""

    def __init__(self, cfg: ClientConfig) -> None:
        self._spotter = None
        self._stream = None
        model_dir = resolve_path(cfg.kws_model_dir)
        kw_file = resolve_path(cfg.kws_keywords_file)

        if sherpa_onnx is None:
            logger.warning("sherpa-onnx not installed; offline wake-word disabled")
            return
        if not model_dir.exists() or not kw_file.exists():
            logger.info(
                "Offline KWS disabled (missing %s or %s). Run scripts/download_models.py to enable voice wake-up.",
                model_dir,
                kw_file,
            )
            return

        enc = self._find_onnx(model_dir, "encoder")
        dec = self._find_onnx(model_dir, "decoder")
        joi = self._find_onnx(model_dir, "joiner")
        tok = model_dir / "tokens.txt"
        if not (enc and dec and joi and tok.exists()):
            logger.warning("Incomplete KWS model files in %s", model_dir)
            return

        try:
            self._spotter = sherpa_onnx.KeywordSpotter(
                tokens=str(tok),
                encoder=str(enc),
                decoder=str(dec),
                joiner=str(joi),
                keywords_file=str(kw_file),
                num_threads=2,
                sample_rate=SAMPLE_RATE,
                keywords_score=cfg.kws_score,
                keywords_threshold=cfg.kws_threshold,
                provider="cpu",
            )
            self._stream = self._spotter.create_stream()
            logger.info("Loaded offline Chinese KWS from %s (keywords=%s)", model_dir, kw_file)
        except Exception as exc:
            logger.warning("Failed to initialize KWS: %s", exc)

    @staticmethod
    def _find_onnx(folder: Path, prefix: str) -> Path | None:
        # Prefer int8 for lowest CPU usage if available, else fp32
        int8 = sorted(folder.glob(f"{prefix}*.int8.onnx"))
        if int8:
            return int8[0]
        fp32 = sorted(folder.glob(f"{prefix}*.onnx"))
        return fp32[0] if fp32 else None

    @property
    def enabled(self) -> bool:
        return self._spotter is not None and self._stream is not None

    def feed(self, pcm16: bytes) -> str | None:
        if not self.enabled:
            return None
        assert self._spotter and self._stream
        samples = pcm16_bytes_to_float32(pcm16)
        self._stream.accept_waveform(SAMPLE_RATE, samples.tolist())
        while self._spotter.is_ready(self._stream):
            self._spotter.decode_stream(self._stream)
        kw = self._spotter.get_result(self._stream)
        if kw:
            self._spotter.reset_stream(self._stream)
            return str(kw).strip()
        return None


class JarvisClientDaemon:
    def __init__(self, text_only: bool = False) -> None:
        self.settings = load_settings()
        self.devices = load_devices()
        self.cfg = self.settings.client
        self.text_only = text_only

        self.audio: BaseAudioIO | None = None if text_only else create_audio_io(self.cfg.audio_backend)
        self.kws = LocalWakeWordSpotter(self.cfg)
        self.voiceprint = VoiceprintGate(self.settings.audio_gate)

        self.talking = False
        self._running = True
        self._ws: Any = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._recent_standby_pcm: deque[bytes] = deque(maxlen=75)  # ~1.5s for wake voiceprint check
        self._chime_wake = make_chime_pcm16(880.0, 110)
        self._chime_sleep = make_chime_pcm16(440.0, 130)

    def _ws_url(self) -> str:
        base = self.cfg.hub_ws_url.rstrip("/")
        url = f"{base}/{self.cfg.client_id}"
        if self.settings.hub.auth_token:
            url += f"?token={self.settings.hub.auth_token}"
        return url

    async def _send_json(self, payload: dict[str, Any]) -> None:
        if self._ws is not None:
            try:
                await self._ws.send(json.dumps(payload, ensure_ascii=False))
            except Exception:
                pass

    async def request_wake(self, play_chime: bool = True, via_voice: bool = False) -> None:
        if self.talking:
            return
        if via_voice and self.voiceprint.is_ready:
            wake_pcm = b"".join(self._recent_standby_pcm)
            allowed, score, reason = self.voiceprint.verify(wake_pcm, strict=False)
            logger.info("Local wake voiceprint: allowed=%s score=%.3f (%s)", allowed, score, reason)
            if not allowed:
                return
        await self._send_json({"type": "wake"})
        if play_chime and self.audio:
            self.audio.write_playback(self._chime_wake)

    async def request_sleep(self) -> None:
        if not self.talking:
            return
        self.talking = False
        if self.audio:
            self.audio.clear_playback()
            self.audio.write_playback(self._chime_sleep)
        await self._send_json({"type": "sleep"})
        logger.info("Entered STANDBY mode")

    def toggle_talking_from_thread(self) -> None:
        if not self._loop:
            return
        if self.talking:
            asyncio.run_coroutine_threadsafe(self.request_sleep(), self._loop)
        else:
            asyncio.run_coroutine_threadsafe(self.request_wake(play_chime=True, via_voice=False), self._loop)

    def _start_hotkey_listener(self) -> None:
        if not self.cfg.hotkey_enabled:
            return
        try:
            from pynput import keyboard

            hotkeys = keyboard.GlobalHotKeys({"<ctrl>+<alt>+<space>": self.toggle_talking_from_thread})
            hotkeys.daemon = True
            hotkeys.start()
            logger.info("Global hotkey active: Ctrl+Option+Space (toggle Standby <-> Talking)")
        except Exception as exc:
            logger.info("Global hotkey unavailable (%s); use terminal Enter / voice wake-up instead", exc)

    def _start_stdin_loop(self) -> None:
        def _reader() -> None:
            print(
                "\n[LocalJarvis 端侧就绪] 交互指令:\n"
                "  • 直接按回车 (Enter): 切换 待机态 <-> 通话态\n"
                "  • 输入任意文字回车  : 直接发送文字对话/测试工具\n"
                "  • 输入 /quit        : 退出客户端\n",
                flush=True,
            )
            for line in sys.stdin:
                cmd = line.strip()
                if cmd == "/quit":
                    self._running = False
                    if self._loop and self._ws:
                        asyncio.run_coroutine_threadsafe(self._ws.close(), self._loop)
                    break
                if cmd == "":
                    self.toggle_talking_from_thread()
                elif self._loop:
                    asyncio.run_coroutine_threadsafe(
                        self._send_json({"type": "text_input", "text": cmd}),
                        self._loop,
                    )

        threading.Thread(target=_reader, daemon=True).start()

    async def _execute_local_action(self, action: str, params: dict[str, Any]) -> dict[str, Any]:
        if action == "open_app":
            app_name = str(params.get("app_name", "")).strip()
            if app_name not in self.devices.allowed_local_apps:
                return {"ok": False, "error": f"Client whitelist rejected app: {app_name}"}
            if platform.system() == "Darwin":
                res = await asyncio.to_thread(subprocess.run, ["open", "-a", app_name], capture_output=True, text=True)
                return {"ok": res.returncode == 0, "stderr": res.stderr.strip()}
            return {"ok": False, "error": f"open_app not yet implemented for {platform.system()}"}
        return {"ok": False, "error": f"Unsupported client action: {action}"}

    async def _mic_pump(self) -> None:
        assert self.audio is not None
        while self._running and self._ws is not None:
            frame = await asyncio.to_thread(self.audio.read_mic_frame, 0.15)
            if not frame:
                continue
            if self.talking:
                try:
                    await self._ws.send(frame)
                except Exception:
                    break
            else:
                self._recent_standby_pcm.append(frame)
                if self.kws.enabled:
                    kw = self.kws.feed(frame)
                    if kw:
                        logger.info("Wake word triggered: %s", kw)
                        await self.request_wake(play_chime=True, via_voice=True)

    async def _heartbeat(self) -> None:
        while self._running and self._ws is not None:
            await asyncio.sleep(25.0)
            await self._send_json({"type": "ping"})

    async def _recv_loop(self) -> None:
        assert self._ws is not None
        async for msg in self._ws:
            if isinstance(msg, bytes):
                if self.audio:
                    self.audio.write_playback(msg)
                continue
            try:
                data = json.loads(msg)
            except json.JSONDecodeError:
                continue
            mtype = data.get("type", "")
            if mtype == "hello":
                logger.info(
                    "Connected to Hub! persona=%s vad=%s voiceprint_ready=%s",
                    data.get("persona"),
                    data.get("vad_backend"),
                    data.get("voiceprint_ready"),
                )
            elif mtype == "wake_ack":
                if data.get("accepted"):
                    self.talking = True
                    logger.info("Entered TALKING mode (streaming AEC audio to Hub)")
            elif mtype == "clear":
                if self.audio:
                    self.audio.clear_playback()
                logger.info("Barge-in: cleared local speaker buffer")
            elif mtype == "sleep":
                if self.talking:
                    self.talking = False
                    if self.audio:
                        self.audio.clear_playback()
                        self.audio.write_playback(self._chime_sleep)
                logger.info("Returned to STANDBY (%s)", data.get("reason", ""))
            elif mtype == "subtitle":
                role = "你" if data.get("role") == "user" else "管家"
                emo = f"[{data['emotion']}]" if data.get("emotion") else ""
                print(f"{role}{emo}: {data.get('text', '')}", flush=True)
            elif mtype == "emotion":
                logger.debug("Emotion event (for future Live2D/3D): %s", data.get("value"))
            elif mtype == "state":
                if data.get("state") == "working":
                    print(f"[工具执行中] {data.get('tool')} {data.get('args', '')}", flush=True)
            elif mtype == "voiceprint_rejected":
                logger.info("Ignored non-owner voice (score=%s, reason=%s)", data.get("score"), data.get("reason"))
            elif mtype == "exec_local":
                req_id = data.get("req_id", "")
                res = await self._execute_local_action(data.get("action", ""), data.get("params", {}))
                await self._send_json({"type": "exec_result", "req_id": req_id, "result": res})
            elif mtype == "error":
                logger.error("Hub error: %s", data.get("message"))

    async def run(self) -> None:
        self._loop = asyncio.get_running_loop()
        if self.audio:
            self.audio.start()
            logger.info("Audio I/O active: %s", self.audio.name)
        self._start_hotkey_listener()
        self._start_stdin_loop()

        try:
            while self._running:
                url = self._ws_url()
                try:
                    logger.info("Connecting to Hub: %s", url.split("?")[0])
                    async with websockets.connect(url, max_size=4 * 1024 * 1024) as ws:
                        self._ws = ws
                        tasks = [
                            asyncio.create_task(self._recv_loop()),
                            asyncio.create_task(self._heartbeat()),
                        ]
                        if self.audio:
                            tasks.append(asyncio.create_task(self._mic_pump()))
                        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                        for t in pending:
                            t.cancel()
                        for t in done:
                            if not t.cancelled() and t.exception():
                                logger.warning("Connection task ended with error: %s", t.exception())
                except Exception as exc:
                    if self._running:
                        logger.warning("Hub connection lost (%s); reconnecting in 3s...", exc)
                        await asyncio.sleep(3.0)
                finally:
                    self._ws = None
                    self.talking = False
        finally:
            if self.audio:
                self.audio.stop()


def main() -> None:
    text_only = "--text-only" in sys.argv
    daemon = JarvisClientDaemon(text_only=text_only)
    try:
        asyncio.run(daemon.run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
