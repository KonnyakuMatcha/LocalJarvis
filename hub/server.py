"""Unified LocalJarvis Hub Server (FastAPI + Full-Duplex WebSocket + iPhone HTTP /api/voice)."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

import httpx
import uvicorn
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from hub.audio_gate import StreamingVAD, VoiceprintGate
from hub.brain import JarvisBrain, pcm16_to_wav_bytes
from hub.config import load_devices, load_persona, load_settings, resolve_path
from hub.memory import MemoryStore
from hub.tts import SentenceSplitter, TTSTaskManager, build_tts_provider, decode_audio_to_pcm16
from hub.tools import ToolRegistry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("localjarvis.server")


@dataclass
class ClientSession:
    client_id: str
    ws: WebSocket
    vad: StreamingVAD
    talking: bool = False
    ai_speaking: bool = False
    current_task: asyncio.Task[None] | None = None
    current_tts_mgr: TTSTaskManager | None = None
    last_model_msg_id: int = -1
    spoken_sentences: list[str] = field(default_factory=list)
    last_activity_at: float = field(default_factory=time.time)
    reply_lang: str = "auto"  # "auto" | "zh" | "ja"
    pending_exec: dict[str, asyncio.Future[dict[str, Any]]] = field(default_factory=dict)


class HubRuntime:
    def __init__(self) -> None:
        self.settings = load_settings()
        self.persona = load_persona()
        self.devices = load_devices()

        db_path = resolve_path(self.settings.data_dir) / "memory.db"
        self.memory = MemoryStore(db_path=db_path)
        self.voiceprint = VoiceprintGate(self.settings.audio_gate)
        self.tts_provider = build_tts_provider(self.settings.tts)
        self.clients: dict[str, ClientSession] = {}
        self.tools = ToolRegistry(
            devices_cfg=self.devices,
            client_executor=self.execute_on_client,
            list_connected_clients=lambda: list(self.clients.keys()),
        )
        self.brain = JarvisBrain(
            llm_cfg=self.settings.llm,
            persona_cfg=self.persona,
            api_key=self.settings.gemini_api_key,
            memory=self.memory,
            tools=self.tools,
        )

        # Multi-device 500ms wake-up deduplication lock
        self._wake_lock_until: float = 0.0
        self._wake_winner_id: str = ""
        self._turn_counter: int = 0

    def try_claim_wake(self, client_id: str) -> bool:
        now = time.time()
        if now < self._wake_lock_until and self._wake_winner_id != client_id:
            logger.info("Wake ignored for %s (already claimed by %s)", client_id, self._wake_winner_id)
            return False
        self._wake_lock_until = now + (self.settings.hub.wake_lock_ms / 1000.0)
        self._wake_winner_id = client_id
        # Put any other currently talking client back to standby
        for cid, sess in list(self.clients.items()):
            if cid != client_id and sess.talking:
                sess.talking = False
                asyncio.create_task(self.cancel_session_response(sess, interrupted=False))
                asyncio.create_task(self.send_json(sess, {"type": "sleep", "reason": "handoff"}))
        return True

    async def send_json(self, sess: ClientSession, payload: dict[str, Any]) -> None:
        try:
            await sess.ws.send_text(json.dumps(payload, ensure_ascii=False))
        except Exception:
            pass

    async def send_pcm(self, sess: ClientSession, pcm16: bytes) -> None:
        # Stream in 3200-byte chunks (~100ms @ 16kHz Int16) so barge-in stops audio cleanly
        chunk_size = 3200
        for i in range(0, len(pcm16), chunk_size):
            if not sess.ai_speaking:
                break
            await sess.ws.send_bytes(pcm16[i : i + chunk_size])
            await asyncio.sleep(0)

    async def execute_on_client(self, client_id: str, action: str, params: dict[str, Any]) -> dict[str, Any]:
        sess = self.clients.get(client_id)
        if not sess:
            return {"ok": False, "error": f"端侧 '{client_id}' 当前不在线"}
        req_id = uuid.uuid4().hex[:10]
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        sess.pending_exec[req_id] = fut
        await self.send_json(sess, {"type": "exec_local", "req_id": req_id, "action": action, "params": params})
        try:
            return await asyncio.wait_for(fut, timeout=15.0)
        except TimeoutError:
            sess.pending_exec.pop(req_id, None)
            return {"ok": False, "error": f"端侧 '{client_id}' 执行超时"}

    async def cancel_session_response(self, sess: ClientSession, interrupted: bool = True) -> None:
        sess.ai_speaking = False
        if sess.current_tts_mgr is not None:
            sess.current_tts_mgr.cancel()
            sess.current_tts_mgr = None
        if sess.current_task is not None and not sess.current_task.done():
            sess.current_task.cancel()
            try:
                await sess.current_task
            except (asyncio.CancelledError, Exception):
                pass
        sess.current_task = None
        if interrupted:
            await self.send_json(sess, {"type": "clear"})
            await self.send_json(sess, {"type": "state", "state": "listening"})
            if sess.last_model_msg_id > 0:
                spoken = "".join(sess.spoken_sentences)
                self.memory.mark_message_interrupted(sess.last_model_msg_id, spoken)
                sess.last_model_msg_id = -1

    async def handle_utterance(
        self,
        sess: ClientSession,
        pcm16: bytes | None = None,
        text: str | None = None,
        bypass_voiceprint: bool = False,
        reply_lang: str | None = None,
    ) -> None:
        # Step 1: Owner voiceprint gate on spoken audio
        strict_passed = True
        if pcm16 and not bypass_voiceprint:
            allowed, score, reason = self.voiceprint.verify(pcm16, strict=False)
            logger.info("Voiceprint check (%s): allowed=%s score=%.3f reason=%s", sess.client_id, allowed, score, reason)
            if not allowed:
                await self.send_json(sess, {"type": "voiceprint_rejected", "score": round(score, 3), "reason": reason})
                return
            if self.tools.get_pending_confirmation() is not None:
                strict_passed, s_score, _ = self.voiceprint.verify(pcm16, strict=True)
                logger.info("Strict L3 voiceprint check: passed=%s score=%.3f", strict_passed, s_score)

        # Cancel any previous turn before starting the new turn
        await self.cancel_session_response(sess, interrupted=False)
        sess.last_activity_at = time.time()
        sess.spoken_sentences.clear()
        sess.last_model_msg_id = -1

        effective_lang = (reply_lang or sess.reply_lang or "auto").lower()
        if effective_lang not in {"auto", "zh", "ja"}:
            effective_lang = "auto"
        sess.reply_lang = effective_lang

        sess.current_task = asyncio.create_task(
            self._run_turn(
                sess,
                pcm16=pcm16,
                text=text,
                strict_voiceprint_passed=strict_passed,
                reply_lang=effective_lang,
            )
        )

    async def _run_turn(
        self,
        sess: ClientSession,
        pcm16: bytes | None,
        text: str | None,
        strict_voiceprint_passed: bool,
        reply_lang: str = "auto",
    ) -> None:
        tts_mgr = TTSTaskManager(self.tts_provider)
        sess.current_tts_mgr = tts_mgr
        sess.ai_speaking = True
        splitter = SentenceSplitter(min_chars=self.settings.tts.min_sentence_chars)

        heard_text = text or ""
        full_reply: list[str] = []
        current_emotion = "neutral"
        sleep_after = False
        tts_lang = reply_lang if reply_lang in {"zh", "ja"} else None

        async def _producer() -> None:
            nonlocal heard_text, current_emotion, sleep_after
            try:
                await self.send_json(sess, {"type": "state", "state": "thinking"})
                async for ev in self.brain.respond_stream(
                    user_pcm16=pcm16,
                    user_text=text,
                    active_client_id=sess.client_id,
                    strict_voiceprint_passed=strict_voiceprint_passed,
                    reply_lang=reply_lang,
                ):
                    if ev.kind == "heard":
                        heard_text = ev.value
                        await self.send_json(sess, {"type": "subtitle", "role": "user", "text": heard_text})
                    elif ev.kind == "emotion":
                        current_emotion = ev.value
                        await self.send_json(sess, {"type": "emotion", "value": current_emotion})
                    elif ev.kind == "tool_start":
                        await self.send_json(
                            sess, {"type": "state", "state": "working", "tool": ev.value, "args": ev.meta or {}}
                        )
                    elif ev.kind == "tool_done":
                        await self.send_json(sess, {"type": "tool_result", "tool": ev.value, "result": ev.meta or {}})
                    elif ev.kind == "text_delta":
                        full_reply.append(ev.value)
                        await self.send_json(sess, {"type": "text_delta", "text": ev.value})
                        for sentence in splitter.feed(ev.value):
                            tts_mgr.enqueue(sentence, current_emotion, lang=tts_lang)
                    elif ev.kind == "sleep":
                        sleep_after = True

                tail = splitter.flush()
                if tail:
                    tts_mgr.enqueue(tail, current_emotion, lang=tts_lang)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Brain turn failed")
                err_msg = "不好意思，我刚才连接大脑出错了，请稍后再试。"
                full_reply.append(err_msg)
                tts_mgr.enqueue(err_msg, "sad")
                await self.send_json(sess, {"type": "error", "message": str(exc)})
            finally:
                tts_mgr.finish()

        producer_task = asyncio.create_task(_producer())
        try:
            await self.send_json(sess, {"type": "state", "state": "speaking"})
            async for chunk in tts_mgr.iter_ordered():
                if not sess.ai_speaking:
                    break
                await self.send_json(
                    sess,
                    {"type": "subtitle", "role": "assistant", "text": chunk.text, "emotion": chunk.emotion},
                )
                await self.send_pcm(sess, chunk.pcm16)
                sess.spoken_sentences.append(chunk.text)

            await producer_task

            # Persist clean text-only history
            user_record = heard_text.strip() or "（用户语音）"
            reply_record = "".join(full_reply).strip()
            self.memory.add_message("user", user_record)
            if reply_record:
                sess.last_model_msg_id = self.memory.add_message("model", reply_record)

            self._turn_counter += 1
            if self._turn_counter % self.settings.llm.memory_distill_interval == 0:
                asyncio.create_task(self.brain.distill_long_term_memory())

            sess.ai_speaking = False
            sess.last_activity_at = time.time()
            await self.send_json(sess, {"type": "turn_done"})
            if sleep_after:
                sess.talking = False
                await self.send_json(sess, {"type": "sleep", "reason": "verbal_goodbye"})
            else:
                await self.send_json(sess, {"type": "state", "state": "listening"})
        except asyncio.CancelledError:
            producer_task.cancel()
            tts_mgr.cancel()
            raise
        finally:
            if not producer_task.done():
                producer_task.cancel()
            sess.ai_speaking = False


def create_app(runtime: HubRuntime | None = None) -> FastAPI:
    rt = runtime or HubRuntime()
    app = FastAPI(title="LocalJarvis Hub", version="0.1.0")
    app.state.runtime = rt

    def _check_auth(token: str | None) -> None:
        expected = rt.settings.hub.auth_token
        if expected and token != expected:
            raise HTTPException(status_code=401, detail="Invalid auth token")

    @app.get("/")
    async def web_ui() -> FileResponse:
        return FileResponse(Path(__file__).resolve().parent / "static" / "index.html")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "version": "0.1.0"}

    @app.get("/api/status")
    async def api_status(x_jarvis_token: str | None = Header(default=None)) -> dict[str, Any]:
        _check_auth(x_jarvis_token)
        sample_vad = StreamingVAD(rt.settings.audio_gate)
        return {
            "persona": rt.persona.name,
            "llm_model": rt.settings.llm.model,
            "api_key_configured": bool(rt.settings.gemini_api_key),
            "tts_provider": rt.tts_provider.name,
            "tts_engine": rt.settings.tts.clone_engine,
            "clone_url": rt.settings.tts.clone_url,
            "vad_backend": sample_vad.backend_name,
            "voiceprint_ready": rt.voiceprint.is_ready,
            "connected_clients": [
                {"client_id": cid, "talking": s.talking, "ai_speaking": s.ai_speaking}
                for cid, s in rt.clients.items()
            ],
            "memory_messages": rt.memory.count_messages(),
            "long_term_facts": len(rt.memory.get_memories()),
        }

    @app.get("/api/history")
    async def api_history(x_jarvis_token: str | None = Header(default=None)) -> dict[str, Any]:
        _check_auth(x_jarvis_token)
        msgs = rt.memory.get_recent_messages(max_turns=25)
        facts = rt.memory.get_memories(limit=20)
        return {
            "messages": [
                {"id": m.id, "role": m.role, "content": m.content, "interrupted": m.interrupted, "created_at": m.created_at}
                for m in msgs
            ],
            "facts": [{"id": f.id, "fact": f.fact} for f in facts],
        }

    @app.post("/api/history/clear")
    async def api_history_clear(x_jarvis_token: str | None = Header(default=None)) -> dict[str, Any]:
        _check_auth(x_jarvis_token)
        rt.memory.clear_messages()
        return {"status": "cleared"}

    @app.get("/api/tts/health")
    async def api_tts_health(x_jarvis_token: str | None = Header(default=None)) -> dict[str, Any]:
        _check_auth(x_jarvis_token)
        provider = rt.settings.tts.provider
        engine = rt.settings.tts.clone_engine
        clone_url = rt.settings.tts.clone_url
        clone_online = False
        error_detail = ""
        if provider == "http_clone" and clone_url:
            parts = urlsplit(clone_url)
            host = (parts.hostname or "").lower()
            is_local = host in {"127.0.0.1", "localhost", "::1"} or host.startswith(("10.", "192.168.", "172."))
            health_url = f"{parts.scheme}://{parts.netloc}/health"
            headers = {"X-Tunnel-Skip-AntiPhishing-Page": "1"} if host.endswith(".devtunnels.ms") else {}
            try:
                async with httpx.AsyncClient(
                    timeout=4.0, trust_env=not is_local, follow_redirects=False, headers=headers
                ) as client:
                    r = await client.get(health_url)
                    clone_online = r.status_code == 200
                    if not clone_online:
                        error_detail = f"HTTP {r.status_code}"
            except Exception as exc:
                clone_online = False
                error_detail = str(exc)
            logger.info("TTS health check (%s): online=%s %s", health_url, clone_online, error_detail)
        return {
            "provider": provider,
            "engine": engine,
            "clone_url": clone_url,
            "clone_online": clone_online,
            "error": error_detail,
            "fallback_to_edge": rt.settings.tts.fallback_to_edge,
        }

    class DirectTTSRequest(BaseModel):
        text: str
        emotion: str = "neutral"
        lang: str = "auto"

    @app.post("/api/tts")
    async def api_direct_tts(
        req: DirectTTSRequest,
        x_jarvis_token: str | None = Header(default=None),
    ) -> Response:
        """Direct TTS audition endpoint for the Web UI (does not invoke LLM)."""
        _check_auth(x_jarvis_token)
        text = req.text.strip()
        if not text:
            raise HTTPException(status_code=400, detail="text is required")
        lang_override = req.lang.lower() if req.lang.lower() in {"zh", "ja", "en"} else None
        pcm16 = await rt.tts_provider.synthesize_pcm16(text, req.emotion, lang=lang_override)
        wav_bytes = pcm16_to_wav_bytes(pcm16) if pcm16 else b""
        return Response(content=wav_bytes, media_type="audio/wav")

    @app.post("/api/voice")
    async def api_voice(
        audio: UploadFile | None = File(default=None),
        text: str | None = Form(default=None),
        x_jarvis_token: str | None = Header(default=None),
    ) -> Response:
        """Single-turn voice/text endpoint designed for iPhone Shortcuts / Siri."""
        _check_auth(x_jarvis_token)
        pcm16: bytes | None = None
        if audio is not None:
            raw = await audio.read()
            if raw:
                pcm16 = await asyncio.to_thread(decode_audio_to_pcm16, raw, 16000)
                allowed, score, reason = rt.voiceprint.verify(pcm16, strict=False)
                if not allowed:
                    raise HTTPException(status_code=403, detail=f"Voiceprint rejected ({reason}, score={score:.2f})")
        if not pcm16 and not (text and text.strip()):
            raise HTTPException(status_code=400, detail="Either audio file or text must be provided")

        heard = text or ""
        reply_parts: list[str] = []
        emotion = "neutral"
        async for ev in rt.brain.respond_stream(user_pcm16=pcm16, user_text=text, active_client_id=""):
            if ev.kind == "heard":
                heard = ev.value
            elif ev.kind == "emotion":
                emotion = ev.value
            elif ev.kind == "text_delta":
                reply_parts.append(ev.value)

        reply_text = "".join(reply_parts).strip()
        rt.memory.add_message("user", heard.strip() or "（移动端语音）")
        if reply_text:
            rt.memory.add_message("model", reply_text)

        out_pcm = await rt.tts_provider.synthesize_pcm16(reply_text, emotion) if reply_text else b""
        wav_bytes = pcm16_to_wav_bytes(out_pcm) if out_pcm else b""
        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={
                "X-Jarvis-Text": quote(reply_text),
                "X-Jarvis-Emotion": emotion,
                "X-Jarvis-Heard": quote(heard),
            },
        )

    @app.websocket("/ws/client/{client_id}")
    async def ws_client(ws: WebSocket, client_id: str) -> None:
        expected = rt.settings.hub.auth_token
        if expected and ws.query_params.get("token") != expected:
            await ws.close(code=4401)
            return

        await ws.accept()
        sess = ClientSession(client_id=client_id, ws=ws, vad=StreamingVAD(rt.settings.audio_gate))
        rt.clients[client_id] = sess
        logger.info("Client connected: %s (vad=%s)", client_id, sess.vad.backend_name)
        await rt.send_json(
            sess,
            {
                "type": "hello",
                "persona": rt.persona.name,
                "vad_backend": sess.vad.backend_name,
                "voiceprint_ready": rt.voiceprint.is_ready,
                "talking_timeout_sec": rt.settings.hub.talking_timeout_sec,
            },
        )

        # Idle timeout watcher inside Talking state
        async def _timeout_watcher() -> None:
            timeout_sec = rt.settings.hub.talking_timeout_sec
            while True:
                await asyncio.sleep(2.0)
                if sess.talking and not sess.ai_speaking:
                    if (time.time() - sess.last_activity_at) > timeout_sec:
                        sess.talking = False
                        sess.vad.reset()
                        await rt.send_json(sess, {"type": "sleep", "reason": "idle_timeout"})

        watcher = asyncio.create_task(_timeout_watcher())
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break

                if msg.get("bytes") is not None:
                    pcm_chunk: bytes = msg["bytes"]
                    if not sess.talking:
                        continue
                    vad_ev = sess.vad.feed(pcm_chunk, ai_is_speaking=sess.ai_speaking)
                    if vad_ev.speech_active:
                        sess.last_activity_at = time.time()
                    if vad_ev.barge_in and sess.ai_speaking:
                        logger.info("Barge-in detected on %s!", client_id)
                        await rt.cancel_session_response(sess, interrupted=True)
                    if vad_ev.utterance_pcm:
                        await rt.handle_utterance(sess, pcm16=vad_ev.utterance_pcm)

                elif msg.get("text") is not None:
                    try:
                        data = json.loads(msg["text"])
                    except json.JSONDecodeError:
                        continue
                    mtype = data.get("type", "")
                    if mtype == "ping":
                        await rt.send_json(sess, {"type": "pong", "ts": time.time()})
                    elif mtype == "wake":
                        if rt.try_claim_wake(client_id):
                            sess.talking = True
                            sess.vad.reset()
                            sess.last_activity_at = time.time()
                            await rt.send_json(sess, {"type": "wake_ack", "accepted": True})
                        else:
                            await rt.send_json(sess, {"type": "wake_ack", "accepted": False})
                    elif mtype == "sleep":
                        sess.talking = False
                        sess.vad.reset()
                        await rt.cancel_session_response(sess, interrupted=False)
                        await rt.send_json(sess, {"type": "sleep", "reason": "client_request"})
                    elif mtype == "interrupt":
                        await rt.cancel_session_response(sess, interrupted=True)
                    elif mtype == "set_reply_lang":
                        lang_val = str(data.get("reply_lang", "auto")).lower()
                        if lang_val in {"auto", "zh", "ja"}:
                            sess.reply_lang = lang_val
                    elif mtype == "text_input":
                        user_text = str(data.get("text", "")).strip()
                        req_lang = str(data.get("reply_lang", sess.reply_lang)).lower()
                        if user_text:
                            sess.talking = True
                            await rt.handle_utterance(
                                sess,
                                text=user_text,
                                bypass_voiceprint=True,
                                reply_lang=req_lang,
                            )
                    elif mtype == "exec_result":
                        req_id = data.get("req_id", "")
                        fut = sess.pending_exec.pop(req_id, None)
                        if fut and not fut.done():
                            fut.set_result(data.get("result", {}))
        except WebSocketDisconnect:
            pass
        finally:
            watcher.cancel()
            await rt.cancel_session_response(sess, interrupted=False)
            rt.clients.pop(client_id, None)
            logger.info("Client disconnected: %s", client_id)

    return app


app = create_app()


def main() -> None:
    settings = load_settings()
    uvicorn.run(
        "hub.server:app",
        host=settings.hub.host,
        port=settings.hub.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
