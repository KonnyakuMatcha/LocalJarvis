"""Automated unit & integration tests for LocalJarvis v0.1 Hub."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from hub.audio_gate import StreamingVAD
from hub.brain import StreamTagParser
from hub.config import AudioGateConfig, DevicesConfig, EmotionRefConfig, SSHHostConfig, TTSConfig
from hub.memory import MemoryStore
from hub.server import HubRuntime, create_app
from hub.tools import ToolRegistry
from hub.tts import EdgeTTSProvider, HttpCloneTTSProvider, SentenceSplitter, TTSProvider, TTSTaskManager


def test_memory_store_and_interruption_truncation(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory.db")
    u_id = store.add_message("user", "帮我查一下二号服务器")
    m_id = store.add_message("model", "好嘞，我这就帮你查一下，二号机目前显存占用正常，温度六十度。")
    assert u_id > 0 and m_id > 0

    # Simulate user barge-in after only the first clause was spoken
    store.mark_message_interrupted(m_id, "好嘞，我这就帮你查一下")
    msgs = store.get_recent_messages()
    assert len(msgs) == 2
    assert msgs[1].interrupted is True
    assert "被用户打断" in msgs[1].content
    assert "温度六十度" not in msgs[1].content

    assert store.add_memory("用户主力算力机是 RTX PRO 6000") is True
    assert len(store.get_memories()) == 1
    store.close()


def test_stream_tag_parser_across_fragmented_chunks() -> None:
    parser = StreamTagParser(["neutral", "happy", "shy", "thinking"])
    # Simulate adversarial tiny SSE chunks splitting <heard>, [shy], and [sleep]
    chunks = ["<he", "ard>今天真", "累啊</he", "ard>[sh", "y]辛苦", "啦，早点", "休息哦[sl", "eep]"]
    events = []
    for c in chunks:
        events.extend(parser.feed(c))
    events.extend(parser.flush())

    heard = [e.value for e in events if e.kind == "heard"]
    emotions = [e.value for e in events if e.kind == "emotion"]
    text = "".join(e.value for e in events if e.kind == "text_delta")
    sleeps = [e for e in events if e.kind == "sleep"]

    assert heard == ["今天真累啊"]
    assert emotions == ["shy"]
    assert text == "辛苦啦，早点休息哦"
    assert len(sleeps) == 1


def test_sentence_splitter_streaming() -> None:
    splitter = SentenceSplitter(min_chars=5)
    out = []
    for ch in ["嗯，", "好嘞，我这就去查一下。", "二号机显存很充足，", "完全没问题！"]:
        out.extend(splitter.feed(ch))
    tail = splitter.flush()
    if tail:
        out.append(tail)
    assert len(out) >= 2
    assert "".join(out) == "嗯，好嘞，我这就去查一下。二号机显存很充足，完全没问题！"


class _DelayedFakeTTS(TTSProvider):
    name = "fake"

    def __init__(self, delays: dict[str, float]) -> None:
        self.delays = delays

    async def synthesize_pcm16(self, text: str, emotion: str = "neutral", lang: str | None = None) -> bytes:
        await asyncio.sleep(self.delays.get(text, 0.01))
        return text.encode("utf-8")


@pytest.mark.asyncio
async def test_tts_task_manager_strict_ordering_and_cancel() -> None:
    # Sentence 0 takes LONGER than sentence 1, yet output MUST preserve 0 -> 1 order
    tts = _DelayedFakeTTS({"第一句比较慢": 0.12, "第二句很快": 0.01})
    mgr = TTSTaskManager(tts)
    mgr.enqueue("第一句比较慢", "happy")
    mgr.enqueue("第二句很快", "happy")
    mgr.finish()

    results = [item async for item in mgr.iter_ordered()]
    assert [r.seq for r in results] == [0, 1]
    assert [r.text for r in results] == ["第一句比较慢", "第二句很快"]

    # Test barge-in cancellation
    slow_tts = _DelayedFakeTTS({"慢句": 5.0})
    mgr2 = TTSTaskManager(slow_tts)
    mgr2.enqueue("慢句", "neutral")
    mgr2.finish()
    mgr2.cancel()
    cancelled_res = [item async for item in mgr2.iter_ordered()]
    assert cancelled_res == []


@pytest.mark.asyncio
async def test_edge_tts_provider_real_pcm_output() -> None:
    provider = EdgeTTSProvider(voice="zh-CN-XiaoyiNeural")
    pcm = await provider.synthesize_pcm16("[happy]你好，智能管家测试正常！")
    # Should produce valid 16kHz Int16 PCM bytes (at least ~0.5s = 16000 bytes)
    assert len(pcm) > 10000
    assert len(pcm) % 2 == 0


@pytest.mark.asyncio
async def test_tool_registry_security_tiers() -> None:
    devices = DevicesConfig(
        ssh_hosts={
            "gpu-node": SSHHostConfig(
                host="10.144.144.10",
                username="root",
                allowed_readonly_prefixes=["nvidia-smi", "uptime"],
                allowed_privileged_prefixes=["docker restart"],
            )
        }
    )
    registry = ToolRegistry(devices_cfg=devices)

    # L1 built-in tools succeed
    t_res = await registry.execute("get_current_time", {})
    assert t_res["ok"] is True

    # Injection attempt MUST be blocked
    inj = await registry.execute("ssh_readonly", {"host_alias": "gpu-node", "command": "uptime; rm -rf /"})
    assert inj["ok"] is False
    assert "危险符号" in inj["error"]

    # Non-whitelisted command blocked
    bad = await registry.execute("ssh_readonly", {"host_alias": "gpu-node", "command": "cat /etc/shadow"})
    assert bad["ok"] is False

    # L3 privileged action stages confirmation instead of running immediately
    staged = await registry.execute(
        "ssh_privileged", {"host_alias": "gpu-node", "command": "docker restart cosyvoice"}
    )
    assert staged["ok"] is True
    assert staged["status"] == "PENDING_CONFIRMATION"
    assert registry.get_pending_confirmation() is not None

    # Confirming without strict voiceprint MUST be rejected
    denied = await registry.execute("confirm_pending_action", {"approved": True}, strict_voiceprint_passed=False)
    assert denied["ok"] is False
    assert "声纹" in denied["error"]

    # Cancelling clears pending confirmation cleanly
    cancelled = await registry.execute("confirm_pending_action", {"approved": False}, strict_voiceprint_passed=True)
    assert cancelled["ok"] is True
    assert cancelled["status"] == "CANCELLED"
    assert registry.get_pending_confirmation() is None


def test_rms_fallback_vad_barge_in_and_utterance() -> None:
    cfg = AudioGateConfig(
        vad_model_path="models/nonexistent.onnx",
        barge_in_ms=200,
        min_silence_sec=0.3,
        short_utterance_silence_sec=0.35,
    )
    vad = StreamingVAD(cfg)
    assert vad.backend_name == "rms_fallback"

    # Generate 400ms of 440Hz tone (loud voice) + 450ms silence
    t = np.linspace(0, 0.4, int(16000 * 0.4), endpoint=False)
    voice_pcm = (np.sin(2 * np.pi * 440 * t) * 0.3 * 32767).astype(np.int16).tobytes()
    silence_pcm = bytes(int(16000 * 0.45) * 2)

    barge_in_seen = False
    chunk = 640  # 20ms
    for i in range(0, len(voice_pcm), chunk):
        ev = vad.feed(voice_pcm[i : i + chunk], ai_is_speaking=True)
        if ev.barge_in:
            barge_in_seen = True
    assert barge_in_seen is True

    utterance = None
    for i in range(0, len(silence_pcm), chunk):
        ev = vad.feed(silence_pcm[i : i + chunk], ai_is_speaking=False)
        if ev.utterance_pcm:
            utterance = ev.utterance_pcm
    assert utterance is not None and len(utterance) >= len(voice_pcm)


def test_ws_end_to_end_turn_with_emotion_and_tts(tmp_path: Path) -> None:
    from hub.brain import BrainEvent

    rt = HubRuntime()
    rt.memory = MemoryStore(tmp_path / "e2e.db")
    rt.tts_provider = _DelayedFakeTTS({"测试回复正常！": 0.01})

    async def _fake_respond_stream(**kwargs: Any):
        yield BrainEvent(kind="emotion", value="happy")
        yield BrainEvent(kind="text_delta", value="测试回复正常！")
        yield BrainEvent(kind="sleep")

    rt.brain.respond_stream = _fake_respond_stream  # type: ignore[method-assign]
    app = create_app(rt)
    client = TestClient(app)

    with client.websocket_connect("/ws/client/mac-e2e") as ws:
        assert ws.receive_json()["type"] == "hello"
        ws.send_json({"type": "text_input", "text": "测试一下"})

        seen_types: list[str] = []
        seen_audio = bytearray()
        for _ in range(15):
            msg = ws.receive()
            if msg.get("bytes") is not None:
                seen_audio.extend(msg["bytes"])
            elif msg.get("text") is not None:
                import json

                data = json.loads(msg["text"])
                seen_types.append(data["type"])
                if data["type"] == "sleep":
                    break

        assert "emotion" in seen_types
        assert "subtitle" in seen_types
        assert "turn_done" in seen_types
        assert "sleep" in seen_types
        assert len(seen_audio) > 0

    msgs = rt.memory.get_recent_messages()
    assert len(msgs) == 2
    assert msgs[0].content == "测试一下"
    assert msgs[1].content == "测试回复正常！"


def test_fastapi_health_status_and_ws_wake_lock(tmp_path: Path) -> None:
    rt = HubRuntime()
    rt.memory = MemoryStore(tmp_path / "test.db")
    app = create_app(rt)
    client = TestClient(app)

    assert client.get("/health").json()["status"] == "ok"
    home = client.get("/")
    assert home.status_code == 200 and "LocalJarvis" in home.text
    st = client.get("/api/status").json()
    assert "persona" in st and "vad_backend" in st and "api_key_configured" in st
    hist = client.get("/api/history").json()
    assert hist["messages"] == []
    tts_h = client.get("/api/tts/health").json()
    assert "provider" in tts_h and "clone_online" in tts_h

    # Multi-device wake-up deduplication lock (500ms)
    with client.websocket_connect("/ws/client/mac-a") as ws_a, client.websocket_connect("/ws/client/mac-b") as ws_b:
        hello_a = ws_a.receive_json()
        hello_b = ws_b.receive_json()
        assert hello_a["type"] == "hello" and hello_b["type"] == "hello"

        ws_a.send_json({"type": "wake"})
        ack_a = ws_a.receive_json()
        assert ack_a == {"type": "wake_ack", "accepted": True}

        ws_b.send_json({"type": "wake"})
        ack_b = ws_b.receive_json()
        assert ack_b == {"type": "wake_ack", "accepted": False}

        ws_a.send_json({"type": "ping"})
        assert ws_a.receive_json()["type"] == "pong"


def test_gpt_sovits_emotion_reference_routing() -> None:
    cfg = TTSConfig(
        provider="http_clone",
        clone_url="http://127.0.0.1:9880/tts",
        clone_engine="gpt_sovits",
        clone_extra={"text_lang": "zh", "top_k": 5},
        emotion_refs={
            "neutral": EmotionRefConfig(
                ref_audio_path="/content/refs/neutral.wav",
                prompt_text="おはようございます",
                prompt_lang="ja",
            ),
            "shy": EmotionRefConfig(
                ref_audio_path="/content/refs/shy.wav",
                prompt_text="べ、別に…",
                prompt_lang="ja",
                aux_ref_audio_paths=["/content/refs/shy_aux.wav"],
            ),
        },
    )
    provider = HttpCloneTTSProvider(cfg)

    p_shy = provider._build_payload("才不是特意帮你查的！", "shy")
    assert p_shy["ref_audio_path"] == "/content/refs/shy.wav"
    assert p_shy["prompt_lang"] == "ja"
    assert p_shy["aux_ref_audio_paths"] == ["/content/refs/shy_aux.wav"]
    assert p_shy["text_lang"] == "zh"

    # Unknown emotion falls back cleanly to neutral
    p_fallback = provider._build_payload("正在检查服务器", "thinking")
    assert p_fallback["ref_audio_path"] == "/content/refs/neutral.wav"
    assert p_fallback["prompt_text"] == "おはようございます"


def test_indextts_payload_recipe_a_and_auto_lang() -> None:
    cfg = TTSConfig(
        provider="http_clone",
        clone_url="http://127.0.0.1:9885/tts",
        clone_engine="indextts",
        clone_extra={
            "lang": "auto",
            "spk_audio_prompt": "/content/datasets/kazusa/wavs/kazusa_band_Lobby_4.wav",
            "temperature": 0.6,
            "top_p": 0.7,
            "top_k": 20,
            "duration_factor": 0.95,
        },
        emotion_refs={
            "happy": EmotionRefConfig(
                ref_audio_path="/content/datasets/kazusa/wavs/kazusa_band_EventLogin_1.wav",
                emo_alpha=0.38,
            ),
            "angry": EmotionRefConfig(
                emo_vector=[0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5],
                emo_alpha=0.8,
            ),
        },
    )
    provider = HttpCloneTTSProvider(cfg)

    # Neutral keeps pure Recipe A (no emo_audio_prompt or emo_vector distortion)
    p_zh = provider._build_payload("嗯，我知道了，马上帮你查。", "neutral")
    assert p_zh["lang"] == "ZH"
    assert p_zh["spk_audio_prompt"].endswith("kazusa_band_Lobby_4.wav")
    assert p_zh["temperature"] == 0.6
    assert p_zh["duration_factor"] == 0.95
    assert "emo_audio_prompt" not in p_zh and "emo_vector" not in p_zh

    # Japanese auto-detected via kana
    p_ja = provider._build_payload("わかった、今すぐ確認してくるね。", "neutral")
    assert p_ja["lang"] == "JA"

    # Subtle emotion reference tinting
    p_happy = provider._build_payload("太好了，服务都正常。", "happy")
    assert p_happy["emo_audio_prompt"].endswith("kazusa_band_EventLogin_1.wav")
    assert p_happy["emo_alpha"] == 0.38

    # Vector emotion tinting
    p_angry = provider._build_payload("快去休息！", "angry")
    assert p_angry["emo_vector"] == [0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5]
    assert p_angry["emo_alpha"] == 0.8

    # Explicit lang override wins even on pure-Kanji text, and normalizes Sino-Japanese terms
    p_forced_ja = provider._build_payload("老師、大丈夫？和紗だよ。", "neutral", lang_override="ja")
    assert p_forced_ja["lang"] == "JA"
    assert "先生" in p_forced_ja["text"] and "老師" not in p_forced_ja["text"]
    assert "カズサ" in p_forced_ja["text"]
