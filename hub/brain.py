"""Brain module: AstrBot-style persona/memory assembly + Gemini audio-in streaming & tool calling."""

from __future__ import annotations

import base64
import datetime
import io
import json
import logging
import random
import re
import wave
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx

from hub.config import LLMConfig, PersonaConfig
from hub.memory import MemoryStore
from hub.tools import ToolRegistry

logger = logging.getLogger("localjarvis.brain")

_HEARD_RE = re.compile(r"^<heard>(.*?)</heard>\s*", re.DOTALL)
_EMOTION_RE = re.compile(r"^\[([a-zA-Z0-9_-]{1,20})\]\s*")


def pcm16_to_wav_bytes(pcm16: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16)
    return buf.getvalue()


@dataclass
class BrainEvent:
    """Events streamed from Brain to the voice gateway."""

    kind: str  # "heard" | "emotion" | "text_delta" | "tool_start" | "tool_done" | "sleep"
    value: str = ""
    meta: dict[str, Any] | None = None


class StreamTagParser:
    """Incrementally strips optional leading `<heard>...</heard>`, `[emotion]`, and trailing `[sleep]`."""

    def __init__(self, valid_emotions: list[str]) -> None:
        self.valid_emotions = set(valid_emotions)
        self._buf = ""
        self._header_parsed = False
        self.heard_text: str | None = None
        self.emotion: str = "neutral"
        self.sleep_requested: bool = False

    def feed(self, delta: str) -> list[BrainEvent]:
        events: list[BrainEvent] = []
        self._buf += delta

        if not self._header_parsed:
            # Wait briefly if buffer looks like it's still receiving `<heard>...</heard>` or `[emotion]`
            stripped = self._buf.lstrip()
            if stripped.startswith("<") and "</heard>" not in stripped and len(stripped) < 180:
                return events
            m_heard = _HEARD_RE.match(stripped)
            if m_heard:
                self.heard_text = m_heard.group(1).strip()
                if self.heard_text:
                    events.append(BrainEvent(kind="heard", value=self.heard_text))
                stripped = stripped[m_heard.end() :]

            if stripped.startswith("[") and "]" not in stripped and len(stripped) < 28:
                self._buf = stripped
                return events
            m_emo = _EMOTION_RE.match(stripped)
            if m_emo:
                tag = m_emo.group(1).lower()
                if tag == "sleep":
                    self.sleep_requested = True
                elif tag in self.valid_emotions:
                    self.emotion = tag
                    events.append(BrainEvent(kind="emotion", value=tag))
                stripped = stripped[m_emo.end() :]

            self._header_parsed = True
            self._buf = stripped

        # Hold back the tail if it might be a partial `[sleep]` tag
        if "[" in self._buf:
            idx = self._buf.rfind("[")
            tail = self._buf[idx:]
            if tail == "[sleep]":
                self.sleep_requested = True
                self._buf = self._buf[:idx]
            elif "[sleep]".startswith(tail) and len(tail) < len("[sleep]"):
                emit = self._buf[:idx]
                self._buf = tail
                if emit:
                    events.append(BrainEvent(kind="text_delta", value=emit))
                return events

        if "[sleep]" in self._buf:
            self.sleep_requested = True
            self._buf = self._buf.replace("[sleep]", "")

        if self._buf:
            events.append(BrainEvent(kind="text_delta", value=self._buf))
            self._buf = ""
        return events

    def flush(self) -> list[BrainEvent]:
        events: list[BrainEvent] = []
        if not self._header_parsed and self._buf:
            self._header_parsed = True
            stripped = self._buf.lstrip()
            m_heard = _HEARD_RE.match(stripped)
            if m_heard:
                self.heard_text = m_heard.group(1).strip()
                if self.heard_text:
                    events.append(BrainEvent(kind="heard", value=self.heard_text))
                stripped = stripped[m_heard.end() :]
            m_emo = _EMOTION_RE.match(stripped)
            if m_emo:
                tag = m_emo.group(1).lower()
                if tag in self.valid_emotions:
                    self.emotion = tag
                    events.append(BrainEvent(kind="emotion", value=tag))
                stripped = stripped[m_emo.end() :]
            self._buf = stripped

        if "[sleep]" in self._buf:
            self.sleep_requested = True
            self._buf = self._buf.replace("[sleep]", "")
        if self._buf:
            events.append(BrainEvent(kind="text_delta", value=self._buf))
            self._buf = ""
        if self.sleep_requested:
            events.append(BrainEvent(kind="sleep"))
        return events


class JarvisBrain:
    """Core LLM brain combining AstrBot persona/memory design with Gemini native audio-in streaming."""

    def __init__(
        self,
        llm_cfg: LLMConfig,
        persona_cfg: PersonaConfig,
        api_key: str,
        memory: MemoryStore,
        tools: ToolRegistry,
    ) -> None:
        self.llm_cfg = llm_cfg
        self.persona_cfg = persona_cfg
        self.api_key = api_key
        self.memory = memory
        self.tools = tools
        self._client = httpx.AsyncClient(timeout=30.0)

    def build_system_instruction(self, expect_audio_input: bool) -> str:
        emotions_str = ", ".join(f"[{e}]" for e in self.persona_cfg.emotions)
        rules = [
            self.persona_cfg.system_prompt.strip(),
            "",
            "【语音输出严格规范】",
            "1. 回复必须口语化、自然、精简（一般 1~3 句话，除非用户要求详细展开）。",
            "2. 严禁输出 Markdown 语法（如 *、#、列表符号、代码块）、链接或 Emoji。",
            f"3. 每次回复正文前必须带一个情绪标签，只能从 {emotions_str} 中选一个，例如：[happy]没问题，交给我吧！",
            "4. 若用户明确说“退下吧/拜拜/先这样/不用了”结束对话，请在说完道别语后于末尾附带 [sleep]。",
        ]
        if expect_audio_input:
            rules.append(
                "5. 本轮输入是用户的原始语音，请在最最开头先用 <heard>用户说的话</heard> 简短写出你听到的原话，紧接着输出情绪标签和回复正文。示例：<heard>现在几点了</heard>[happy]现在下午三点啦。"
            )
        return "\n".join(rules)

    def _build_dynamic_reminder(self, reply_lang: str = "auto") -> str:
        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        lines = [f"[系统提醒] 当前时间: {now_str}"]
        if reply_lang == "ja":
            lines.append(
                "[回复语言锁定: 日语] 本轮请务必全程使用地道自然的日语回复（贴合杏山和纱原作语感；称呼对方必须写「先生」严禁写「老師」，专有名词用原作日文如 カズサ/レイサ/トリニティ；正文禁止出现中文解释，情绪标签仍用英文如 [neutral]/[shy]）。"
            )
        elif reply_lang == "zh":
            lines.append(
                "[回复语言锁定: 中文] 本轮请务必使用自然清爽的中文口语回复（情绪标签仍用英文如 [neutral]/[shy]）。"
            )
        facts = self.memory.get_memories(limit=15)
        if facts:
            lines.append("已记住的长期信息: " + "；".join(f.fact for f in facts))
        pending = self.tools.get_pending_confirmation()
        if pending:
            lines.append(
                f"当前有一项待用户口头确认的高危操作：{pending.summary}。"
                "若用户明确说确认执行，请调用 confirm_pending_action(approved=true)；若取消则传 false。"
            )
        return "\n".join(lines)

    def build_contents(
        self,
        user_pcm16: bytes | None = None,
        user_text: str | None = None,
        reply_lang: str = "auto",
    ) -> list[dict[str, Any]]:
        contents: list[dict[str, Any]] = []

        # 1. AstrBot-style non-persisted Few-shot begin_dialogs (even length)
        bd = self.persona_cfg.begin_dialogs
        pair_count = len(bd) // 2
        for i in range(pair_count):
            contents.append({"role": "user", "parts": [{"text": bd[2 * i]}]})
            contents.append({"role": "model", "parts": [{"text": bd[2 * i + 1]}]})

        # 2. Short-term text-only conversation history from SQLite
        for msg in self.memory.get_recent_messages(max_turns=self.llm_cfg.max_history_turns):
            role = "model" if msg.role == "model" else "user"
            contents.append({"role": role, "parts": [{"text": msg.content}]})

        # 3. Current turn with dynamic system_reminder + audio (or text)
        parts: list[dict[str, Any]] = [{"text": self._build_dynamic_reminder(reply_lang=reply_lang)}]
        if user_pcm16:
            wav_bytes = pcm16_to_wav_bytes(user_pcm16)
            parts.append(
                {
                    "inlineData": {
                        "mimeType": "audio/wav",
                        "data": base64.b64encode(wav_bytes).decode("ascii"),
                    }
                }
            )
        elif user_text:
            parts.append({"text": user_text})
        contents.append({"role": "user", "parts": parts})
        return contents

    async def _stream_gemini_once(
        self,
        system_text: str,
        contents: list[dict[str, Any]],
        enable_tools: bool = True,
    ) -> AsyncIterator[tuple[str, Any]]:
        """Yields ('text', delta) or ('function_call', {name, args}) from Gemini SSE stream."""
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY 未配置，请在 .env 中填入你的 API Key。")

        url = f"{self.llm_cfg.api_base}/models/{self.llm_cfg.model}:streamGenerateContent?alt=sse"
        gen_cfg: dict[str, Any] = {"temperature": self.llm_cfg.temperature}
        if self.llm_cfg.thinking_level:
            gen_cfg["thinkingConfig"] = {"thinkingLevel": self.llm_cfg.thinking_level}

        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_text}]},
            "contents": contents,
            "generationConfig": gen_cfg,
        }
        if enable_tools:
            payload["tools"] = self.tools.gemini_tool_declarations()

        headers = {"Content-Type": "application/json", "X-goog-api-key": self.api_key}
        async with self._client.stream("POST", url, json=payload, headers=headers) as resp:
            if resp.status_code >= 400:
                body = (await resp.aread()).decode("utf-8", errors="replace")
                raise RuntimeError(f"Gemini HTTP {resp.status_code}: {body[:400]}")
            async for raw_line in resp.aiter_lines():
                line = raw_line.strip()
                if not line.startswith("data: "):
                    continue
                obj = json.loads(line[6:])
                for cand in obj.get("candidates", []):
                    for part in cand.get("content", {}).get("parts", []):
                        if "text" in part and part["text"]:
                            yield ("text", part["text"])
                        if "functionCall" in part:
                            yield ("function_call", part["functionCall"])

    async def respond_stream(
        self,
        user_pcm16: bytes | None = None,
        user_text: str | None = None,
        active_client_id: str = "",
        strict_voiceprint_passed: bool = True,
        reply_lang: str = "auto",
    ) -> AsyncIterator[BrainEvent]:
        """Stream response events, seamlessly executing tool calls mid-turn with spoken transitions."""
        expect_audio = bool(user_pcm16)
        system_text = self.build_system_instruction(expect_audio_input=expect_audio)
        contents = self.build_contents(user_pcm16=user_pcm16, user_text=user_text, reply_lang=reply_lang)
        parser = StreamTagParser(self.persona_cfg.emotions)

        tool_calls: list[dict[str, Any]] = []
        raw_text_acc: list[str] = []

        async for kind, data in self._stream_gemini_once(system_text, contents, enable_tools=True):
            if kind == "text":
                raw_text_acc.append(data)
                for ev in parser.feed(data):
                    yield ev
            elif kind == "function_call":
                tool_calls.append(data)

        for ev in parser.flush():
            yield ev

        # If the model requested device/agent tool execution, emit fast spoken transition then run tools
        if tool_calls:
            if not "".join(raw_text_acc).strip():
                filler = (
                    "うん、わかった。今すぐ確認してくるから、少し待っててね。"
                    if reply_lang == "ja"
                    else random.choice(self.persona_cfg.tool_transition_phrases)
                )
                yield BrainEvent(kind="emotion", value="thinking")
                yield BrainEvent(kind="text_delta", value=filler)

            model_parts: list[dict[str, Any]] = []
            if raw_text_acc:
                model_parts.append({"text": "".join(raw_text_acc)})
            for fc in tool_calls:
                model_parts.append({"functionCall": fc})
            contents.append({"role": "model", "parts": model_parts})

            response_parts: list[dict[str, Any]] = []
            for fc in tool_calls:
                tname = fc.get("name", "")
                targs = fc.get("args", {}) or {}
                yield BrainEvent(kind="tool_start", value=tname, meta=targs)
                result = await self.tools.execute(
                    name=tname,
                    args=targs,
                    active_client_id=active_client_id,
                    strict_voiceprint_passed=strict_voiceprint_passed,
                )
                yield BrainEvent(kind="tool_done", value=tname, meta=result)
                response_parts.append({"functionResponse": {"name": tname, "response": result}})

            contents.append({"role": "user", "parts": response_parts})

            # Follow-up pass: report tool results in persona voice (no <heard> needed now)
            followup_sys = self.build_system_instruction(expect_audio_input=False)
            parser2 = StreamTagParser(self.persona_cfg.emotions)
            async for kind, data in self._stream_gemini_once(followup_sys, contents, enable_tools=False):
                if kind == "text":
                    for ev in parser2.feed(data):
                        yield ev
            for ev in parser2.flush():
                yield ev

    async def distill_long_term_memory(self) -> None:
        """Background task: distill 0-2 durable facts from recent conversation into SQLite."""
        if not self.api_key:
            return
        recent = self.memory.get_recent_messages(max_turns=6)
        if len(recent) < 4:
            return
        dialogue = "\n".join(f"{'用户' if m.role == 'user' else '管家'}: {m.content}" for m in recent)
        existing = "\n".join(f"- {f.fact}" for f in self.memory.get_memories(limit=20))
        prompt = (
            "从下面最近的对话中提炼0到2条值得长期记住的用户事实（如偏好、常用设备别名、习惯），"
            "不要重复已有记忆。每条一行，不超过25字；如果没有新事实，只回复 NONE。\n\n"
            f"已有记忆:\n{existing or '无'}\n\n最近对话:\n{dialogue}"
        )
        url = f"{self.llm_cfg.api_base}/models/{self.llm_cfg.model}:generateContent"
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "thinkingConfig": {"thinkingLevel": "MINIMAL"}},
        }
        headers = {"Content-Type": "application/json", "X-goog-api-key": self.api_key}
        try:
            resp = await self._client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            obj = resp.json()
            text = obj["candidates"][0]["content"]["parts"][0]["text"].strip()
            if text.upper() == "NONE":
                return
            for line in text.splitlines():
                fact = line.lstrip("-•*0123456789. ").strip()
                if fact and fact.upper() != "NONE" and len(fact) <= 60:
                    self.memory.add_memory(fact)
                    logger.info("Distilled new long-term memory: %s", fact)
        except Exception as exc:
            logger.debug("Long-term memory distillation skipped: %s", exc)

    async def aclose(self) -> None:
        await self._client.aclose()
