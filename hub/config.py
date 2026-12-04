"""Configuration loader for LocalJarvis Hub and Client."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent


class HubConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8765
    wake_lock_ms: int = 500
    talking_timeout_sec: int = 40
    auth_token: str = ""


class LLMConfig(BaseModel):
    provider: str = "gemini"
    model: str = "gemini-3.5-flash-lite"
    api_base: str = "https://generativelanguage.googleapis.com/v1beta"
    thinking_level: str = "MINIMAL"
    temperature: float = 0.7
    max_history_turns: int = 12
    memory_distill_interval: int = 6


class EmotionRefConfig(BaseModel):
    ref_audio_path: str = ""
    prompt_text: str = ""
    prompt_lang: str = "ja"
    aux_ref_audio_paths: list[str] = Field(default_factory=list)
    emo_alpha: float = 0.0
    emo_vector: list[float] = Field(default_factory=list)


class TTSConfig(BaseModel):
    provider: str = "edge"  # "edge" | "http_clone"
    edge_voice: str = "zh-CN-XiaoyiNeural"
    edge_rate: str = "+5%"
    clone_url: str = ""  # e.g., http://127.0.0.1:9885/tts (IndexTTS-2.5) or :9880/tts (GPT-SoVITS)
    clone_engine: str = "generic"  # "generic" | "indextts" | "gpt_sovits" | "cosyvoice" | "openai"
    clone_timeout_sec: float = 25.0
    clone_extra: dict[str, Any] = Field(default_factory=dict)
    emotion_refs: dict[str, EmotionRefConfig] = Field(default_factory=dict)
    fallback_to_edge: bool = True
    min_sentence_chars: int = 6


class AudioGateConfig(BaseModel):
    sample_rate: int = 16000
    vad_model_path: str = "models/silero_vad.onnx"
    vad_threshold: float = 0.5
    min_silence_sec: float = 0.7
    short_utterance_silence_sec: float = 1.0
    min_speech_sec: float = 0.25
    barge_in_ms: int = 350
    pre_roll_ms: int = 300
    voiceprint_enabled: bool = True
    voiceprint_model_path: str = "models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
    voiceprint_file: str = "data/owner_voiceprint.npy"
    voiceprint_threshold: float = 0.52
    voiceprint_strict_threshold: float = 0.60
    short_reply_trust_sec: float = 12.0


class ClientConfig(BaseModel):
    client_id: str = "mac-main"
    hub_ws_url: str = "ws://127.0.0.1:8765/ws/client"
    audio_backend: str = "auto"  # "auto" | "macos_aec" | "sounddevice"
    kws_model_dir: str = "models/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01"
    kws_keywords_file: str = "config/keywords.txt"
    kws_threshold: float = 0.25
    kws_score: float = 1.5
    hotkey_enabled: bool = True
    oneshot_wait_ms: int = 450


class Settings(BaseModel):
    hub: HubConfig = Field(default_factory=HubConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    audio_gate: AudioGateConfig = Field(default_factory=AudioGateConfig)
    client: ClientConfig = Field(default_factory=ClientConfig)
    data_dir: str = "data"
    gemini_api_key: str = ""


class PersonaConfig(BaseModel):
    name: str = "小管家"
    system_prompt: str = (
        "你是用户的个人智能语音管家，性格聪明、温柔又略带一点俏皮。"
        "你通过语音和用户实时交流，回复必须极简口语化，每次尽量控制在1到3句话内。"
        "严禁输出任何Markdown格式、星号、编号列表、代码块或表情符号，只输出适合朗读的自然纯文本。"
    )
    begin_dialogs: list[str] = Field(default_factory=list)
    emotions: list[str] = Field(
        default_factory=lambda: ["neutral", "happy", "angry", "shy", "thinking", "surprised"]
    )
    tool_transition_phrases: list[str] = Field(
        default_factory=lambda: [
            "好嘞，我这就帮你查一下，稍等几秒。",
            "收到，我去帮你看一眼，马上回来。",
            "嗯嗯，正在帮你处理，请稍等一下。",
        ]
    )


class SSHHostConfig(BaseModel):
    host: str
    port: int = 22
    username: str = "root"
    key_path: str = ""
    description: str = ""
    allowed_readonly_prefixes: list[str] = Field(
        default_factory=lambda: [
            "nvidia-smi",
            "uptime",
            "free",
            "df",
            "docker ps",
            "docker logs --tail",
            "systemctl status",
            "uname",
            "ls",
        ]
    )
    allowed_privileged_prefixes: list[str] = Field(
        default_factory=lambda: [
            "docker restart",
            "systemctl restart",
        ]
    )


class DevicesConfig(BaseModel):
    ssh_hosts: dict[str, SSHHostConfig] = Field(default_factory=dict)
    webhooks: dict[str, str] = Field(default_factory=dict)
    allowed_local_apps: list[str] = Field(
        default_factory=lambda: ["Safari", "Google Chrome", "Visual Studio Code", "Terminal", "Music"]
    )


def _load_yaml_with_fallback(primary: Path, fallback: Path) -> dict[str, Any]:
    target = primary if primary.exists() else fallback
    if not target.exists():
        return {}
    with target.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return {k: v for k, v in data.items() if v is not None}


def resolve_path(rel_or_abs: str) -> Path:
    p = Path(rel_or_abs).expanduser()
    return p if p.is_absolute() else (ROOT_DIR / p)


def load_settings() -> Settings:
    load_dotenv(ROOT_DIR / ".env")
    raw = _load_yaml_with_fallback(
        ROOT_DIR / "config" / "settings.yaml",
        ROOT_DIR / "config" / "settings.example.yaml",
    )
    settings = Settings(**raw)
    if os.environ.get("GEMINI_API_KEY"):
        settings.gemini_api_key = os.environ["GEMINI_API_KEY"]
    if os.environ.get("JARVIS_AUTH_TOKEN"):
        settings.hub.auth_token = os.environ["JARVIS_AUTH_TOKEN"]
    if os.environ.get("JARVIS_HUB_WS_URL"):
        settings.client.hub_ws_url = os.environ["JARVIS_HUB_WS_URL"]
    return settings


def load_persona() -> PersonaConfig:
    raw = _load_yaml_with_fallback(
        ROOT_DIR / "config" / "persona.yaml",
        ROOT_DIR / "config" / "persona.example.yaml",
    )
    return PersonaConfig(**raw)


def load_devices() -> DevicesConfig:
    raw = _load_yaml_with_fallback(
        ROOT_DIR / "config" / "devices.yaml",
        ROOT_DIR / "config" / "devices.example.yaml",
    )
    return DevicesConfig(**raw)
