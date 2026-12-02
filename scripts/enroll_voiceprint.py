"""Interactive owner voiceprint enrollment CLI using 3D-Speaker CAMPPlus ONNX."""

from __future__ import annotations

import sys
import time

import numpy as np
import sounddevice as sd

from hub.audio_gate import VoiceprintGate
from hub.config import load_settings, resolve_path

SAMPLE_RATE = 16000
PROMPTS = [
    "智能管家，你好呀，帮我看看现在几点了。",
    "你好管家，帮我检查一下二号服务器的显卡占用。",
    "智能管家，今天天气不错，给我讲个简短的笑话吧。",
    "确认执行，请帮我重启那个测试容器。",
]


def record_clip(seconds: float = 3.5) -> bytes:
    print(f"  🎙️  正在录音 ({seconds:.1f} 秒)...", flush=True)
    audio = sd.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="int16")
    sd.wait()
    rms = float(np.sqrt(np.mean((audio.astype(np.float32) / 32768.0) ** 2)))
    print(f"  ✅ 录音完成 (平均音量 RMS={rms:.4f})")
    return audio.tobytes()


def main() -> None:
    settings = load_settings()
    gate = VoiceprintGate(settings.audio_gate)
    if gate._extractor is None:
        model_p = resolve_path(settings.audio_gate.voiceprint_model_path)
        print(f"[错误] 未找到声纹模型: {model_p}")
        print("请先运行: uv run python scripts/download_models.py")
        sys.exit(1)

    print("=== LocalJarvis 主人声纹录入工具 ===")
    print("将依次录制 4 句自然说话（建议在你平时最常用的坐姿和距离下朗读，也可重复运行叠加不同麦克风）。\n")

    embeddings: list[np.ndarray] = []
    for idx, sentence in enumerate(PROMPTS, start=1):
        input(f"[{idx}/{len(PROMPTS)}] 按回车开始录音，然后自然朗读：「{sentence}」")
        time.sleep(0.2)
        pcm = record_clip(3.5)
        emb = gate.extract_embedding(pcm, SAMPLE_RATE)
        if emb is None:
            print("  ⚠️  未提取到有效声纹（声音太短或麦克风静音），请重试。")
            continue
        embeddings.append(emb)

    if len(embeddings) < 2:
        print("[失败] 有效录音少于 2 条，未保存。")
        sys.exit(1)

    # Quality check: pairwise cosine similarity
    sims = []
    for i in range(len(embeddings)):
        for j in range(i + 1, len(embeddings)):
            sims.append(float(embeddings[i] @ embeddings[j]))
    avg_sim = sum(sims) / len(sims)
    out_path = gate.save_templates(embeddings)
    print(f"\n🎉 声纹录入成功！已保存 {len(embeddings)} 条声纹模板至: {out_path}")
    print(f"   样本内部一致性平均相似度: {avg_sim:.3f} (通常 > 0.65 表示麦克风环境非常清晰)")


if __name__ == "__main__":
    main()
