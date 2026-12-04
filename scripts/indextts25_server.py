#!/usr/bin/env python3
"""Lightweight zero-extra-dependency HTTP API server for IndexTTS-2.5.

Works identically inside Colab's `/content/index-tts/.venv` (T4 auto FP32)
and on local Linux/Windows GPUs such as RTX PRO 6000 (auto BF16 on sm_80+).

Usage:
    PYTHONPATH=/path/to/index-tts /path/to/index-tts/.venv/bin/python \
        scripts/indextts25_server.py \
        --index-dir /content/index-tts \
        --host 127.0.0.1 --port 9885 \
        --default-spk /content/datasets/kazusa/wavs/kazusa_band_Lobby_4.wav
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


def main() -> None:
    parser = argparse.ArgumentParser(description="LocalJarvis IndexTTS-2.5 HTTP Server")
    parser.add_argument("--index-dir", default="/content/index-tts", help="Path to cloned index-tts repository")
    parser.add_argument("--model-dir", default="checkpoints", help="Checkpoint dir (relative to --index-dir or abs)")
    parser.add_argument("--cfg-path", default="checkpoints/config.yaml", help="Config YAML path")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9885)
    parser.add_argument("--default-spk", default="", help="Default speaker prompt WAV path")
    parser.add_argument("--bf16", choices=["auto", "true", "false"], default="auto")
    parser.add_argument("--ja-g2p-ratio", type=float, default=1.0, help="Kanji->Hiragana conversion ratio for JA (0.0-1.0)")
    parser.add_argument("--cuda-kernel", action="store_true", help="Enable BigVGAN custom CUDA kernel")
    args = parser.parse_args()

    index_dir = Path(args.index_dir).resolve()
    if str(index_dir) not in sys.path:
        sys.path.insert(0, str(index_dir))
    os.chdir(index_dir)

    import torch
    from indextts.infer_v2_5 import IndexTTS2

    if args.bf16 == "auto":
        use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_properties(0).major >= 8
    else:
        use_bf16 = args.bf16 == "true"

    print(
        f"[IndexTTS-2.5 Server] Loading model from {args.model_dir} "
        f"(cuda={torch.cuda.is_available()}, bf16={use_bf16})...",
        flush=True,
    )
    tts = IndexTTS2(
        cfg_path=args.cfg_path,
        model_dir=args.model_dir,
        use_bf16=use_bf16,
        use_cuda_kernel=args.cuda_kernel,
        use_deepspeed=False,
        use_qwen_emo=False,
    )
    if hasattr(tts, "ja_text_process"):
        tts.ja_text_process.g2p_ratio = max(0.0, min(1.0, args.ja_g2p_ratio))
        print(f"[IndexTTS-2.5 Server] JA G2P ratio set to {tts.ja_text_process.g2p_ratio}", flush=True)
    infer_lock = threading.Lock()
    default_spk = args.default_spk

    # Optional warmup so the first real user turn hits cached speaker conditioning
    if default_spk and Path(default_spk).exists():
        t0 = time.time()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            warm_path = tf.name
        try:
            tts.infer(
                spk_audio_prompt=default_spk,
                text="嗯，准备好了。",
                lang="ZH",
                output_path=warm_path,
                use_random=False,
                verbose=False,
                temperature=0.6,
                top_p=0.7,
                top_k=20,
                duration_factor=0.95,
            )
            print(f"[IndexTTS-2.5 Server] Warmup complete in {time.time() - t0:.2f}s", flush=True)
        finally:
            try:
                os.unlink(warm_path)
            except OSError:
                pass

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *msg_args: Any) -> None:
            print(f"[HTTP] {self.address_string()} - {fmt % msg_args}", flush=True)

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.rstrip("/") in ("", "/health"):
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model": "IndexTTS-2.5",
                        "bf16": use_bf16,
                        "default_spk": default_spk,
                    },
                )
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/tts":
                self._send_json(404, {"error": "use POST /tts"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                req = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"invalid json: {exc}"})
                return

            text = str(req.get("text", "")).strip()
            if not text:
                self._send_json(400, {"error": "text is required"})
                return

            spk = str(req.get("spk_audio_prompt") or default_spk).strip()
            if not spk or not os.path.exists(spk):
                self._send_json(400, {"error": f"spk_audio_prompt not found: {spk}"})
                return

            lang = str(req.get("lang", "ZH")).upper()
            kwargs: dict[str, Any] = {
                "spk_audio_prompt": spk,
                "text": text,
                "lang": lang,
                "use_random": bool(req.get("use_random", False)),
                "verbose": False,
                "duration_factor": float(req.get("duration_factor", 0.95)),
                "temperature": float(req.get("temperature", 0.6)),
                "top_p": float(req.get("top_p", 0.7)),
                "top_k": int(req.get("top_k", 20)),
            }
            if req.get("emo_vector"):
                kwargs["emo_vector"] = [float(x) for x in req["emo_vector"]]
                if req.get("emo_alpha") is not None:
                    kwargs["emo_alpha"] = float(req["emo_alpha"])
            elif req.get("emo_audio_prompt") and os.path.exists(str(req["emo_audio_prompt"])):
                kwargs["emo_audio_prompt"] = str(req["emo_audio_prompt"])
                kwargs["emo_alpha"] = float(req.get("emo_alpha", 0.38))

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                out_wav = tf.name
            try:
                t0 = time.time()
                with infer_lock:
                    tts.infer(output_path=out_wav, **kwargs)
                wav_bytes = Path(out_wav).read_bytes()
                print(
                    f"[TTS] lang={lang} {time.time() - t0:.2f}s ({len(wav_bytes) // 1024} KB) | {text[:36]}",
                    flush=True,
                )
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(wav_bytes)))
                self.end_headers()
                self.wfile.write(wav_bytes)
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            finally:
                try:
                    os.unlink(out_wav)
                except OSError:
                    pass

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[IndexTTS-2.5 Server] READY on http://{args.host}:{args.port}/tts", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
