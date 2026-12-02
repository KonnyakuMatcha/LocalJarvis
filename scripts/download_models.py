"""Download lightweight offline sherpa-onnx CPU models (~38MB total) and compile keywords.txt."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"

SILERO_VAD_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
CAMPPLUS_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
    "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
)
KWS_TAR_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/"
    "sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01.tar.bz2"
)
KWS_DIR_NAME = "sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01"


def download_file(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] Already exists: {dest.relative_to(ROOT_DIR)}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] {url} -> {dest.relative_to(ROOT_DIR)}")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    print(f"[ok] Saved {dest.relative_to(ROOT_DIR)} ({dest.stat().st_size / 1024 / 1024:.2f} MB)")


def build_keywords_file() -> None:
    tokens_path = MODELS_DIR / KWS_DIR_NAME / "tokens.txt"
    raw_path = ROOT_DIR / "config" / "keywords_raw.txt"
    out_path = ROOT_DIR / "config" / "keywords.txt"

    if not tokens_path.exists():
        print(f"[warn] {tokens_path} not found yet; skipping keywords.txt generation")
        return
    if not raw_path.exists():
        print(f"[warn] {raw_path} not found; skipping keywords.txt generation")
        return

    # Filter comments/blank lines into a clean temp file
    clean_lines = [
        line.strip()
        for line in raw_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    tmp_raw = ROOT_DIR / "config" / ".keywords_clean.tmp"
    tmp_raw.write_text("\n".join(clean_lines) + "\n", encoding="utf-8")

    try:
        cli = shutil.which("sherpa-onnx-cli") or str(Path(sys.executable).parent / "sherpa-onnx-cli")
        res = subprocess.run(
            [
                cli,
                "text2token",
                "--tokens",
                str(tokens_path),
                "--tokens-type",
                "ppinyin",
                str(tmp_raw),
                str(out_path),
            ],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0:
            print(f"[ok] Generated {out_path.relative_to(ROOT_DIR)} from {raw_path.relative_to(ROOT_DIR)}:")
            print(out_path.read_text(encoding="utf-8").strip())
        else:
            print(f"[warn] sherpa-onnx-cli text2token failed: {res.stderr.strip()}")
    finally:
        tmp_raw.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download LocalJarvis offline sherpa-onnx CPU models")
    parser.add_argument("--rebuild-keywords", action="store_true", help="Only regenerate config/keywords.txt")
    args = parser.parse_args()

    if args.rebuild_keywords:
        build_keywords_file()
        return

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    download_file(SILERO_VAD_URL, MODELS_DIR / "silero_vad.onnx")
    download_file(CAMPPLUS_URL, MODELS_DIR / "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx")

    kws_dir = MODELS_DIR / KWS_DIR_NAME
    if not kws_dir.exists():
        tar_path = MODELS_DIR / f"{KWS_DIR_NAME}.tar.bz2"
        download_file(KWS_TAR_URL, tar_path)
        print(f"[extract] {tar_path.name} ...")
        with tarfile.open(tar_path, "r:bz2") as tf:
            tf.extractall(MODELS_DIR)
        tar_path.unlink(missing_ok=True)
        print(f"[ok] Extracted {kws_dir.relative_to(ROOT_DIR)}")
    else:
        print(f"[skip] Already exists: {kws_dir.relative_to(ROOT_DIR)}")

    build_keywords_file()
    print("\nAll offline audio models ready!")


if __name__ == "__main__":
    main()
