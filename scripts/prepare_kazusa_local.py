"""Prepare Kazusa clean voice dataset locally on Mac/PC (no ffmpeg needed, uses miniaudio) -> data/kazusa_dataset.tar.gz.

Use this if Colab's datacenter IP receives HTTP 403 from WikiTide:
  1. Run: .venv/bin/python scripts/prepare_kazusa_local.py
  2. Upload data/kazusa_dataset.tar.gz to Colab `/content/` (or Google Drive root)
  3. Re-run Cell 4 of notebooks/gptsovits_v4_colab.ipynb
"""

from __future__ import annotations

import concurrent.futures
import html as html_lib
import json
import re
import shutil
import tarfile
import urllib.parse
import urllib.request
import wave
from pathlib import Path

import miniaudio
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
WORK_DIR = ROOT_DIR / "data" / "kazusa_build"
DATASET_DIR = WORK_DIR / "datasets" / "kazusa"
WAV_DIR = DATASET_DIR / "wavs"
REFS_DIR = WORK_DIR / "refs"
OUT_TAR = ROOT_DIR / "data" / "kazusa_dataset.tar.gz"

WIKI_UA = "LocalJarvis/0.1 (https://github.com/KonnyakuMatcha/LocalJarvis)"
SKIP_PATTERNS = (
    "Battle_Damage",
    "Battle_Shout",
    "Battle_Retire",
    "Battle_TSA",
    "Battle_In",
    "Battle_Move",
    "Battle_Buffed",
    "Battle_Defense",
    "Battle_Recovery",
    "Battle_Victory",
    "ExSkill",
    "CommonSkill",
    "Tactic_Defeat",
    "Formation_In",
    "Formation_Select",
    "Title",
)


def fetch_wiki_api_html(page_title: str) -> str:
    q = urllib.parse.urlencode({"action": "parse", "page": page_title, "prop": "text", "format": "json"})
    url = f"https://bluearchive.wiki/w/api.php?{q}"
    req = urllib.request.Request(url, headers={"User-Agent": WIKI_UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=25) as r:
        data = json.loads(r.read().decode("utf-8"))
    return data["parse"]["text"]["*"]


def parse_wiki_audio(page_title: str, prefix: str) -> list[tuple[str, str, str]]:
    doc = fetch_wiki_api_html(page_title)
    rows = re.findall(r"<tr[^>]*>.*?</tr>", doc, re.S)
    items: list[tuple[str, str, str]] = []
    for r in rows:
        if "<audio" not in r:
            continue
        m_src = re.search(r'<source[^>]+src="([^"]+\.ogg)"', r)
        if not m_src:
            continue
        ogg_url = m_src.group(1)
        if ogg_url.startswith("//"):
            ogg_url = "https:" + ogg_url
        tds = re.findall(r"<td[^>]*>(.*?)</td>", r, re.S)
        if len(tds) < 3:
            continue
        raw_name = re.sub(r"<[^>]+>", "", tds[0]).strip()
        safe_name = re.sub(r"[^a-zA-Z0-9_\-]+", "_", raw_name)
        m_ja = re.search(r'<td[^>]*lang="ja"[^>]*>(.*?)</td>', r, re.S)
        if not m_ja:
            continue
        ja = re.sub(r"<br\s*/?>", " ", m_ja.group(1))
        ja = re.sub(r"<[^>]+>", "", ja)
        ja = html_lib.unescape(ja)
        ja = re.sub(r"\s+", " ", ja).strip()
        m_dur = re.search(r'data-durationhint="(\d+)"', r)
        dur_hint = int(m_dur.group(1)) if m_dur else 0
        if not ja or len(ja) < 6:
            continue
        if any(p.lower() in safe_name.lower() for p in SKIP_PATTERNS):
            continue
        if dur_hint and (dur_hint < 2 or dur_hint > 15):
            continue
        items.append((f"{prefix}_{safe_name}", ogg_url, ja))
    return items


def download_and_decode(item: tuple[str, str, str]) -> tuple[str, Path, float, str] | None:
    clip_id, ogg_url, ja_text = item
    wav_path = WAV_DIR / f"{clip_id}.wav"
    if not wav_path.exists():
        req = urllib.request.Request(ogg_url, headers={"User-Agent": WIKI_UA})
        with urllib.request.urlopen(req, timeout=25) as r:
            ogg_bytes = r.read()
        decoded = miniaudio.decode(
            ogg_bytes,
            output_format=miniaudio.SampleFormat.SIGNED16,
            nchannels=1,
            sample_rate=44100,
        )
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(44100)
            wf.writeframes(bytes(decoded.samples))
    with wave.open(str(wav_path), "rb") as wf:
        dur = wf.getnframes() / float(wf.getframerate())
    if dur < 1.8 or dur > 14.5:
        return None
    return (clip_id, wav_path, dur, ja_text)


def main() -> None:
    WAV_DIR.mkdir(parents=True, exist_ok=True)
    REFS_DIR.mkdir(parents=True, exist_ok=True)

    print("Fetching Kazusa (Normal + Band) audio metadata via MediaWiki API...")
    all_items = parse_wiki_audio("Kazusa/audio", "kazusa") + parse_wiki_audio("Kazusa_(Band)/audio", "kazusa_band")
    print(f"Found {len(all_items)} clean lines. Downloading & decoding to 44.1kHz WAV...")

    records: list[tuple[str, Path, float, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(download_and_decode, all_items):
            if res is not None:
                records.append(res)

    list_path = DATASET_DIR / "kazusa.list"
    with list_path.open("w", encoding="utf-8") as f:
        for _, wav_path, _, ja_text in records:
            f.write(f"/content/datasets/kazusa/wavs/{wav_path.name}|kazusa|JA|{ja_text}\n")

    def pick_ref(preferred_ids: list[str], fallback_idx: int) -> tuple[str, Path, float, str]:
        by_id = {r[0].lower(): r for r in records}
        for pid in preferred_ids:
            if pid.lower() in by_id:
                return by_id[pid.lower()]
        candidates = [r for r in records if 3.5 <= r[2] <= 8.5]
        return candidates[min(fallback_idx, len(candidates) - 1)]

    emotion_picks = {
        "neutral": pick_ref(["kazusa_LogIn_1", "kazusa_EventLogin_Season_End", "kazusa_band_Lobby_4"], 0),
        "happy": pick_ref(["kazusa_band_EventLogin_1", "kazusa_band_Minigame_2", "kazusa_band_Minigame_Awesome"], 1),
        "shy": pick_ref(["kazusa_MemorialLobby_2", "kazusa_band_Lobby_2", "kazusa_MemorialLobby_4"], 2),
        "angry": pick_ref(["kazusa_band_EventLobby_4", "kazusa_EventLobby_4", "kazusa_band_EventLobby_3"], 3),
    }

    emotion_refs: dict[str, dict[str, str]] = {}
    for emo, rec in emotion_picks.items():
        dst = REFS_DIR / f"{emo}.wav"
        shutil.copy2(rec[1], dst)
        emotion_refs[emo] = {
            "ref_audio_path": f"/content/refs/{emo}.wav",
            "prompt_text": rec[3],
            "prompt_lang": "ja",
        }
        print(f"  [ref:{emo:7s}] ({rec[2]:.1f}s) {rec[0]}")

    (REFS_DIR / "emotion_refs.yaml").write_text(
        yaml.safe_dump({"emotion_refs": emotion_refs}, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    with tarfile.open(OUT_TAR, "w:gz") as tf:
        tf.add(DATASET_DIR, arcname="datasets/kazusa")
        tf.add(REFS_DIR, arcname="refs")

    total_min = sum(r[2] for r in records) / 60.0
    print(f"\nDone! {len(records)} clips (~{total_min:.2f} min)")
    print(f"Bundle saved to: {OUT_TAR} ({OUT_TAR.stat().st_size / 1024 / 1024:.1f} MB)")
    print("Upload this file to Colab `/content/kazusa_dataset.tar.gz` and re-run Cell 4.")


if __name__ == "__main__":
    main()
