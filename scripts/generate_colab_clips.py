#!/usr/bin/env python3
"""Pause-and-resume Google Colab T4 (15GB VRAM safe) full-anime clip generator.

Dual-Engine Architecture:
1. Dialogue scenes with a clear front / 3-4 face:
   - Synthesizes expressive edge-tts voice audio (with retry + fallback voice + gTTS fallback).
   - Animates natural lip-sync, eye blinks, and subtle head motion via SadTalker (or LivePortrait hook).
   - Automatically falls back to subtle LTX-Video motion when no clear face is detected (e.g. back-views/wide shots).
2. Action, chase, environment, and fallback scenes:
   - Generates crisp 16:9 1280x720 motion clips using Lightricks/LTX-Video (2B distilled, 8-step, FP16,
     enable_model_cpu_offload() + VAE slicing/tiling for 15GB T4 safety).
   - Applies anti-hallucination negative prompts and automatic initial frozen-frame trimming via OpenCV (cv2).

Auto-Resume & Safety:
- Skips any clip_XXX.mp4 already saved in episodes/<ep>/clips/ (>10 KB).
- Auto-commits and pushes completed clips every N clips (default: 5) AND inside a try...finally block
  if paused, interrupted, or stopped early.
- Reads GITHUB_TOKEN strictly from environment (never writes token into .git/config or prints it).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import gc
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

# Guard against broken system CA bundle env vars
for _env_var in ("REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "SSL_CERT_FILE"):
    _val = os.environ.get(_env_var, "")
    if _val and not pathlib.Path(_val).is_file():
        os.environ.pop(_env_var, None)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
EPISODES_DIR = REPO_ROOT / "episodes"
TTS_CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "my_anime_pipeline_tts_cache"
STAGE_DIR_RE = re.compile(r"\s*\([^)]*\)\s*")

DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
DEFAULT_FPS = 16
DEFAULT_VOICE = "en-US-ChristopherNeural"
FALLBACK_VOICE = "en-US-GuyNeural"
ALT_FALLBACK_VOICE = "en-US-ChristopherNeural"
LINE_PAUSE_S = 0.25
MIN_VALID_CLIP_BYTES = 10_240

LTX_MODEL_PRIMARY = "Lightricks/LTX-Video-0.9.8-distilled"
LTX_MODEL_FALLBACK = "Lightricks/LTX-Video"
# T4-safe native generation size (16:9 multiple of 32), upscaled cleanly via Lanczos to 1280x720
LTX_GEN_WIDTH = 768
LTX_GEN_HEIGHT = 448
# Anti-morphing locks: cap to 33 frames (~1.4s at 24fps, valid 8*k+1) with CFG 2.8
LTX_MAX_FRAMES = 33
LTX_EXPORT_FPS = 24
LTX_GUIDANCE_SCALE = 2.8

MICRO_MOTION_PROMPT = (
    "Subtle breathing, blinking eyes, gentle wind movement, steady camera, "
    "2D anime style, preserve exact character face and clothes"
)

LARGE_MOTION_RE = re.compile(
    r"\b("
    r"run(?:s|ning)?|sprint(?:s|ing)?|leap(?:s|ing)?|jump(?:s|ing)?|lunge(?:s|d)?|lunging|"
    r"rush(?:es|ed|ing)?|charge(?:s|d)?|charging|chase(?:s|d)?|chasing|dash(?:es|ed|ing)?|"
    r"trip(?:s|ped|ping)?|fall(?:s|ing)?|fell|collapse(?:s|d)?|collapsing|"
    r"stagger(?:s|ed|ing)?|scramble(?:s|d)?|scrambling|recoil(?:s|ed|ing)?|"
    r"walk(?:s|ed|ing)?|step(?:s|ped|ping)?|stroll(?:s|ed|ing)?|creep(?:s|ing)?|crouch(?:es|ed|ing)?|"
    r"mid-stride|stride(?:s|ing)?|frantically|rapidly|swiftly|brisk(?:ly)?|fast|"
    r"swing(?:s|ing)?|punch(?:es|ing)?|kick(?:s|ed|ing)?|attack(?:s|ed|ing)?|fight(?:s|ing)?|"
    r"slash(?:es|ed|ing)?|throw(?:s|ing)?|climb(?:s|ed|ing)?|dodge(?:s|d)?|dodging|"
    r"reach(?:es|ed|ing)?|grab(?:s|bed|bing)?|nudge(?:s|d)?|wave(?:s|d|ing)?|clap(?:s|ped|ping)?|"
    r"gesture(?:s|d|ing)?|raise(?:s|d|ing)?|sweep(?:s|ing)?|pick(?:s|ed|ing)?\s+up|"
    r"open(?:s|ed|ing)?\s+(?:\w+\s+){0,3}door|turn(?:s|ed|ing)?\s+(?:\w+\s+){0,3}(?:head|body|nervously|sharply)|"
    r"lean(?:s|ed|ing)?\s+(?:forward|back|focused)|shrink(?:s|ing)?\s+back(?:ward)?|"
    r"shake(?:s|ing)?|rattle(?:s|d|ing)?|plunge(?:s|d|ing)?|dart\s+strikes|dart\s+hits|dart\s+zips"
    r")\b",
    re.IGNORECASE,
)


def rewrite_to_micro_motion(prompt: str) -> str:
    """Rewrite any action motion prompt requesting large body/camera movement into locked micro-motion."""
    raw = (prompt or "").strip()
    if not raw or LARGE_MOTION_RE.search(raw):
        return MICRO_MOTION_PROMPT
    return raw


NEGATIVE_PROMPT = (
    "extra people, second person, children, extra limbs, morphing, distorted anatomy, "
    "sudden scene cut, random objects, warped face, blurry, text, speech bubbles, watermark"
)

SADTALKER_DIR = pathlib.Path(os.environ.get("SADTALKER_DIR", "/content/SadTalker"))
LIVEPORTRAIT_DIR = pathlib.Path(os.environ.get("LIVEPORTRAIT_DIR", "/content/LivePortrait"))


# ---------------------------------------------------------------------------
# Subprocess & Git Auto-Push Helpers (Token never stored on disk or printed)
# ---------------------------------------------------------------------------

def run_cmd(cmd: list[str], cwd: pathlib.Path | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and result.returncode != 0:
        tail = (result.stderr or result.stdout or "").strip()[-1500:]
        raise RuntimeError(f"Command failed (exit {result.returncode}): {' '.join(cmd[:6])}...\n{tail}")
    return result


def git_commit_and_push(episode_name: str, reason: str, branch: str = "main") -> bool:
    """Stage completed clips/audio for the episode, commit, and push safely using GITHUB_TOKEN env."""
    rel_clips = f"episodes/{episode_name}/clips"
    rel_audio = f"episodes/{episode_name}/audio"
    rel_sb = f"episodes/{episode_name}/storyboard.json"

    status = run_cmd(
        ["git", "status", "--porcelain", "--", rel_clips, rel_audio, rel_sb],
        cwd=REPO_ROOT,
        check=False,
    )
    if not status.stdout.strip():
        print(f"[Git] No new clips/audio to commit ({reason}).", flush=True)
        return False

    # Ensure repo-local git identity exists on fresh Colab VMs
    name_chk = run_cmd(["git", "config", "--get", "user.name"], cwd=REPO_ROOT, check=False)
    if not name_chk.stdout.strip():
        run_cmd(["git", "config", "user.name", "SS Frame Studios Colab"], cwd=REPO_ROOT)
    email_chk = run_cmd(["git", "config", "--get", "user.email"], cwd=REPO_ROOT, check=False)
    if not email_chk.stdout.strip():
        run_cmd(["git", "config", "user.email", "colab-bot@ssframestudios.local"], cwd=REPO_ROOT)

    for path_arg in (rel_clips, rel_audio, rel_sb):
        if (REPO_ROOT / path_arg).exists():
            run_cmd(["git", "add", "--", path_arg], cwd=REPO_ROOT, check=False)

    staged = run_cmd(["git", "diff", "--cached", "--name-only"], cwd=REPO_ROOT, check=False)
    if not staged.stdout.strip():
        print(f"[Git] Nothing staged after add ({reason}).", flush=True)
        return False

    msg = f"Auto-generate {episode_name} clips ({reason})"
    run_cmd(["git", "commit", "-m", msg], cwd=REPO_ROOT)

    token = os.environ.get("GITHUB_TOKEN", "").strip()
    push_cmd = ["git"]
    if token:
        # Use Authorization header transiently for this single process — never saved to .git/config!
        auth_b64 = base64.b64encode(f"x-access-token:{token}".encode("utf-8")).decode("ascii")
        push_cmd.extend(["-c", f"http.extraheader=AUTHORIZATION: basic {auth_b64}"])
    push_cmd.extend(["push", "origin", branch])

    res = run_cmd(push_cmd, cwd=REPO_ROOT, check=False)
    if res.returncode == 0:
        print(f"[Git] Committed & pushed '{msg}' -> origin/{branch}", flush=True)
        return True

    print(
        f"[Git] Push warning ({res.returncode}): "
        "committed locally; verify GITHUB_TOKEN has repo push permission.",
        flush=True,
    )
    return False


# ---------------------------------------------------------------------------
# Media Helpers: FFprobe, Black-Bar Crop, Frozen-Frame Trimmer
# ---------------------------------------------------------------------------

def ffprobe_duration(path: pathlib.Path) -> float:
    res = run_cmd(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ]
    )
    return float((res.stdout or "0").strip() or "0")


def prepare_clean_anchor(panel_path: pathlib.Path, out_png: pathlib.Path, width: int, height: int) -> pathlib.Path:
    """Strip baked-in black letterbox/pillarbox bars and center-crop to full-bleed 16:9 PNG."""
    import numpy as np
    from PIL import Image

    with Image.open(panel_path) as im:
        rgb = im.convert("RGB")
        arr = np.asarray(rgb)
        h, w = arr.shape[:2]
        mr = np.mean(np.max(arr, axis=2) > 12, axis=1) > 0.05
        mc = np.mean(np.max(arr, axis=2) > 12, axis=0) > 0.05
        ys, xs = np.where(mr)[0], np.where(mc)[0]
        if len(ys) >= 40 and len(xs) >= 40:
            x0, y0 = int(xs[0]), int(ys[0])
            x1, y1 = int(xs[-1]) + 1, int(ys[-1]) + 1
            if max(y0, h - y1, x0, w - x1) >= 8:
                rgb = rgb.crop((x0 + 2, y0 + 2, max(x0 + 4, x1 - 2), max(y0 + 4, y1 - 2)))

        cw, ch = rgb.size
        scale = max(width / float(cw), height / float(ch))
        nw, nh = max(width, round(cw * scale)), max(height, round(ch * scale))
        resized = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
        ox = (nw - width) // 2
        oy = (nh - height) // 2
        resized.crop((ox, oy, ox + width, oy + height)).save(out_png)
    return out_png


def detect_frozen_opening_seconds(video_path: pathlib.Path) -> tuple[int, float]:
    """Detect frozen opening frames via cv2.absdiff and return (frozen_frames, frozen_seconds)."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return 0, 0.0

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0, 0.0
    fps = float(cap.get(cv2.CAP_PROP_FPS) or DEFAULT_FPS)
    grays = []
    # Only scan the first 3 seconds for opening freeze frames
    max_scan = int(fps * 3.0) + 2
    while len(grays) < max_scan:
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        grays.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32))
    cap.release()

    if len(grays) < 3:
        return 0, 0.0
    step_diffs = [float(np.mean(np.abs(grays[i] - grays[i - 1]))) for i in range(1, len(grays))]
    ref_diffs = [float(np.mean(np.abs(grays[i] - grays[0]))) for i in range(1, len(grays))]
    first_motion = 0
    for i in range(len(step_diffs)):
        if step_diffs[i] >= 1.2 or ref_diffs[i] >= 2.2:
            first_motion = i + 1
            break
    frozen_frames = max(0, first_motion - 1) if first_motion > 1 else 0
    return frozen_frames, round(frozen_frames / fps, 3)


def trim_and_normalize_mp4(
    src_mp4: pathlib.Path,
    dst_mp4: pathlib.Path,
    width: int,
    height: int,
    fps: int = 30,
    trim_frozen: bool = True,
) -> None:
    """Trim frozen opening frames (optional), scale full-bleed 1280x720, and encode H.264 CRF 18."""
    frozen_f, frozen_s = detect_frozen_opening_seconds(src_mp4) if trim_frozen else (0, 0.0)
    raw_dur = ffprobe_duration(src_mp4)
    effective_trim = frozen_s if (frozen_s > 0.0 and raw_dur > frozen_s + 0.5) else 0.0
    if frozen_f > 0:
        print(f"  [Trim] Removing {frozen_f} frozen opening frame(s) ({effective_trim:.3f}s)", flush=True)

    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = dst_mp4.with_suffix(".tmp.mp4")
    cmd = ["ffmpeg", "-y"]
    if effective_trim > 0:
        cmd.extend(["-ss", f"{effective_trim:.3f}"])
    cmd.extend(
        [
            "-i",
            str(src_mp4),
            "-vf",
            (
                f"scale={width}:{height}:flags=lanczos:force_original_aspect_ratio=increase,"
                f"crop={width}:{height},fps={fps},setsar=1,format=yuv420p"
            ),
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(tmp_out),
        ]
    )
    run_cmd(cmd)
    tmp_out.replace(dst_mp4)


def has_clear_front_face(image_path: pathlib.Path) -> tuple[bool, tuple[int, int, int, int] | None]:
    """Return (has_face, bbox) using OpenCV Haar frontal + profile cascades."""
    try:
        import cv2
    except ImportError:
        return False, None

    img = cv2.imread(str(image_path))
    if img is None:
        return False, None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    min_dim = max(48, int(min(h, w) * 0.09))

    for xml_name in ("haarcascade_frontalface_default.xml", "haarcascade_profileface.xml"):
        xml_path = pathlib.Path(cv2.data.haarcascades) / xml_name
        if not xml_path.is_file():
            continue
        cascade = cv2.CascadeClassifier(str(xml_path))
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(min_dim, min_dim))
        if len(faces) > 0:
            # Pick largest detected face
            fx, fy, fw, fh = max(faces, key=lambda b: int(b[2]) * int(b[3]))
            return True, (int(fx), int(fy), int(fw), int(fh))
    return False, None


# ---------------------------------------------------------------------------
# Expressive kokoro-onnx Voice Synthesis (Python 3.13 safe + gTTS fallback)
# ---------------------------------------------------------------------------

KOKORO_SAMPLE_RATE = 24000
KOKORO_CACHE_DIR = pathlib.Path.home() / ".cache" / "kokoro-onnx"
KOKORO_MODEL_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
KOKORO_VOICES_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"
LEGACY_VOICE_MAP: dict[str, str] = {
    "en-US-ChristopherNeural": "am_onyx",
    "en-US-SteffanNeural": "am_puck",
    "en-US-AndrewNeural": "am_michael",
    "en-US-BrianNeural": "bm_george",
    "en-US-GuyNeural": "am_eric",
    "en-US-EricNeural": "bm_daniel",
}
_KOKORO_INSTANCE: Any = None


def _resolve_kokoro_voice(raw_voice: str) -> str:
    v = (raw_voice or "am_onyx").strip()
    return LEGACY_VOICE_MAP.get(v, v)


def _download_kokoro_asset(url: str, dst: pathlib.Path) -> pathlib.Path:
    if dst.is_file() and dst.stat().st_size > 1_000_000:
        return dst
    import requests

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"  [kokoro-onnx] Downloading {dst.name}...", flush=True)
    with requests.get(url, stream=True, timeout=180) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                if chunk:
                    fh.write(chunk)
    tmp.replace(dst)
    print(f"  [kokoro-onnx] Cached {dst} ({dst.stat().st_size / (1024 * 1024):.1f} MB)", flush=True)
    return dst


def _get_kokoro_engine() -> Any:
    global _KOKORO_INSTANCE
    if _KOKORO_INSTANCE is None:
        from kokoro_onnx import Kokoro

        model_path = _download_kokoro_asset(KOKORO_MODEL_URL, KOKORO_CACHE_DIR / "kokoro-v1.0.onnx")
        voices_path = _download_kokoro_asset(KOKORO_VOICES_URL, KOKORO_CACHE_DIR / "voices-v1.0.bin")
        print("  [kokoro-onnx] Loading Kokoro-82M ONNX model...", flush=True)
        _KOKORO_INSTANCE = Kokoro(str(model_path), str(voices_path))
    return _KOKORO_INSTANCE


def _prepare_kokoro_text(text: str) -> str:
    """Strip stage directions and convert ellipses/dashes into natural dramatic micro-pauses."""
    cleaned = STAGE_DIR_RE.sub(" ", text).strip()
    cleaned = cleaned.replace("…", ", ")
    cleaned = re.sub(r"\.{3,}", ", ", cleaned)
    cleaned = re.sub(r"\s*[—–]\s*|--+", ", ", cleaned)
    cleaned = re.sub(r"\s*,\s*,+", ", ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned or text.strip()


def _parse_speed(item: dict[str, Any]) -> float:
    if item.get("speed") is not None:
        try:
            return max(0.5, min(1.8, float(item["speed"])))
        except ValueError:
            pass
    raw_rate = str(item.get("voice_rate") or item.get("rate") or "").strip()
    if raw_rate.endswith("%"):
        try:
            return max(0.5, min(1.8, 1.0 + float(raw_rate[:-1]) / 100.0))
        except ValueError:
            pass
    return 1.0


def _parse_volume_factor(volume: str) -> float:
    raw = str(volume or "+0%").strip()
    if not raw or raw in ("+0%", "0%", "0"):
        return 1.0
    if raw.endswith("%"):
        try:
            return max(0.25, min(2.0, 1.0 + float(raw[:-1]) / 100.0))
        except ValueError:
            return 1.0
    try:
        return max(0.25, min(2.0, float(raw)))
    except ValueError:
        return 1.0


def _extract_dialogue_lines(scene: dict[str, Any]) -> list[dict[str, Any]]:
    raw = scene.get("dialogue_lines")
    if isinstance(raw, list) and raw:
        out = []
        for item in raw:
            txt = str(item.get("text") or item.get("dialogue") or "").strip()
            if not txt:
                continue
            af = str(item.get("audio_filter") or ("distant_echo" if item.get("distant") else "")).strip()
            out.append(
                {
                    "speaker": str(item.get("speaker") or "").strip(),
                    "voice": _resolve_kokoro_voice(str(item.get("voice") or "am_onyx")),
                    "text": txt,
                    "speed": _parse_speed(item),
                    "volume": str(item.get("voice_volume") or item.get("volume") or "+0%").strip(),
                    "audio_filter": af,
                }
            )
        return out
    single = str(scene.get("dialogue") or "").strip()
    if single:
        af = str(scene.get("audio_filter") or ("distant_echo" if scene.get("distant") else "")).strip()
        return [
            {
                "speaker": str(scene.get("speaker") or "").strip(),
                "voice": _resolve_kokoro_voice(str(scene.get("voice") or "am_onyx")),
                "text": single,
                "speed": _parse_speed(scene),
                "volume": str(scene.get("voice_volume") or scene.get("volume") or "+0%").strip(),
                "audio_filter": af,
            }
        ]
    return []


def _encode_audio_to_mp3(src_audio: pathlib.Path, out_mp3: pathlib.Path, volume: str, audio_filter: str) -> None:
    filters: list[str] = []
    if audio_filter == "distant_echo":
        filters.append("highpass=f=220,lowpass=f=1350,aecho=0.8:0.7:180|340:0.42|0.25,volume=0.85")
    elif audio_filter:
        filters.append(audio_filter)
    vf = _parse_volume_factor(volume)
    if abs(vf - 1.0) > 0.005:
        filters.append(f"volume={vf:.3f}")
    cmd = ["ffmpeg", "-y", "-i", str(src_audio)]
    if filters:
        cmd.extend(["-af", ",".join(filters)])
    cmd.extend(["-ar", "44100", "-ac", "2", "-c:a", "libmp3lame", "-b:a", "192k", str(out_mp3)])
    run_cmd(cmd)


def _synth_one_kokoro(
    text: str,
    voice: str,
    out_mp3: pathlib.Path,
    speed: float = 1.0,
    volume: str = "+0%",
    audio_filter: str = "",
) -> None:
    import numpy as np

    TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    k_voice = _resolve_kokoro_voice(voice)
    k_speed = max(0.5, min(1.8, float(speed)))
    spoken = _prepare_kokoro_text(text)
    key = f"kokoro\x1f{k_voice}\x1f{k_speed:.3f}\x1f{volume}\x1f{audio_filter}\x1f{spoken}".encode("utf-8")
    cache_file = TTS_CACHE_DIR / f"{hashlib.sha256(key).hexdigest()}.mp3"
    if cache_file.is_file() and cache_file.stat().st_size > 0:
        shutil.copy2(cache_file, out_mp3)
        return

    try:
        import soundfile as sf

        kokoro = _get_kokoro_engine()
        lang = "en-gb" if k_voice.startswith("b") else "en-us"
        samples, sr = kokoro.create(spoken, voice=k_voice, speed=k_speed, lang=lang)
        if samples is None or len(samples) == 0:
            raise RuntimeError("kokoro-onnx returned empty audio")
        tmp_wav = out_mp3.with_suffix(".kokoro.wav")
        try:
            sf.write(str(tmp_wav), np.asarray(samples, dtype=np.float32), int(sr or KOKORO_SAMPLE_RATE))
            _encode_audio_to_mp3(tmp_wav, out_mp3, volume=volume, audio_filter=audio_filter)
        finally:
            tmp_wav.unlink(missing_ok=True)
        shutil.copy2(out_mp3, cache_file)
        return
    except Exception as exc:
        print(f"  [kokoro-onnx Error] {k_voice} failed: {exc}; trying gTTS emergency fallback...", flush=True)

    try:
        from gtts import gTTS

        tmp_raw = out_mp3.with_suffix(".gtts.mp3")
        gTTS(text=spoken, lang="en").save(str(tmp_raw))
        try:
            _encode_audio_to_mp3(tmp_raw, out_mp3, volume=volume, audio_filter=audio_filter)
        finally:
            tmp_raw.unlink(missing_ok=True)
        if out_mp3.is_file() and out_mp3.stat().st_size > 0:
            shutil.copy2(out_mp3, cache_file)
            print("  [TTS] gTTS fallback succeeded.", flush=True)
            return
    except Exception as gexc:
        print(f"  [TTS] gTTS fallback unavailable/failed: {gexc}", flush=True)

    raise RuntimeError(f"Kokoro-82M and gTTS fallback both failed for voice '{k_voice}'.")


def synthesize_scene_audio(scene: dict[str, Any], scene_id: str, episode_dir: pathlib.Path, work_dir: pathlib.Path) -> pathlib.Path | None:
    lines = _extract_dialogue_lines(scene)
    if not lines:
        return None
    audio_dir = episode_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    combined_mp3 = audio_dir / f"{scene_id}.mp3"

    if len(lines) == 1:
        ln = lines[0]
        _synth_one_kokoro(ln["text"], ln["voice"], combined_mp3, float(ln["speed"]), ln["volume"], ln["audio_filter"])
        return combined_mp3

    pause_s = float(scene.get("line_pause", LINE_PAUSE_S))
    parts = []
    for i, ln in enumerate(lines, start=1):
        pmp3 = work_dir / f"{scene_id}_line{i}.mp3"
        _synth_one_kokoro(ln["text"], ln["voice"], pmp3, float(ln["speed"]), ln["volume"], ln["audio_filter"])
        parts.append(pmp3)

    cmd = ["ffmpeg", "-y"]
    filters = []
    labels = []
    for i, p in enumerate(parts):
        cmd.extend(["-i", str(p)])
        pad = f",apad=pad_dur={pause_s:.3f}" if i < len(parts) - 1 else ""
        filters.append(f"[{i}:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo{pad}[p{i}]")
        labels.append(f"[p{i}]")
    filters.append(f"{''.join(labels)}concat=n={len(parts)}:v=0:a=1[aout]")
    cmd.extend(["-filter_complex", ";".join(filters), "-map", "[aout]", "-c:a", "libmp3lame", "-b:a", "192k", str(combined_mp3)])
    run_cmd(cmd)
    return combined_mp3


# ---------------------------------------------------------------------------
# Engine A: Lip-Sync / Eye Blink / Head Motion (SadTalker / LivePortrait)
# ---------------------------------------------------------------------------

def animate_anime_lipsync(
    anchor_png: pathlib.Path,
    audio_mp3: pathlib.Path,
    bbox: tuple[int, int, int, int],
    out_mp4: pathlib.Path,
    work_dir: pathlib.Path,
    width: int,
    height: int,
    fps: int = 30,
) -> bool:
    """Python 3.13-native audio-driven anime lip-sync, eye blinks & subtle head nod (zero basicsr deps).

    Drives smooth audio-RMS mouth articulation, natural periodic eyelid blinks, and subtle
    breathing/nod micro-motion inside a soft-feathered head mask while keeping the background sharp.
    """
    try:
        import cv2
        import numpy as np
        import soundfile as sf
    except ImportError:
        return False

    img = cv2.imread(str(anchor_png))
    if img is None:
        return False
    h, w = img.shape[:2]
    fx, fy, fw, fh = bbox

    # Decode speech audio to 16 kHz mono WAV to extract smooth per-frame RMS amplitude envelope
    wav_path = work_dir / f"env_{out_mp4.stem}.wav"
    run_cmd(["ffmpeg", "-y", "-i", str(audio_mp3), "-ar", "16000", "-ac", "1", str(wav_path)])
    samples, sr = sf.read(str(wav_path), dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    dur_s = max(0.5, len(samples) / float(sr))
    n_frames = max(1, round(dur_s * fps))
    hop = max(1, int(sr / fps))

    rms = np.zeros(n_frames, dtype=np.float32)
    for fi in range(n_frames):
        seg = samples[fi * hop: (fi + 1) * hop]
        if len(seg) > 0:
            rms[fi] = float(np.sqrt(np.mean(seg * seg)))
    p95 = float(np.percentile(rms, 95)) if n_frames >= 5 else float(np.max(rms))
    rms_norm = np.clip((rms - 0.015) / max(0.03, p95 - 0.015), 0.0, 1.0)
    # Light temporal smoothing for natural anime mouth flaps
    kernel = np.array([0.2, 0.6, 0.2], dtype=np.float32)
    rms_smooth = np.convolve(rms_norm, kernel, mode="same")

    # Estimate mouth & eye centers inside detected face bounding box
    mouth_cx = int(fx + fw * 0.50)
    mouth_cy = int(fy + fh * 0.77)
    mouth_rx = max(5, int(fw * 0.14))
    mouth_ry_max = max(3, int(fh * 0.075))

    eye_y = int(fy + fh * 0.42)
    eye_lx = int(fx + fw * 0.34)
    eye_rx = int(fx + fw * 0.66)
    eye_w = max(5, int(fw * 0.11))
    eye_h = max(3, int(fh * 0.055))

    # Sample local skin tone gently right above eyes / below nose for clean blink eyelid color
    sy0, sy1 = max(0, int(fy + fh * 0.28)), min(h, int(fy + fh * 0.34))
    sx0, sx1 = max(0, int(fx + fw * 0.42)), min(w, int(fx + fw * 0.58))
    skin_patch = img[sy0:sy1, sx0:sx1]
    skin_bgr = tuple(int(c) for c in np.median(skin_patch.reshape(-1, 3), axis=0)) if skin_patch.size else (180, 195, 220)
    lid_line_bgr = tuple(max(0, int(c * 0.32)) for c in skin_bgr)

    # Soft-feathered elliptical head mask for subtle nod/breathing without warping background
    hx, hy = int(fx + fw * 0.5), int(fy + fh * 0.55)
    hrx, hry = max(20, int(fw * 0.85)), max(24, int(fh * 0.95))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.sqrt(((xx - hx) / hrx) ** 2 + ((yy - hy) / hry) ** 2)
    head_alpha = np.clip((1.0 - dist) * 2.5, 0.0, 1.0)[:, :, None].astype(np.float32)

    raw_mp4 = work_dir / f"raw_lipsync_{out_mp4.name}"
    writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    if not writer.isOpened():
        return False

    try:
        for fi in range(n_frames):
            t_s = fi / float(fps)
            open_lvl = float(rms_smooth[fi])
            frame = img.copy()

            # 1. Audio-synced anime mouth flap (only when voice energy crosses speaking threshold)
            if open_lvl > 0.14:
                ry = max(2, int(round(mouth_ry_max * open_lvl)))
                rx = max(4, int(round(mouth_rx * (0.78 + 0.22 * open_lvl))))
                cv2.ellipse(frame, (mouth_cx, mouth_cy), (rx, ry), 0, 0, 360, (36, 26, 48), -1, cv2.LINE_AA)
                if ry >= 5:
                    # Subtle upper teeth hint & tongue highlight inside open anime mouth
                    cv2.ellipse(frame, (mouth_cx, mouth_cy + int(ry * 0.45)), (max(2, int(rx * 0.62)), max(1, int(ry * 0.38))), 0, 0, 180, (92, 86, 162), -1, cv2.LINE_AA)
                cv2.ellipse(frame, (mouth_cx, mouth_cy), (rx, ry), 0, 0, 360, (24, 18, 28), 1, cv2.LINE_AA)

            # 2. Natural periodic eye blink every ~3.2s (~150ms blink duration)
            cycle = t_s % 3.2
            if 2.75 <= cycle <= 2.91:
                blink_amt = 1.0 - abs((cycle - 2.83) / 0.08)
                bh = max(1, int(round(eye_h * 1.45 * blink_amt)))
                for ex in (eye_lx, eye_rx):
                    cv2.ellipse(frame, (ex, eye_y), (eye_w, bh), 0, 0, 360, skin_bgr, -1, cv2.LINE_AA)
                    if blink_amt > 0.45:
                        cv2.line(frame, (ex - eye_w + 1, eye_y + bh // 3), (ex + eye_w - 1, eye_y + bh // 3), lid_line_bgr, 2, cv2.LINE_AA)

            # 3. Subtle breathing + speech-coupled head nod micro-motion inside feathered head mask
            dy = 1.8 * np.sin(2.0 * np.pi * 0.45 * t_s) + 2.2 * open_lvl
            angle = 0.35 * np.sin(2.0 * np.pi * 0.28 * t_s) + 0.3 * open_lvl
            M = cv2.getRotationMatrix2D((hx, hy), float(angle), 1.0)
            M[1, 2] += float(dy)
            moved = cv2.warpAffine(frame, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            comp = (moved.astype(np.float32) * head_alpha + img.astype(np.float32) * (1.0 - head_alpha)).astype(np.uint8)
            writer.write(comp)
    finally:
        writer.release()

    trim_and_normalize_mp4(raw_mp4, out_mp4, width, height, fps=fps, trim_frozen=False)
    print(f"  [Native LipSync] Animated {n_frames}f ({dur_s:.2f}s) with RMS lip-sync, blinks & head nod.", flush=True)
    return out_mp4.is_file() and out_mp4.stat().st_size >= MIN_VALID_CLIP_BYTES


def try_sadtalker(
    anchor_png: pathlib.Path,
    audio_mp3: pathlib.Path,
    out_mp4: pathlib.Path,
    work_dir: pathlib.Path,
    width: int,
    height: int,
) -> bool:
    """Run SadTalker (T4-safe 15GB VRAM) for natural lip-sync, eye blinks, and subtle head motion."""
    infer_py = SADTALKER_DIR / "inference.py"
    if not infer_py.is_file():
        return False

    res_dir = work_dir / f"sadtalker_{out_mp4.stem}"
    res_dir.mkdir(parents=True, exist_ok=True)
    wav_path = work_dir / f"{out_mp4.stem}.wav"
    run_cmd(["ffmpeg", "-y", "-i", str(audio_mp3), "-ar", "16000", "-ac", "1", str(wav_path)])

    cmd = [
        sys.executable,
        str(infer_py),
        "--driven_audio",
        str(wav_path),
        "--source_image",
        str(anchor_png),
        "--result_dir",
        str(res_dir),
        "--preprocess",
        "full",
        "--still",
        "--expression_scale",
        "0.9",
        "--size",
        "256",
        "--batch_size",
        "1",
    ]
    print(f"  [SadTalker] Animating lip-sync + blinks for {out_mp4.name}...", flush=True)
    res = run_cmd(cmd, cwd=SADTALKER_DIR, check=False)
    if res.returncode != 0:
        print(f"  [SadTalker] Failed ({res.returncode}); falling back to LTX-Video.", flush=True)
        return False

    mp4s = sorted(res_dir.rglob("*.mp4"))
    if not mp4s:
        print("  [SadTalker] No output MP4 found; falling back to LTX-Video.", flush=True)
        return False

    trim_and_normalize_mp4(mp4s[-1], out_mp4, width, height, fps=30, trim_frozen=False)
    return out_mp4.is_file() and out_mp4.stat().st_size >= MIN_VALID_CLIP_BYTES


# ---------------------------------------------------------------------------
# Engine B: Lightricks/LTX-Video (2B distilled, 8-step, FP16, T4 15GB VRAM Safe)
# ---------------------------------------------------------------------------

class LTXVideoEngine:
    """Lazy-loaded T4-safe LTX-Video image-to-video generator."""

    def __init__(self, steps: int = 8) -> None:
        self.steps = steps
        self.pipe: Any = None
        self.model_id: str | None = None

    def load(self) -> None:
        if self.pipe is not None:
            return
        import torch
        from diffusers import LTXImageToVideoPipeline

        token = os.environ.get("HF_TOKEN", "").strip() or None
        last_exc: Exception | None = None
        for model_id in (LTX_MODEL_PRIMARY, LTX_MODEL_FALLBACK):
            try:
                print(f"[LTX-Video] Loading {model_id} (FP16 + CPU offload for T4 15GB)...", flush=True)
                pipe = LTXImageToVideoPipeline.from_pretrained(
                    model_id,
                    torch_dtype=torch.float16,
                    token=token,
                )
                pipe.enable_model_cpu_offload()
                if hasattr(pipe, "vae"):
                    if hasattr(pipe.vae, "enable_slicing"):
                        pipe.vae.enable_slicing()
                    if hasattr(pipe.vae, "enable_tiling"):
                        pipe.vae.enable_tiling()
                self.pipe = pipe
                self.model_id = model_id
                print(f"[LTX-Video] Ready: {model_id}", flush=True)
                return
            except Exception as exc:
                last_exc = exc
                print(f"[LTX-Video] Could not load {model_id}: {exc}", flush=True)
        raise RuntimeError(f"Failed to load any LTX-Video model: {last_exc}")

    def unload(self) -> None:
        if self.pipe is None:
            return
        self.pipe = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def generate(
        self,
        anchor_png: pathlib.Path,
        prompt: str,
        duration_s: float,
        out_mp4: pathlib.Path,
        work_dir: pathlib.Path,
        width: int,
        height: int,
        seed: int = 42,
    ) -> pathlib.Path:
        import torch
        from diffusers.utils import export_to_video
        from PIL import Image

        self.load()
        # Cap to num_frames=33 (~1.4s at 24fps, valid 8*k+1) to prevent face/body drift
        raw_frames = max(17, min(LTX_MAX_FRAMES, round(duration_s * LTX_EXPORT_FPS)))
        k = max(2, round((raw_frames - 1) / 8))
        num_frames = min(LTX_MAX_FRAMES, 8 * k + 1)

        safe_prompt = rewrite_to_micro_motion(prompt)
        if safe_prompt != (prompt or "").strip():
            print("  [Anti-Morph] Rewrote large-motion prompt -> locked micro-motion prompt.", flush=True)

        img = Image.open(anchor_png).convert("RGB").resize((LTX_GEN_WIDTH, LTX_GEN_HEIGHT), Image.Resampling.LANCZOS)
        guidance = LTX_GUIDANCE_SCALE
        gen = torch.Generator(device="cpu").manual_seed(seed)

        print(
            f"  [LTX-Video] Generating {num_frames}f @{LTX_EXPORT_FPS}fps "
            f"({LTX_GEN_WIDTH}x{LTX_GEN_HEIGHT} -> {width}x{height}) "
            f"| steps={self.steps} cfg={guidance}",
            flush=True,
        )
        result = self.pipe(
            image=img,
            prompt=safe_prompt,
            negative_prompt=NEGATIVE_PROMPT,
            width=LTX_GEN_WIDTH,
            height=LTX_GEN_HEIGHT,
            num_frames=num_frames,
            num_inference_steps=self.steps,
            guidance_scale=guidance,
            generator=gen,
        )
        frames = result.frames[0]
        raw_mp4 = work_dir / f"raw_{out_mp4.name}"
        export_to_video(frames, str(raw_mp4), fps=LTX_EXPORT_FPS)
        trim_and_normalize_mp4(raw_mp4, out_mp4, width, height, fps=30, trim_frozen=True)
        torch.cuda.empty_cache()
        return out_mp4


# ---------------------------------------------------------------------------
# Main Episode Generation Loop (Pause-and-Resume + Safe Auto-Commit/Push)
# ---------------------------------------------------------------------------

def resolve_panel(episode_dir: pathlib.Path, scene: dict[str, Any]) -> pathlib.Path | None:
    raw = (
        scene.get("source_panel")
        or scene.get("panel_file")
        or scene.get("panel")
        or scene.get("reference_panel")
        or scene.get("image")
    )
    if not raw:
        return None
    ref = str(raw).strip()
    for cand in (REPO_ROOT / ref, episode_dir / ref, episode_dir / "panels" / ref, pathlib.Path(ref)):
        if cand.is_file():
            return cand.resolve()
    return None


def run_generation(args: argparse.Namespace) -> int:
    episode_name = args.episode
    episode_dir = EPISODES_DIR / episode_name
    sb_path = episode_dir / "storyboard.json"
    if not sb_path.is_file():
        raise FileNotFoundError(f"Storyboard not found: {sb_path}")

    data = json.loads(sb_path.read_text(encoding="utf-8"))
    scenes = data.get("scenes") or []
    res = data.get("resolution") or {}
    width = int(args.width or res.get("width", DEFAULT_WIDTH))
    height = int(args.height or res.get("height", DEFAULT_HEIGHT))

    clips_dir = episode_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    ltx = LTXVideoEngine(steps=args.ltx_steps)

    total = len(scenes)
    completed_this_run = 0
    since_last_push = 0

    try:
        with tempfile.TemporaryDirectory(prefix=f"{episode_name}_colab_") as tmp:
            work_dir = pathlib.Path(tmp)
            for idx, scene in enumerate(scenes, start=1):
                scene_id = str(scene.get("id") or f"scene_{idx:03d}")
                clip_name = str(scene.get("clip_file") or f"clip_{idx:03d}.mp4")
                out_mp4 = clips_dir / clip_name

                if out_mp4.is_file() and out_mp4.stat().st_size >= MIN_VALID_CLIP_BYTES:
                    print(f"[{idx:03d}/{total}] SKIP existing {clip_name} ({scene_id})", flush=True)
                    continue

                if args.batch_limit > 0 and completed_this_run >= args.batch_limit:
                    print(f"[Limit] Reached --batch-limit {args.batch_limit}; stopping cleanly.", flush=True)
                    break

                panel_path = resolve_panel(episode_dir, scene)
                if not panel_path:
                    print(f"[{idx:03d}/{total}] SKIP {scene_id}: no anchor panel found.", flush=True)
                    continue

                anchor_png = prepare_clean_anchor(panel_path, work_dir / f"anchor_{idx:03d}.png", width, height)
                lines = _extract_dialogue_lines(scene)
                scene_type = str(scene.get("type") or "static").strip().lower()
                is_end_card = bool(scene.get("is_end_card", False))

                print(f"\n[{idx:03d}/{total}] Generating {clip_name} ({scene_id}, type={scene_type})", flush=True)

                if is_end_card:
                    dur = float(scene.get("duration", 3.5))
                    run_cmd(
                        [
                            "ffmpeg", "-y", "-loop", "1", "-i", str(panel_path),
                            "-vf", f"scale={width}:{height}:flags=lanczos:force_original_aspect_ratio=decrease,"
                            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black,setsar=1,format=yuv420p",
                            "-t", f"{dur:.3f}", "-r", "30", "-c:v", "libx264", "-crf", "18",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4),
                        ]
                    )
                elif lines and not args.skip_lip_sync:
                    # Dialogue scene: kokoro-onnx first -> optional SadTalker OR native Python 3.13 lip-sync -> else subtle LTX-Video
                    audio_mp3 = synthesize_scene_audio(scene, scene_id, episode_dir, work_dir)
                    audio_dur = ffprobe_duration(audio_mp3) if audio_mp3 else 3.0
                    has_face, bbox = has_clear_front_face(anchor_png)
                    animated = False
                    if has_face and audio_mp3 is not None and bbox is not None:
                        if (SADTALKER_DIR / "inference.py").is_file():
                            ltx.unload()
                            print(f"  [Face] Detected front/3-4 face {bbox}; trying optional SadTalker.", flush=True)
                            animated = try_sadtalker(anchor_png, audio_mp3, out_mp4, work_dir, width, height)
                        if not animated:
                            print(f"  [Face] Detected front/3-4 face {bbox}; using native Python 3.13 lip-sync.", flush=True)
                            animated = animate_anime_lipsync(anchor_png, audio_mp3, bbox, out_mp4, work_dir, width, height, fps=30)
                    if not animated:
                        reason = "no clear face detected" if not has_face else "lip-sync fallback"
                        print(f"  [Fallback] Using subtle LTX-Video motion ({reason}).", flush=True)
                        subtle_prompt = str(
                            scene.get("motion_prompt")
                            or scene.get("prompt")
                            or MICRO_MOTION_PROMPT
                        )
                        ltx.generate(
                            anchor_png=anchor_png,
                            prompt=subtle_prompt,
                            duration_s=min(4.5, max(2.5, audio_dur)),
                            out_mp4=out_mp4,
                            work_dir=work_dir,
                            width=width,
                            height=height,
                            seed=1000 + idx,
                        )
                else:
                    # Action, chase, or environment scene -> LTX-Video 2B distilled
                    prompt = str(
                        scene.get("motion_prompt")
                        or scene.get("prompt")
                        or MICRO_MOTION_PROMPT
                    )
                    dur = float(scene.get("duration") or 3.5)
                    ltx.generate(
                        anchor_png=anchor_png,
                        prompt=prompt,
                        duration_s=min(5.0, max(2.2, dur)),
                        out_mp4=out_mp4,
                        work_dir=work_dir,
                        width=width,
                        height=height,
                        seed=2000 + idx,
                    )

                # Store clip_file reference inside storyboard metadata cleanly for build_episode.py
                scene["clip_file"] = clip_name
                sb_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

                completed_this_run += 1
                since_last_push += 1
                size_mb = out_mp4.stat().st_size / (1024 * 1024)
                print(f"  [SAVED] {out_mp4.name} ({size_mb:.2f} MB) | session_done={completed_this_run}", flush=True)

                if args.auto_push and since_last_push >= args.push_every:
                    git_commit_and_push(episode_name, reason=f"batch +{since_last_push}", branch=args.branch)
                    since_last_push = 0
    except KeyboardInterrupt:
        print("\n[Paused] Interrupted by user! Saving completed clips safely...", flush=True)
    finally:
        ltx.unload()
        if args.auto_push and since_last_push > 0:
            git_commit_and_push(episode_name, reason=f"final save +{since_last_push}", branch=args.branch)

    done_count = sum(
        1
        for i, s in enumerate(scenes, start=1)
        if (clips_dir / str(s.get("clip_file") or f"clip_{i:03d}.mp4")).is_file()
    )
    print(f"\nDone! Episode {episode_name}: {done_count}/{total} clips ready in {clips_dir}.", flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate full-motion anime clips on Colab T4 GPU with auto-resume.")
    p.add_argument("--episode", default="ep02", help="Episode folder under episodes/ (default: ep02)")
    p.add_argument("--batch-limit", type=int, default=0, help="Max new clips to generate this run (0 = all)")
    p.add_argument("--push-every", type=int, default=5, help="Auto-commit & push every N clips (default: 5)")
    p.add_argument("--auto-push", action="store_true", help="Commit & push progress to GitHub automatically")
    p.add_argument("--branch", default="main", help="Git branch to push to (default: main)")
    p.add_argument("--skip-lip-sync", action="store_true", help="Use LTX-Video for all scenes instead of SadTalker")
    p.add_argument("--ltx-steps", type=int, default=8, help="LTX-Video inference steps (default: 8)")
    p.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    p.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    return p.parse_args()


if __name__ == "__main__":
    sys.exit(run_generation(parse_args()))
