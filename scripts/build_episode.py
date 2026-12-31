#!/usr/bin/env python3
"""Automated manga-to-anime episode builder using Kokoro-82M and ffmpeg."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image

DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
DEFAULT_FPS = 30
DEFAULT_VOICE = "am_onyx"
AUDIO_SAMPLE_RATE = 44100
KOKORO_SAMPLE_RATE = 24000
AUDIO_CHANNELS = 2
AUDIO_BITRATE = "192k"
DIALOGUE_TAIL_PADDING = 0.2
ZOOM_TRIGGER_DURATION = 0.6
ZOOM_TRIGGER_TARGET = 1.25
FIGHT_TRIM_START = 0.15
FIGHT_SPEED_PTS_FACTOR = 0.74
FIGHT_AUDIO_TEMPO = 1.0 / FIGHT_SPEED_PTS_FACTOR
ZOOM_FIGHT_XFADE_DURATION = 0.2

SHORT_WIDTH = 1080
SHORT_HEIGHT = 1920

REPO_ROOT = Path(__file__).resolve().parent.parent
AMB_DIR = REPO_ROOT / "assets" / "ambience"
BGM_DIR = REPO_ROOT / "assets" / "bgm"
SFX_DIR = REPO_ROOT / "assets" / "sfx"

AMBIENCE_FILES: dict[str, tuple[str, float, float]] = {
    # key -> (filename, volume_under_dialogue, volume_silent)
    "forest_day": ("forest_day.mp3", 0.09, 0.18),
    "cabin_room": ("cabin_room.mp3", 0.08, 0.16),
    "crash_wind": ("crash_wind.mp3", 0.10, 0.20),
    "village_day": ("village_day.mp3", 0.08, 0.15),
    "forest_night": ("forest_night.mp3", 0.09, 0.18),
}

BGM_TRACKS: dict[str, tuple[str, float, float]] = {
    # key -> (filename, ducked_vol_dialogue_10_12pct, silent_vol)
    "subtle_tension": ("subtle_tension.mp3", 0.11, 0.20),
    "mystery_suspense": ("mystery_suspense.mp3", 0.11, 0.22),
    "cabin_calm": ("cabin_calm.mp3", 0.10, 0.18),
    "dark_scifi": ("dark_scifi.mp3", 0.11, 0.22),
    "light_comedy": ("light_comedy.mp3", 0.10, 0.18),
    "building_suspense": ("building_suspense.mp3", 0.11, 0.21),
    "dark_atmospheric": ("dark_atmospheric.mp3", 0.11, 0.21),
    "horror_action": ("horror_action.mp3", 0.12, 0.24),
    "dramatic_cliffhanger": ("dramatic_cliffhanger.mp3", 0.12, 0.24),
    # Legacy aliases
    "action_ost": ("action_ost.mp3", 0.12, 0.22),
    "mystery": ("mystery.mp3", 0.10, 0.16),
    "emotional": ("emotional.mp3", 0.10, 0.16),
}
SFX_FILES: dict[str, str] = {
    "dart_whoosh": "dart_whoosh.wav",
    "dart_impact": "dart_impact.wav",
    "meteor_whistle": "meteor_whistle.wav",
    "explosion_distant": "explosion_distant.wav",
    "cabin_creak": "cabin_creak.wav",
    "radio_static": "radio_static.wav",
    "branch_snap": "branch_snap.wav",
    "creature_vocalization": "creature_vocalization.wav",
    "ground_thud": "ground_thud.wav",
    "cliffhanger_sting": "cliffhanger_sting.wav",
    # Legacy aliases
    "whoosh": "whoosh.wav",
    "impact_boom": "impact_boom.wav",
    "gunshot": "gunshot.wav",
    "alien_hum": "alien_hum.wav",
}
BGM_FADE_IN_S = 0.35
BGM_FADE_OUT_S = 0.50
AMB_FADE_IN_S = 0.40
AMB_FADE_OUT_S = 0.55
DEFAULT_SFX_VOLUME = 0.72


def run_cmd(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    """Run a subprocess command and raise a clear error on failure."""
    result = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        stderr_tail = (result.stderr or "").strip()[-2000:]
        raise RuntimeError(
            f"Command failed (exit {result.returncode}): {' '.join(cmd)}\n{stderr_tail}"
        )
    return result


def ffprobe_duration(media_path: Path) -> float:
    """Return media duration in seconds using ffprobe."""
    result = run_cmd(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ]
    )
    value = result.stdout.strip()
    if not value:
        raise RuntimeError(f"Could not determine duration for {media_path}")
    return float(value)


def has_audio_stream(media_path: Path) -> bool:
    """Return True if the media file contains at least one audio stream."""
    result = run_cmd(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            str(media_path),
        ]
    )
    return bool(result.stdout.strip())


DEFAULT_SILENT_DURATION = 2.2
LINE_PAUSE_S = 0.25
TTS_CACHE_DIR = Path(tempfile.gettempdir()) / "my_anime_pipeline_kokoro_cache"
STAGE_DIR_RE = re.compile(r"\s*\([^)]*\)\s*")

LEGACY_VOICE_MAP: dict[str, str] = {
    "en-US-ChristopherNeural": "am_onyx",
    "en-US-SteffanNeural": "am_puck",
    "en-US-AndrewNeural": "am_michael",
    "en-US-BrianNeural": "bm_george",
    "en-US-GuyNeural": "am_eric",
    "en-US-EricNeural": "bm_daniel",
}
KOKORO_CACHE_DIR = Path.home() / ".cache" / "kokoro-onnx"
KOKORO_MODEL_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
KOKORO_VOICES_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"
_KOKORO_INSTANCE: Any = None


def _resolve_kokoro_voice(raw_voice: str) -> str:
    """Resolve a Kokoro voice name (mapping any legacy edge-tts voice ID cleanly)."""
    v = (raw_voice or DEFAULT_VOICE).strip()
    return LEGACY_VOICE_MAP.get(v, v)


def _download_file(url: str, dst: Path) -> Path:
    """Atomically download a release asset to dst if not already cached locally."""
    if dst.is_file() and dst.stat().st_size > 1_000_000:
        return dst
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
    """Lazy-load and cache kokoro_onnx.Kokoro (Python 3.13 compatible, auto-downloads v1.0 assets)."""
    global _KOKORO_INSTANCE
    if _KOKORO_INSTANCE is None:
        from kokoro_onnx import Kokoro

        model_path = _download_file(KOKORO_MODEL_URL, KOKORO_CACHE_DIR / "kokoro-v1.0.onnx")
        voices_path = _download_file(KOKORO_VOICES_URL, KOKORO_CACHE_DIR / "voices-v1.0.bin")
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


def _parse_volume_factor(volume: str) -> float:
    """Convert '+15%' / '-15%' / '1.15' into a linear FFmpeg volume multiplier."""
    raw = str(volume or "+0%").strip()
    if not raw or raw in ("+0%", "0%", "0"):
        return 1.0
    if raw.endswith("%"):
        try:
            pct = float(raw[:-1])
            return max(0.25, min(2.0, 1.0 + pct / 100.0))
        except ValueError:
            return 1.0
    try:
        return max(0.25, min(2.0, float(raw)))
    except ValueError:
        return 1.0


def _tts_cache_path(
    text: str,
    voice: str,
    speed: float,
    volume: str = "+0%",
    audio_filter: str = "",
) -> Path:
    """Return deterministic cache path keyed by Kokoro text+voice+speed+volume+filter SHA-256 hash."""
    key = f"kokoro\x1f{voice}\x1f{speed:.3f}\x1f{volume}\x1f{audio_filter}\x1f{text}".encode("utf-8")
    digest = hashlib.sha256(key).hexdigest()
    return TTS_CACHE_DIR / f"{digest}.mp3"


def _encode_wav_to_mp3(
    wav_path: Path,
    output_mp3: Path,
    volume: str = "+0%",
    audio_filter: str = "",
) -> None:
    """Encode synthesized WAV to stereo 44.1 kHz MP3 with optional volume gain and distant_echo filter."""
    filters: list[str] = []
    if audio_filter == "distant_echo":
        filters.append("highpass=f=220,lowpass=f=1350,aecho=0.8:0.7:180|340:0.42|0.25,volume=0.85")
    elif audio_filter:
        filters.append(audio_filter)
    vol_factor = _parse_volume_factor(volume)
    if abs(vol_factor - 1.0) > 0.005:
        filters.append(f"volume={vol_factor:.3f}")
    cmd = ["ffmpeg", "-y", "-i", str(wav_path)]
    if filters:
        cmd.extend(["-af", ",".join(filters)])
    cmd.extend(
        [
            "-ar", str(AUDIO_SAMPLE_RATE),
            "-ac", str(AUDIO_CHANNELS),
            "-c:a", "libmp3lame",
            "-b:a", AUDIO_BITRATE,
            str(output_mp3),
        ]
    )
    run_cmd(cmd)


def _save_gtts_fallback(text: str, output_mp3: Path, volume: str = "+0%", audio_filter: str = "") -> bool:
    """Last-resort emergency gTTS fallback if Kokoro-82M fails or is unavailable."""
    try:
        from gtts import gTTS
    except ImportError:
        return False
    tmp_raw = output_mp3.with_suffix(".gtts.mp3")
    gTTS(text=text, lang="en").save(str(tmp_raw))
    if not tmp_raw.is_file() or tmp_raw.stat().st_size == 0:
        return False
    try:
        _encode_wav_to_mp3(tmp_raw, output_mp3, volume=volume, audio_filter=audio_filter)
    finally:
        tmp_raw.unlink(missing_ok=True)
    return output_mp3.is_file() and output_mp3.stat().st_size > 0


def generate_tts(
    text: str,
    voice: str,
    output_mp3: Path,
    speed: float = 1.0,
    volume: str = "+0%",
    audio_filter: str = "",
) -> float:
    """Generate expressive MP3 voiceover via Kokoro-82M (with gTTS emergency fallback) and return duration."""
    output_mp3.parent.mkdir(parents=True, exist_ok=True)
    TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    k_voice = _resolve_kokoro_voice(voice)
    k_speed = max(0.5, min(1.8, float(speed)))
    spoken_text = _prepare_kokoro_text(text)
    cache_file = _tts_cache_path(
        text=spoken_text,
        voice=k_voice,
        speed=k_speed,
        volume=volume,
        audio_filter=audio_filter,
    )

    if cache_file.is_file() and cache_file.stat().st_size > 0:
        shutil.copy2(cache_file, output_mp3)
        print(f"  [TTS Cache HIT] kokoro:{k_voice} ({len(spoken_text)} chars)", flush=True)
        return ffprobe_duration(output_mp3)

    try:
        import soundfile as sf

        kokoro = _get_kokoro_engine()
        lang = "en-gb" if k_voice.startswith("b") else "en-us"
        samples, sr = kokoro.create(spoken_text, voice=k_voice, speed=k_speed, lang=lang)
        if samples is None or len(samples) == 0:
            raise RuntimeError("kokoro-onnx returned empty audio")
        tmp_wav = output_mp3.with_suffix(".kokoro.wav")
        try:
            sf.write(str(tmp_wav), np.asarray(samples, dtype=np.float32), int(sr or KOKORO_SAMPLE_RATE))
            _encode_wav_to_mp3(tmp_wav, output_mp3, volume=volume, audio_filter=audio_filter)
        finally:
            tmp_wav.unlink(missing_ok=True)
        if not output_mp3.is_file() or output_mp3.stat().st_size == 0:
            raise RuntimeError("FFmpeg produced an empty MP3 from kokoro-onnx WAV")
        tmp_cache = cache_file.with_suffix(".tmp")
        shutil.copy2(output_mp3, tmp_cache)
        tmp_cache.replace(cache_file)
        return ffprobe_duration(output_mp3)
    except Exception as exc:
        print(f"  [Kokoro Error] {k_voice} failed ({type(exc).__name__}: {exc}); trying gTTS fallback...", flush=True)
        if _save_gtts_fallback(text=spoken_text, output_mp3=output_mp3, volume=volume, audio_filter=audio_filter):
            tmp_cache = cache_file.with_suffix(".tmp")
            shutil.copy2(output_mp3, tmp_cache)
            tmp_cache.replace(cache_file)
            print("  [TTS Fallback] gTTS emergency synthesis succeeded.", flush=True)
            return ffprobe_duration(output_mp3)
        raise RuntimeError(f"Kokoro-82M failed for voice '{k_voice}' and gTTS fallback unavailable: {exc}") from exc


def format_ass_time(seconds: float) -> str:
    """Format seconds as ASS timestamp H:MM:SS.cc."""
    total_cs = max(0, round(seconds * 100))
    hours, rem = divmod(total_cs, 360000)
    minutes, rem = divmod(rem, 6000)
    secs, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def escape_ass_text(text: str) -> str:
    """Escape special ASS control characters."""
    return text.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")


def write_timed_dialogue_ass(
    ass_path: Path,
    events: list[tuple[float, float, str | None, str]],
    width: int,
    height: int,
) -> None:
    """Write a stylized yellow/white anime ASS subtitle file for one or more timed lines."""
    font_size = max(28, round(height * 0.048))
    margin_v = max(28, round(height * 0.055))
    margin_h = max(40, round(width * 0.05))

    dialogue_rows: list[str] = []
    for start_s, end_s, speaker, text in events:
        wrapped_lines = textwrap.wrap(text.strip(), width=52) or [text.strip()]
        escaped_body = r"\N".join(escape_ass_text(line) for line in wrapped_lines)
        if speaker:
            speaker_tag = rf"{{\c&H0000D4FF&\b1}}{escape_ass_text(speaker.strip())}:{{\r}} "
            subtitle_text = f"{speaker_tag}{escaped_body}"
        else:
            subtitle_text = rf"{{\c&H0000E6FF&\b1}}{escaped_body}"
        dialogue_rows.append(
            f"Dialogue: 0,{format_ass_time(start_s)},{format_ass_time(end_s)},AnimeSub,,0,0,0,,{subtitle_text}"
        )

    ass_content = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: AnimeSub,DejaVu Sans,{font_size},&H00FFFFFF&,&H0000D4FF&,&H00000000&,&H80000000&,-1,0,0,0,100,100,0.4,0,1,3.2,1.6,2,{margin_h},{margin_h},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
{chr(10).join(dialogue_rows)}
"""
    ass_path.write_text(ass_content, encoding="utf-8")


def write_dialogue_ass(
    ass_path: Path,
    dialogue: str,
    duration: float,
    width: int,
    height: int,
    speaker: str | None = None,
) -> None:
    """Write a stylized yellow/white anime subtitle ASS file for a single line."""
    write_timed_dialogue_ass(
        ass_path=ass_path,
        events=[(0.0, duration, speaker, dialogue)],
        width=width,
        height=height,
    )


def _parse_speed(item: dict[str, Any]) -> float:
    """Parse explicit Kokoro speed (or derive cleanly from legacy voice_rate '+15%')."""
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


def _extract_dialogue_lines(scene: dict[str, Any]) -> list[dict[str, Any]]:
    """Return normalized list of Kokoro dialogue line dicts (supports speed/volume & audio_filter)."""
    raw_lines = scene.get("dialogue_lines")
    if isinstance(raw_lines, list) and raw_lines:
        lines: list[dict[str, Any]] = []
        for item in raw_lines:
            text = str(item.get("text") or item.get("dialogue") or "").strip()
            if not text:
                continue
            af = str(item.get("audio_filter") or ("distant_echo" if item.get("distant") else "")).strip()
            lines.append(
                {
                    "speaker": str(item.get("speaker") or "").strip(),
                    "voice": _resolve_kokoro_voice(str(item.get("voice") or DEFAULT_VOICE)),
                    "text": text,
                    "speed": _parse_speed(item),
                    "volume": str(item.get("voice_volume") or item.get("volume") or "+0%").strip(),
                    "audio_filter": af,
                }
            )
        return lines

    single_text = str(scene.get("dialogue", "")).strip()
    if single_text:
        af = str(scene.get("audio_filter") or ("distant_echo" if scene.get("distant") else "")).strip()
        return [
            {
                "speaker": str(scene.get("speaker") or "").strip(),
                "voice": _resolve_kokoro_voice(str(scene.get("voice") or DEFAULT_VOICE)),
                "text": single_text,
                "speed": _parse_speed(scene),
                "volume": str(scene.get("voice_volume") or scene.get("volume") or "+0%").strip(),
                "audio_filter": af,
            }
        ]
    return []


def synthesize_scene_lines(
    scene_id: str,
    lines: list[dict[str, Any]],
    episode_dir: Path,
    work_dir: Path,
    line_pause_override: float | None = None,
) -> tuple[Path, list[tuple[float, float, str | None, str]], float]:
    """Synthesize 1+ Kokoro-82M dialogue lines into a single scene MP3 and return timed ASS events."""
    audio_dir = (episode_dir / "audio").resolve()
    audio_dir.mkdir(parents=True, exist_ok=True)
    events: list[tuple[float, float, str | None, str]] = []

    if len(lines) == 1:
        line = lines[0]
        audio_mp3 = audio_dir / f"{scene_id}.mp3"
        print(
            f"[{scene_id}] Kokoro ({line['voice']}, speed={line['speed']:.2f}, vol={line['volume']}"
            f"{', filter=' + line['audio_filter'] if line['audio_filter'] else ''})"
        )
        dur = generate_tts(
            text=line["text"],
            voice=line["voice"],
            output_mp3=audio_mp3,
            speed=float(line["speed"]),
            volume=line["volume"],
            audio_filter=line["audio_filter"],
        )
        events.append((0.0, dur + DIALOGUE_TAIL_PADDING, line["speaker"] or None, line["text"]))
        return audio_mp3, events, dur

    part_paths: list[Path] = []
    pause_s = float(line_pause_override) if line_pause_override is not None else LINE_PAUSE_S
    cursor = 0.0
    for i, line in enumerate(lines, start=1):
        part_mp3 = audio_dir / f"{scene_id}_line{i}.mp3"
        print(
            f"[{scene_id}:{i}] Kokoro ({line['voice']}, speed={line['speed']:.2f}, vol={line['volume']}"
            f"{', filter=' + line['audio_filter'] if line['audio_filter'] else ''})"
        )
        dur = generate_tts(
            text=line["text"],
            voice=line["voice"],
            output_mp3=part_mp3,
            speed=float(line["speed"]),
            volume=line["volume"],
            audio_filter=line["audio_filter"],
        )
        part_paths.append(part_mp3)
        end_s = cursor + dur
        events.append((cursor, end_s + (0.08 if i < len(lines) else DIALOGUE_TAIL_PADDING), line["speaker"] or None, line["text"]))
        cursor = end_s + (pause_s if i < len(lines) else 0.0)

    combined_mp3 = audio_dir / f"{scene_id}.mp3"
    cmd = ["ffmpeg", "-y"]
    filter_parts: list[str] = []
    concat_labels: list[str] = []
    for i, part in enumerate(part_paths):
        cmd.extend(["-i", str(part)])
        delay_ms = round(pause_s * 1000) if i < len(part_paths) - 1 else 0
        if delay_ms > 0:
            filter_parts.append(
                f"[{i}:a]aresample={AUDIO_SAMPLE_RATE},aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"apad=pad_dur={pause_s:.3f}[p{i}]"
            )
        else:
            filter_parts.append(
                f"[{i}:a]aresample={AUDIO_SAMPLE_RATE},aformat=sample_fmts=fltp:channel_layouts=stereo[p{i}]"
            )
        concat_labels.append(f"[p{i}]")
    filter_parts.append(f"{''.join(concat_labels)}concat=n={len(part_paths)}:v=0:a=1[aout]")
    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[aout]",
            "-c:a",
            "libmp3lame",
            "-b:a",
            AUDIO_BITRATE,
            str(combined_mp3),
        ]
    )
    run_cmd(cmd, cwd=work_dir)
    return combined_mp3, events, ffprobe_duration(combined_mp3)


def crop_black_borders_to_temp(
    panel_path: Path,
    work_dir: Path,
    scene_id: str,
    is_end_card: bool = False,
) -> Path:
    """Strip baked-in black letterbox/pillarbox borders so panels render full-bleed 16:9."""
    if is_end_card:
        return panel_path
    with Image.open(panel_path) as im:
        rgb = im.convert("RGB")
        arr = np.asarray(rgb)
        h, w = arr.shape[:2]
        mask_rows = np.mean(np.max(arr, axis=2) > 10, axis=1) > 0.05
        mask_cols = np.mean(np.max(arr, axis=2) > 10, axis=0) > 0.05
        ys = np.where(mask_rows)[0]
        xs = np.where(mask_cols)[0]
        if len(ys) < 40 or len(xs) < 40:
            return panel_path
        top, bot = int(ys[0]), h - 1 - int(ys[-1])
        left, right = int(xs[0]), w - 1 - int(xs[-1])
        if max(top, bot, left, right) < 8:
            return panel_path
        inset = 2
        x0 = min(w - 1, int(xs[0]) + (inset if left >= 8 else 0))
        y0 = min(h - 1, int(ys[0]) + (inset if top >= 8 else 0))
        x1 = max(x0 + 1, int(xs[-1]) + 1 - (inset if right >= 8 else 0))
        y1 = max(y0 + 1, int(ys[-1]) + 1 - (inset if bot >= 8 else 0))
        out_png = work_dir / f"crop_{scene_id}.png"
        rgb.crop((x0, y0, x1, y1)).save(out_png)
        return out_png


def render_dialogue_scene(
    scene: dict[str, Any],
    episode_dir: Path,
    work_dir: Path,
    output_mp4: Path,
    width: int,
    height: int,
    fps: int,
) -> None:
    """Render a full-bleed 16:9 static or dialogue panel with direct anime cuts (zero zoompan) and subtitles."""
    scene_id = scene["id"]
    panel_name = scene["panel"]
    raw_panel_path = (episode_dir / "panels" / panel_name).resolve()
    if not raw_panel_path.is_file():
        raise FileNotFoundError(f"Missing panel for '{scene_id}': {raw_panel_path}")

    is_end_card = bool(scene.get("is_end_card", False))
    panel_path = crop_black_borders_to_temp(raw_panel_path, work_dir, scene_id, is_end_card=is_end_card)
    lines = _extract_dialogue_lines(scene)

    if is_end_card:
        framing = (
            f"scale={width}:{height}:flags=lanczos:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black"
        )
    else:
        framing = (
            f"scale={width}:{height}:flags=lanczos:force_original_aspect_ratio=increase,"
            f"crop={width}:{height}"
        )

    if lines:
        line_pause_opt = float(scene["line_pause"]) if scene.get("line_pause") is not None else None
        audio_mp3, events, tts_duration = synthesize_scene_lines(
            scene_id, lines, episode_dir, work_dir, line_pause_override=line_pause_opt
        )
        scene_duration = max(float(scene.get("min_duration", 0.0)), tts_duration + DIALOGUE_TAIL_PADDING)
        ass_filename = f"{scene_id}.ass"
        write_timed_dialogue_ass(work_dir / ass_filename, events, width, height)
        vf = f"{framing},ass={ass_filename},setsar=1,format=yuv420p,setpts=PTS-STARTPTS"
        audio_inputs = ["-i", str(audio_mp3)]
        audio_filter = ["-af", "apad,asetpts=PTS-STARTPTS"]
        print(f"[{scene_id}] Rendering dialogue cut ({scene_duration:.2f}s, {len(lines)} line(s))")
    else:
        scene_duration = float(scene.get("duration", DEFAULT_SILENT_DURATION))
        vf = f"{framing},setsar=1,format=yuv420p,setpts=PTS-STARTPTS"
        audio_inputs = [
            "-f",
            "lavfi",
            "-i",
            f"anullsrc=channel_layout=stereo:sample_rate={AUDIO_SAMPLE_RATE}",
        ]
        audio_filter = ["-af", "asetpts=PTS-STARTPTS"]
        print(f"[{scene_id}] Rendering static direct cut ({scene_duration:.2f}s, silent)")

    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-loop",
            "1",
            "-i",
            str(panel_path),
            *audio_inputs,
            "-vf",
            vf,
            *audio_filter,
            "-t",
            f"{scene_duration:.3f}",
            "-r",
            str(fps),
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "slow",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            AUDIO_BITRATE,
            "-ar",
            str(AUDIO_SAMPLE_RATE),
            "-ac",
            str(AUDIO_CHANNELS),
            "-movflags",
            "+faststart",
            str(output_mp4.resolve()),
        ],
        cwd=work_dir,
    )


def render_zoom_trigger_scene(
    scene: dict[str, Any],
    episode_dir: Path,
    work_dir: Path,
    output_mp4: Path,
    width: int,
    height: int,
    fps: int,
) -> None:
    """Legacy zoom_trigger scenes now render as crisp full-bleed direct anime cuts (zero zoom)."""
    cut_scene = dict(scene)
    cut_scene["duration"] = float(scene.get("duration", 0.9))
    render_dialogue_scene(cut_scene, episode_dir, work_dir, output_mp4, width, height, fps)


def detect_video_crop_filter(
    clip_path: Path,
    work_dir: Path,
    scene_id: str,
    seek_s: float = 0.0,
) -> str:
    """Detect baked-in black letterbox/pillarbox bars in a video clip and return an FFmpeg crop= filter."""
    probe_png = work_dir / f"vprobe_{scene_id}.png"
    cmd = ["ffmpeg", "-y"]
    if seek_s > 0:
        cmd.extend(["-ss", f"{seek_s:.3f}"])
    cmd.extend(["-i", str(clip_path), "-frames:v", "1", str(probe_png)])
    try:
        run_cmd(cmd)
        if not probe_png.is_file():
            return ""
        with Image.open(probe_png) as im:
            arr = np.asarray(im.convert("RGB"))
        h, w = arr.shape[:2]
        mask_rows = np.mean(np.max(arr, axis=2) > 14, axis=1) > 0.05
        mask_cols = np.mean(np.max(arr, axis=2) > 14, axis=0) > 0.05
        ys = np.where(mask_rows)[0]
        xs = np.where(mask_cols)[0]
        if len(ys) < 40 or len(xs) < 40:
            return ""
        top, bot = int(ys[0]), h - 1 - int(ys[-1])
        left, right = int(xs[0]), w - 1 - int(xs[-1])
        if max(top, bot, left, right) < 8:
            return ""
        inset = 2
        x0 = min(w - 2, int(xs[0]) + (inset if left >= 8 else 0))
        y0 = min(h - 2, int(ys[0]) + (inset if top >= 8 else 0))
        cw = max(2, int(xs[-1]) + 1 - (inset if right >= 8 else 0) - x0)
        ch = max(2, int(ys[-1]) + 1 - (inset if bot >= 8 else 0) - y0)
        return f"crop={cw}:{ch}:{x0}:{y0},"
    except Exception:
        return ""
    finally:
        if probe_png.exists():
            try:
                probe_png.unlink()
            except OSError:
                pass


def _resolve_scene_clip_path(scene: dict[str, Any], episode_dir: Path) -> tuple[Path | None, bool]:
    """Resolve pre-generated clip path -> (path, is_full_motion_clip_file).

    Priority:
      1. scene['clip_file'] -> episodes/<ep>/clips/<name> (or repo-relative path)
      2. scene['fight_file'] / scene['clip'] -> episodes/<ep>/fights/<name> (or clips/)
    """
    raw_cf = scene.get("clip_file")
    if raw_cf:
        ref = str(raw_cf).strip()
        for cand in (episode_dir / "clips" / ref, episode_dir / ref, REPO_ROOT / ref, Path(ref)):
            if cand.is_file():
                return cand.resolve(), True

    raw_legacy = scene.get("fight_file") or scene.get("clip")
    if raw_legacy:
        ref = str(raw_legacy).strip()
        for cand in (episode_dir / "fights" / ref, episode_dir / "clips" / ref, REPO_ROOT / ref, Path(ref)):
            if cand.is_file():
                return cand.resolve(), False

    return None, False


def render_clip_with_optional_dialogue(
    scene: dict[str, Any],
    clip_path: Path,
    episode_dir: Path,
    work_dir: Path,
    output_mp4: Path,
    width: int,
    height: int,
    fps: int,
    is_action: bool,
) -> None:
    """Render a full-motion clip_file cleanly (exact audio-matched duration on dialogue, 1.35x on action)."""
    scene_id = scene["id"]
    lines = _extract_dialogue_lines(scene)
    raw_duration = ffprobe_duration(clip_path)
    requested_trim = max(0.0, float(scene.get("trim_start", 0.0)))
    effective_trim = requested_trim if requested_trim < max(0.0, raw_duration - 0.25) else 0.0

    explicit_crop = str(scene.get("crop") or "").strip()
    crop_prefix = (
        f"crop={explicit_crop},"
        if explicit_crop
        else detect_video_crop_filter(clip_path, work_dir, scene_id, seek_s=effective_trim)
    )
    framing = (
        f"{crop_prefix}"
        f"scale={width}:{height}:flags=lanczos:force_original_aspect_ratio=increase,"
        f"crop={width}:{height}"
    )

    if lines:
        # Dialogue clip_file: exact audio-matched duration at natural 1.0x speed + bottom-center subtitles.
        line_pause_opt = float(scene["line_pause"]) if scene.get("line_pause") is not None else None
        audio_mp3, events, tts_duration = synthesize_scene_lines(
            scene_id, lines, episode_dir, work_dir, line_pause_override=line_pause_opt
        )
        scene_duration = max(float(scene.get("min_duration", 0.0)), tts_duration + DIALOGUE_TAIL_PADDING)
        ass_filename = f"{scene_id}.ass"
        write_timed_dialogue_ass(work_dir / ass_filename, events, width, height)
        vf = f"{framing},fps={fps},ass={ass_filename},setsar=1,format=yuv420p,setpts=PTS-STARTPTS"

        cmd = ["ffmpeg", "-y", "-stream_loop", "-1"]
        if effective_trim > 0:
            cmd.extend(["-ss", f"{effective_trim:.3f}"])
        cmd.extend(
            [
                "-i", str(clip_path),
                "-i", str(audio_mp3),
                "-map", "0:v:0",
                "-map", "1:a:0",
                "-vf", vf,
                "-af", "apad,asetpts=PTS-STARTPTS",
                "-t", f"{scene_duration:.3f}",
                "-r", str(fps),
                "-c:v", "libx264", "-crf", "18", "-preset", "slow", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", AUDIO_BITRATE,
                "-ar", str(AUDIO_SAMPLE_RATE), "-ac", str(AUDIO_CHANNELS),
                "-movflags", "+faststart",
                str(output_mp4.resolve()),
            ]
        )
        print(f"[{scene_id}] Rendering dialogue clip_file '{clip_path.name}' ({scene_duration:.2f}s, 1.0x)")
        run_cmd(cmd, cwd=work_dir)
        return

    # Silent / action clip_file: 1.35x natural anime speed on action, 1.0x on calm/environment clips.
    speed_factor = FIGHT_SPEED_PTS_FACTOR if is_action else 1.0
    raw_end = float(scene["trim_end"]) if scene.get("trim_end") is not None else raw_duration
    effective_end = min(raw_duration, max(effective_trim + 0.25, raw_end))
    active_raw_dur = max(0.2, effective_end - effective_trim)
    scaled_duration = max(0.2, active_raw_dur * speed_factor)
    clip_duration = min(scaled_duration, float(scene["duration"])) if scene.get("duration") else scaled_duration
    clip_has_audio = has_audio_stream(clip_path)

    vf = (
        f"{framing},"
        f"setpts=PTS-STARTPTS,setpts={speed_factor}*PTS,"
        f"fps={fps},setsar=1,format=yuv420p"
    )
    cmd = ["ffmpeg", "-y"]
    if effective_trim > 0:
        cmd.extend(["-ss", f"{effective_trim:.3f}"])
    if effective_end < raw_duration - 0.01:
        cmd.extend(["-to", f"{effective_end:.3f}"])
    cmd.extend(["-i", str(clip_path)])

    if clip_has_audio:
        af = f"asetpts=PTS-STARTPTS,atempo={1.0 / speed_factor:.4f}" if is_action else "asetpts=PTS-STARTPTS"
        cmd.extend(["-map", "0:v:0", "-map", "0:a:0", "-af", af])
    else:
        cmd.extend(
            [
                "-f", "lavfi", "-i", f"anullsrc=channel_layout=stereo:sample_rate={AUDIO_SAMPLE_RATE}",
                "-map", "0:v:0", "-map", "1:a:0", "-af", "asetpts=PTS-STARTPTS",
            ]
        )

    cmd.extend(
        [
            "-vf", vf,
            "-t", f"{clip_duration:.3f}",
            "-r", str(fps),
            "-c:v", "libx264", "-crf", "18", "-preset", "slow", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", AUDIO_BITRATE,
            "-ar", str(AUDIO_SAMPLE_RATE), "-ac", str(AUDIO_CHANNELS),
            "-movflags", "+faststart",
            str(output_mp4.resolve()),
        ]
    )
    print(
        f"[{scene_id}] Rendering clip_file '{clip_path.name}' "
        f"(speed={1.0 / speed_factor:.2f}x, dur={clip_duration:.2f}s, action={is_action})"
    )
    run_cmd(cmd, cwd=work_dir)


def render_fight_scene(
    scene: dict[str, Any],
    episode_dir: Path,
    work_dir: Path,
    output_mp4: Path,
    width: int,
    height: int,
    fps: int,
) -> None:
    """Normalize an animated fight clip MP4 at ~1.35x speed with exact trim_start/trim_end and full-bleed crop."""
    scene_id = scene["id"]
    clip_name = scene["clip"]
    clip_path = (episode_dir / "fights" / clip_name).resolve()
    if not clip_path.is_file():
        raise FileNotFoundError(f"Missing fight clip for '{scene_id}': {clip_path}")

    raw_duration = ffprobe_duration(clip_path)
    requested_trim = max(0.0, float(scene.get("trim_start", FIGHT_TRIM_START)))
    effective_trim = requested_trim if requested_trim < max(0.0, raw_duration - 0.25) else 0.0
    raw_end = float(scene["trim_end"]) if scene.get("trim_end") is not None else raw_duration
    effective_end = min(raw_duration, max(effective_trim + 0.25, raw_end))
    active_raw_dur = max(0.2, effective_end - effective_trim)
    scaled_duration = max(0.2, active_raw_dur * FIGHT_SPEED_PTS_FACTOR)
    clip_duration = (
        min(scaled_duration, float(scene["duration"]))
        if scene.get("duration")
        else scaled_duration
    )
    clip_has_audio = has_audio_stream(clip_path)

    explicit_crop = str(scene.get("crop") or "").strip()
    crop_prefix = (
        f"crop={explicit_crop},"
        if explicit_crop
        else detect_video_crop_filter(clip_path, work_dir, scene_id, seek_s=effective_trim)
    )

    vf = (
        f"{crop_prefix}"
        f"scale={width}:{height}:flags=lanczos:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},"
        f"setpts=PTS-STARTPTS,setpts={FIGHT_SPEED_PTS_FACTOR}*PTS,"
        f"fps={fps},setsar=1,format=yuv420p"
    )

    cmd = ["ffmpeg", "-y"]
    if effective_trim > 0:
        cmd.extend(["-ss", f"{effective_trim:.3f}"])
    if effective_end < raw_duration - 0.01:
        cmd.extend(["-to", f"{effective_end:.3f}"])
    cmd.extend(["-i", str(clip_path)])

    if clip_has_audio:
        cmd.extend(
            [
                "-map",
                "0:v:0",
                "-map",
                "0:a:0",
                "-af",
                f"asetpts=PTS-STARTPTS,atempo={FIGHT_AUDIO_TEMPO:.4f}",
            ]
        )
    else:
        cmd.extend(
            [
                "-f",
                "lavfi",
                "-i",
                f"anullsrc=channel_layout=stereo:sample_rate={AUDIO_SAMPLE_RATE}",
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-af",
                "asetpts=PTS-STARTPTS",
            ]
        )

    cmd.extend(
        [
            "-vf",
            vf,
            "-t",
            f"{clip_duration:.3f}",
            "-r",
            str(fps),
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "slow",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            AUDIO_BITRATE,
            "-ar",
            str(AUDIO_SAMPLE_RATE),
            "-ac",
            str(AUDIO_CHANNELS),
            "-movflags",
            "+faststart",
            str(output_mp4.resolve()),
        ]
    )

    print(
        f"[{scene_id}] Rendering fight clip '{clip_name}' "
        f"(trim={effective_trim:.3f}s..{effective_end:.3f}s, speed={FIGHT_AUDIO_TEMPO:.2f}x, "
        f"dur={clip_duration:.2f}s, audio={clip_has_audio})"
    )
    run_cmd(cmd)


def merge_zoom_into_fight(
    zoom_mp4: Path,
    fight_mp4: Path,
    merged_mp4: Path,
    fps: int,
) -> None:
    """Join a zoom_trigger directly into a fight clip using a 0.2s zoomin xfade."""
    dur_a = ffprobe_duration(zoom_mp4)
    dur_b = ffprobe_duration(fight_mp4)
    xfade_dur = min(ZOOM_FIGHT_XFADE_DURATION, dur_a * 0.5, dur_b * 0.5)
    offset = max(0.0, dur_a - xfade_dur)

    filter_complex = (
        f"[0:v]fps={fps},settb=AVTB,format=yuv420p,setsar=1[v0];"
        f"[1:v]fps={fps},settb=AVTB,format=yuv420p,setsar=1[v1];"
        f"[v0][v1]xfade=transition=zoomin:duration={xfade_dur:.3f}:offset={offset:.3f}[v];"
        f"[0:a]aresample={AUDIO_SAMPLE_RATE},aformat=sample_fmts=fltp:channel_layouts=stereo[a0];"
        f"[1:a]aresample={AUDIO_SAMPLE_RATE},aformat=sample_fmts=fltp:channel_layouts=stereo[a1];"
        f"[a0][a1]acrossfade=d={xfade_dur:.3f}:c1=tri:c2=tri[a]"
    )

    print(
        f"Joining zoom_trigger -> fight via xfade "
        f"(transition=zoomin, d={xfade_dur:.2f}s, offset={offset:.2f}s)"
    )
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(zoom_mp4.resolve()),
            "-i",
            str(fight_mp4.resolve()),
            "-filter_complex",
            filter_complex,
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-r",
            str(fps),
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "slow",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            AUDIO_BITRATE,
            "-ar",
            str(AUDIO_SAMPLE_RATE),
            "-ac",
            str(AUDIO_CHANNELS),
            "-movflags",
            "+faststart",
            str(merged_mp4.resolve()),
        ]
    )


def concatenate_scenes(scene_mp4s: list[Path], work_dir: Path, final_mp4: Path, fps: int) -> None:
    """Concatenate normalized scene MP4s into the final episode video."""
    if not scene_mp4s:
        raise ValueError("No scenes rendered to concatenate.")

    concat_list = work_dir / "concat_list.txt"
    lines = []
    for path in scene_mp4s:
        escaped = str(path.resolve()).replace("\\", "/").replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

    final_mp4.parent.mkdir(parents=True, exist_ok=True)
    print(f"Merging {len(scene_mp4s)} scene(s) -> {final_mp4}")
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list.resolve()),
            "-r",
            str(fps),
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "slow",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            AUDIO_BITRATE,
            "-ar",
            str(AUDIO_SAMPLE_RATE),
            "-ac",
            str(AUDIO_CHANNELS),
            "-movflags",
            "+faststart",
            str(final_mp4.resolve()),
        ]
    )


def export_vertical_short(scene_mp4: Path, short_mp4: Path, fps: int) -> None:
    """Create a 1080x1920 (9:16) vertical blurred-background stack short."""
    short_mp4.parent.mkdir(parents=True, exist_ok=True)
    filter_complex = (
        f"[0:v]split=2[bg][fg];"
        f"[bg]scale={SHORT_WIDTH}:{SHORT_HEIGHT}:force_original_aspect_ratio=increase,"
        f"crop={SHORT_WIDTH}:{SHORT_HEIGHT},boxblur=20:5,eq=brightness=-0.08[bg_blur];"
        f"[fg]scale={SHORT_WIDTH}:{SHORT_HEIGHT}:flags=lanczos:force_original_aspect_ratio=decrease[fg_scaled];"
        f"[bg_blur][fg_scaled]overlay=(W-w)/2:(H-h)/2,setsar=1,format=yuv420p[v]"
    )
    print(f"Exporting 9:16 short -> {short_mp4}")
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(scene_mp4.resolve()),
            "-filter_complex",
            filter_complex,
            "-map",
            "[v]",
            "-map",
            "0:a:0",
            "-r",
            str(fps),
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "slow",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            AUDIO_BITRATE,
            "-ar",
            str(AUDIO_SAMPLE_RATE),
            "-ac",
            str(AUDIO_CHANNELS),
            "-shortest",
            "-movflags",
            "+faststart",
            str(short_mp4.resolve()),
        ]
    )


def resolve_ambience_spec(scene: dict[str, Any], has_dialogue: bool) -> tuple[str, Path, float] | None:
    """Resolve optional scene environmental ambience loop -> (key, path, ducked_vol)."""
    raw = scene.get("ambience")
    if not raw:
        return None
    key = str(raw).strip().lower()
    if key in ("none", "null", "off"):
        return None
    if key in AMBIENCE_FILES:
        fname, vol_dlg, vol_sil = AMBIENCE_FILES[key]
        amb_path = (AMB_DIR / fname).resolve()
        default_vol = vol_dlg if has_dialogue else vol_sil
    else:
        amb_path = (AMB_DIR / (key if key.endswith(".mp3") else f"{key}.mp3")).resolve()
        default_vol = 0.09 if has_dialogue else 0.16
    if not amb_path.is_file():
        print(f"[Audio] Warning: ambience '{key}' not found at {amb_path}; skipping.", flush=True)
        return None
    vol = float(scene.get("ambience_volume", default_vol))
    return key, amb_path, vol


def resolve_bgm_spec(scene: dict[str, Any], has_dialogue: bool) -> tuple[str, Path, float] | None:
    """Resolve optional scene BGM name with automatic ducking (10%-12% under dialogue)."""
    raw = scene.get("bgm")
    if not raw:
        return None
    key = str(raw).strip().lower()
    if key in ("none", "null", "off"):
        return None
    if key in BGM_TRACKS:
        fname, vol_dlg, vol_sil = BGM_TRACKS[key]
        bgm_path = (BGM_DIR / fname).resolve()
        default_vol = vol_dlg if has_dialogue else vol_sil
    else:
        bgm_path = (BGM_DIR / (key if key.endswith(".mp3") else f"{key}.mp3")).resolve()
        default_vol = 0.11 if has_dialogue else 0.20
    if not bgm_path.is_file():
        print(f"[Audio] Warning: BGM '{key}' not found at {bgm_path}; skipping BGM.", flush=True)
        return None
    vol = float(scene.get("bgm_volume", default_vol))
    return key, bgm_path, vol


def resolve_sfx_list(scene: dict[str, Any]) -> list[tuple[str, Path, float, float]]:
    """Resolve optional scene SFX string or list -> [(name, path, volume, delay_s), ...]."""
    raw = scene.get("sfx")
    if not raw:
        return []
    items = raw if isinstance(raw, list) else [raw]
    default_vol = float(scene.get("sfx_volume", DEFAULT_SFX_VOLUME))
    default_delay = float(scene.get("sfx_delay", 0.0))

    resolved: list[tuple[str, Path, float, float]] = []
    for item in items:
        if not item:
            continue
        if isinstance(item, dict):
            name = str(item.get("name", "")).strip().lower()
            vol = float(item.get("volume", default_vol))
            delay_s = max(0.0, float(item.get("delay", default_delay)))
        else:
            name = str(item).strip().lower()
            vol = default_vol
            delay_s = max(0.0, default_delay)
        if not name or name in ("none", "null"):
            continue
        fname = SFX_FILES.get(name, name if name.endswith(".wav") else f"{name}.wav")
        sfx_path = (SFX_DIR / fname).resolve()
        if not sfx_path.is_file():
            print(f"[Audio] Warning: SFX '{name}' not found at {sfx_path}; skipping.", flush=True)
            continue
        resolved.append((name, sfx_path, vol, delay_s))
    return resolved


def mix_scene_sfx(
    scene_mp4: Path,
    output_mp4: Path,
    scene: dict[str, Any],
) -> Path:
    """Mix only one-shot SFX onto a scene MP4 (ambience and BGM are mixed continuously across the full timeline)."""
    sfx_list = resolve_sfx_list(scene)
    scene_id = scene["id"]
    if not sfx_list:
        return scene_mp4

    scene_dur = ffprobe_duration(scene_mp4)
    cmd: list[str] = ["ffmpeg", "-y", "-i", str(scene_mp4.resolve())]
    filter_parts: list[str] = [
        f"[0:a]aresample={AUDIO_SAMPLE_RATE},aformat=sample_fmts=fltp:channel_layouts=stereo[base]"
    ]
    mix_labels: list[str] = ["[base]"]

    for sfx_i, (sfx_name, sfx_path, sfx_vol, delay_s) in enumerate(sfx_list):
        input_idx = sfx_i + 1
        cmd.extend(["-i", str(sfx_path)])
        delay_ms = round(delay_s * 1000)
        sfx_filters = [
            f"aresample={AUDIO_SAMPLE_RATE}",
            "aformat=sample_fmts=fltp:channel_layouts=stereo",
            f"volume={sfx_vol:.3f}",
        ]
        if delay_ms > 0:
            sfx_filters.append(f"adelay={delay_ms}|{delay_ms}")
        label = f"sfx{sfx_i}"
        filter_parts.append(f"[{input_idx}:a]{','.join(sfx_filters)}[{label}]")
        mix_labels.append(f"[{label}]")
        print(f"[{scene_id}] Mixing SFX '{sfx_name}' (vol={sfx_vol:.2f}, delay={delay_s:.2f}s)")

    filter_parts.append(
        f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:normalize=0,"
        f"alimiter=limit=0.95[aout]"
    )
    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            AUDIO_BITRATE,
            "-ar",
            str(AUDIO_SAMPLE_RATE),
            "-ac",
            str(AUDIO_CHANNELS),
            "-t",
            f"{scene_dur:.3f}",
            "-movflags",
            "+faststart",
            str(output_mp4.resolve()),
        ]
    )
    run_cmd(cmd)
    return output_mp4


def _build_contiguous_spans(
    entries: list[tuple[float, float, tuple[str, Path, float] | None]],
) -> list[dict[str, Any]]:
    """Group consecutive timeline entries with identical track key into unbroken continuous spans."""
    spans: list[dict[str, Any]] = []
    for start_s, end_s, spec in entries:
        if spec is None or end_s <= start_s:
            continue
        key, path, vol = spec
        if spans and spans[-1]["key"] == key and abs(spans[-1]["end"] - start_s) < 0.05:
            spans[-1]["end"] = end_s
            spans[-1]["segments"].append((start_s, end_s, vol))
        else:
            spans.append(
                {
                    "key": key,
                    "path": path,
                    "start": start_s,
                    "end": end_s,
                    "segments": [(start_s, end_s, vol)],
                }
            )
    return spans


def _build_ducking_expr(segments: list[tuple[float, float, float]], span_start: float) -> str:
    """Build an FFmpeg eval=frame volume expression ducking cleanly per scene without restarting audio."""
    if not segments:
        return "0.11"
    # Merge adjacent segments with nearly identical volume to keep expression compact
    merged: list[tuple[float, float, float]] = []
    for s, e, v in segments:
        if merged and abs(merged[-1][2] - v) < 0.005:
            merged[-1] = (merged[-1][0], e, merged[-1][2])
        else:
            merged.append((s, e, v))
    if len(merged) == 1:
        return f"{merged[0][2]:.3f}"
    # Build nested if(between(t,rs,re),vol,...) falling back to last segment volume
    expr = f"{merged[-1][2]:.3f}"
    for s, e, v in reversed(merged[:-1]):
        rs = max(0.0, s - span_start)
        re = max(rs + 0.001, e - span_start)
        expr = f"if(between(t,{rs:.3f},{re:.3f}),{v:.3f},{expr})"
    return expr


def mix_continuous_layers(
    base_mp4: Path,
    output_mp4: Path,
    timeline: list[dict[str, Any]],
    label: str = "episode",
) -> Path:
    """Mix continuous unbroken BGM and ambience spans across the entire timeline with zero restarts per cut."""
    total_dur = ffprobe_duration(base_mp4)
    bgm_entries: list[tuple[float, float, tuple[str, Path, float] | None]] = []
    amb_entries: list[tuple[float, float, tuple[str, Path, float] | None]] = []
    cursor = 0.0
    for item in timeline:
        dur = float(item["duration"])
        bgm_entries.append((cursor, cursor + dur, item["bgm"]))
        amb_entries.append((cursor, cursor + dur, item["amb"]))
        cursor += dur

    bgm_spans = _build_contiguous_spans(bgm_entries)
    amb_spans = _build_contiguous_spans(amb_entries)
    if not bgm_spans and not amb_spans:
        return base_mp4

    cmd: list[str] = ["ffmpeg", "-y", "-i", str(base_mp4.resolve())]
    filter_parts: list[str] = [
        f"[0:a]aresample={AUDIO_SAMPLE_RATE},aformat=sample_fmts=fltp:channel_layouts=stereo[base]"
    ]
    mix_labels: list[str] = ["[base]"]
    input_idx = 1

    for kind, spans, fi_max, fo_max in (
        ("bgm", bgm_spans, BGM_FADE_IN_S, BGM_FADE_OUT_S),
        ("amb", amb_spans, AMB_FADE_IN_S, AMB_FADE_OUT_S),
    ):
        for sp_i, sp in enumerate(spans):
            span_start = float(sp["start"])
            span_dur = max(0.1, float(sp["end"]) - span_start)
            delay_ms = max(0, round(span_start * 1000))
            fade_in = min(fi_max, span_dur * 0.35)
            fade_out = min(fo_max, span_dur * 0.35)
            fade_st = max(0.0, span_dur - fade_out)
            vol_expr = _build_ducking_expr(sp["segments"], span_start)

            # Loop once from 0:00 across the ENTIRE span so music never restarts at panel cuts!
            cmd.extend(["-stream_loop", "-1", "-i", str(sp["path"])])
            chain = [
                f"atrim=0:{span_dur:.3f}",
                "asetpts=PTS-STARTPTS",
                f"aresample={AUDIO_SAMPLE_RATE}",
                "aformat=sample_fmts=fltp:channel_layouts=stereo",
                f"volume='{vol_expr}':eval=frame",
                f"afade=t=in:st=0:d={fade_in:.3f}",
                f"afade=t=out:st={fade_st:.3f}:d={fade_out:.3f}",
            ]
            if delay_ms > 0:
                chain.append(f"adelay={delay_ms}|{delay_ms}")
            tag = f"{kind}{sp_i}"
            filter_parts.append(f"[{input_idx}:a]{','.join(chain)}[{tag}]")
            mix_labels.append(f"[{tag}]")
            input_idx += 1
            print(
                f"[{label}] Continuous {kind.upper()} '{sp['key']}' "
                f"{span_start:.2f}s->{sp['end']:.2f}s ({span_dur:.2f}s, {len(sp['segments'])} scene(s))"
            )

    filter_parts.append(
        f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:normalize=0,"
        f"alimiter=limit=0.95[aout]"
    )
    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            AUDIO_BITRATE,
            "-ar",
            str(AUDIO_SAMPLE_RATE),
            "-ac",
            str(AUDIO_CHANNELS),
            "-t",
            f"{total_dur:.3f}",
            "-movflags",
            "+faststart",
            str(output_mp4.resolve()),
        ]
    )
    run_cmd(cmd)
    return output_mp4


def build_episode(storyboard_path: Path) -> None:
    """Read storyboard.json and build the episode video plus flagged shorts with continuous 3-layer audio."""
    storyboard_path = storyboard_path.resolve()
    if not storyboard_path.is_file():
        raise FileNotFoundError(f"Storyboard not found: {storyboard_path}")

    data = json.loads(storyboard_path.read_text(encoding="utf-8"))
    episode_dir = storyboard_path.parent
    episode_name = str(data.get("episode") or episode_dir.name)
    resolution = data.get("resolution") or {}
    width = int(resolution.get("width", DEFAULT_WIDTH))
    height = int(resolution.get("height", DEFAULT_HEIGHT))
    fps = int(data.get("fps", DEFAULT_FPS))
    scenes = data.get("scenes") or []
    if not scenes:
        print(f"No scenes defined in {storyboard_path}; skipping render.")
        return

    (episode_dir / "audio").mkdir(parents=True, exist_ok=True)
    shorts_dir = episode_dir / "shorts"
    shorts_dir.mkdir(parents=True, exist_ok=True)
    final_mp4 = episode_dir / f"final_{episode_name}.mp4"

    with tempfile.TemporaryDirectory(prefix=f"{episode_name}_build_") as tmp:
        work_dir = Path(tmp)
        rendered_scenes: list[Path] = []
        episode_timeline: list[dict[str, Any]] = []
        short_groups: dict[str, list[dict[str, Any]]] = {}

        for idx, scene in enumerate(scenes, start=1):
            scene_id = str(scene.get("id") or f"scene_{idx}")
            scene["id"] = scene_id
            scene_type = str(scene.get("type", "")).strip().lower()
            raw_short_id = scene.get("short_id")
            short_id = str(raw_short_id).strip() if raw_short_id else None
            raw_scene_mp4 = work_dir / f"{idx:03d}_{scene_id}.mp4"

            clip_override, is_clip_file = _resolve_scene_clip_path(scene, episode_dir)
            if is_clip_file and clip_override is not None:
                is_action = scene_type in ("fight", "action", "chase") or bool(scene.get("is_action", False))
                render_clip_with_optional_dialogue(
                    scene, clip_override, episode_dir, work_dir, raw_scene_mp4, width, height, fps, is_action=is_action
                )
            elif scene_type in ("dialogue", "static"):
                render_dialogue_scene(scene, episode_dir, work_dir, raw_scene_mp4, width, height, fps)
            elif scene_type == "zoom_trigger":
                render_zoom_trigger_scene(scene, episode_dir, work_dir, raw_scene_mp4, width, height, fps)
            elif scene_type == "fight":
                render_fight_scene(scene, episode_dir, work_dir, raw_scene_mp4, width, height, fps)
            else:
                raise ValueError(f"Unsupported scene type '{scene_type}' in scene '{scene_id}'.")

            sfx_scene_mp4 = work_dir / f"{idx:03d}_{scene_id}_sfx.mp4"
            scene_mp4 = mix_scene_sfx(raw_scene_mp4, sfx_scene_mp4, scene)
            scene_dur = ffprobe_duration(scene_mp4)
            has_dialogue = bool(_extract_dialogue_lines(scene))

            item = {
                "path": scene_mp4,
                "duration": scene_dur,
                "bgm": resolve_bgm_spec(scene, has_dialogue=has_dialogue),
                "amb": resolve_ambience_spec(scene, has_dialogue=has_dialogue),
            }
            rendered_scenes.append(scene_mp4)
            episode_timeline.append(item)

            if short_id:
                short_groups.setdefault(short_id, []).append(item)
            elif scene.get("create_short", False):
                short_mp4 = shorts_dir / f"{scene_id}_short.mp4"
                single_mix = work_dir / f"short_mix_{scene_id}.mp4"
                src = mix_continuous_layers(scene_mp4, single_mix, [item], label=scene_id)
                export_vertical_short(src, short_mp4, fps)

        for sid, items in short_groups.items():
            short_mp4 = shorts_dir / f"{sid}.mp4"
            clips = [x["path"] for x in items]
            if len(clips) == 1:
                short_base = clips[0]
            else:
                short_base = work_dir / f"short_base_{sid}.mp4"
                print(
                    f"[Short:{sid}] Stitching {len(clips)} tagged scene(s) -> {short_mp4.name}"
                )
                concatenate_scenes(clips, work_dir, short_base, fps)
            short_mixed = work_dir / f"short_mixed_{sid}.mp4"
            short_source = mix_continuous_layers(short_base, short_mixed, items, label=f"Short:{sid}")
            export_vertical_short(short_source, short_mp4, fps)

        episode_base_mp4 = work_dir / f"base_{episode_name}.mp4"
        concatenate_scenes(rendered_scenes, work_dir, episode_base_mp4, fps)
        mix_continuous_layers(episode_base_mp4, final_mp4, episode_timeline, label=episode_name)

    print(f"Done! Final episode: {final_mp4}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an anime episode from storyboard.json.")
    parser.add_argument(
        "--storyboard",
        type=Path,
        default=Path("episodes/ep01/storyboard.json"),
        help="Path to storyboard.json (default: episodes/ep01/storyboard.json)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    build_episode(args.storyboard)
    return 0


if __name__ == "__main__":
    sys.exit(main())
