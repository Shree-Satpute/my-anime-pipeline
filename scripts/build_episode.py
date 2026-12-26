#!/usr/bin/env python3
"""Automated manga-to-anime episode builder using edge-tts and ffmpeg."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any

import edge_tts

DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
DEFAULT_FPS = 30
DEFAULT_VOICE = "en-US-ChristopherNeural"
AUDIO_SAMPLE_RATE = 44100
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
BGM_DIR = REPO_ROOT / "assets" / "bgm"
SFX_DIR = REPO_ROOT / "assets" / "sfx"

BGM_TRACKS: dict[str, tuple[str, float]] = {
    "action_ost": ("action_ost.mp3", 0.18),
    "mystery": ("mystery.mp3", 0.12),
    "emotional": ("emotional.mp3", 0.12),
}
SFX_FILES: dict[str, str] = {
    "whoosh": "whoosh.wav",
    "impact_boom": "impact_boom.wav",
    "gunshot": "gunshot.wav",
    "alien_hum": "alien_hum.wav",
}
BGM_FADE_IN_S = 0.25
BGM_FADE_OUT_S = 0.45
DEFAULT_SFX_VOLUME = 0.75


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
LINE_PAUSE_S = 0.16
TTS_MAX_ATTEMPTS = 6
TTS_FALLBACK_AFTER_ATTEMPT = 4
TTS_FALLBACK_VOICE = "en-US-GuyNeural"
TTS_ALT_FALLBACK_VOICE = "en-US-ChristopherNeural"
TTS_CACHE_DIR = Path(tempfile.gettempdir()) / "my_anime_pipeline_tts_cache"


def _tts_cache_path(text: str, voice: str, rate: str, pitch: str) -> Path:
    """Return deterministic cache path keyed by text+voice+rate+pitch SHA-256 hash."""
    key = f"{voice}\x1f{rate}\x1f{pitch}\x1f{text}".encode("utf-8")
    digest = hashlib.sha256(key).hexdigest()
    return TTS_CACHE_DIR / f"{digest}.mp3"


def _save_gtts_fallback(text: str, output_mp3: Path) -> bool:
    """Best-effort gTTS fallback if Microsoft edge-tts drops all retry attempts."""
    try:
        from gtts import gTTS
    except ImportError:
        return False
    tts = gTTS(text=text, lang="en")
    tts.save(str(output_mp3))
    return output_mp3.is_file() and output_mp3.stat().st_size > 0


async def _synthesize_tts_async(
    text: str,
    voice: str,
    output_mp3: Path,
    rate: str = "+0%",
    pitch: str = "+0Hz",
) -> None:
    """Synthesize speech with caching, 6-attempt retry/backoff, and fallback voice/gTTS."""
    output_mp3.parent.mkdir(parents=True, exist_ok=True)
    TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = _tts_cache_path(text=text, voice=voice, rate=rate, pitch=pitch)

    if cache_file.is_file() and cache_file.stat().st_size > 0:
        shutil.copy2(cache_file, output_mp3)
        print(f"  [TTS Cache HIT] {voice} ({len(text)} chars)", flush=True)
        return

    last_exc: Exception | None = None
    fallback_voice = (
        TTS_FALLBACK_VOICE if voice != TTS_FALLBACK_VOICE else TTS_ALT_FALLBACK_VOICE
    )

    for attempt in range(1, TTS_MAX_ATTEMPTS + 1):
        if attempt <= TTS_FALLBACK_AFTER_ATTEMPT:
            cur_voice, cur_rate, cur_pitch = voice, rate, pitch
        else:
            cur_voice, cur_rate, cur_pitch = fallback_voice, "+0%", "+0Hz"
            print(
                f"  [TTS Fallback] Switching to {cur_voice} (attempt {attempt}/{TTS_MAX_ATTEMPTS})",
                flush=True,
            )

        try:
            if output_mp3.exists():
                output_mp3.unlink()
            communicate = edge_tts.Communicate(
                text=text,
                voice=cur_voice,
                rate=cur_rate,
                pitch=cur_pitch,
            )
            await communicate.save(str(output_mp3))
            if not output_mp3.is_file() or output_mp3.stat().st_size == 0:
                raise RuntimeError("edge-tts wrote an empty MP3 file")
            # Atomically populate temp cache for instant reuse on retries/repeats.
            tmp_cache = cache_file.with_suffix(".tmp")
            shutil.copy2(output_mp3, tmp_cache)
            tmp_cache.replace(cache_file)
            return
        except Exception as exc:
            last_exc = exc
            if output_mp3.exists():
                try:
                    output_mp3.unlink()
                except OSError:
                    pass
            wait_s = 2 * attempt  # 2s, 4s, 6s, 8s, 10s
            print(
                f"  [TTS Retry {attempt}/{TTS_MAX_ATTEMPTS}] {cur_voice} failed "
                f"({type(exc).__name__}: {exc})",
                flush=True,
            )
            if attempt < TTS_MAX_ATTEMPTS:
                print(f"  [TTS] Waiting {wait_s}s before retry...", flush=True)
                await asyncio.sleep(wait_s)

    # Final fallback: try gTTS if available so a transient Microsoft outage never aborts rendering.
    print("  [TTS Fallback] All edge-tts attempts failed; trying gTTS fallback...", flush=True)
    try:
        if _save_gtts_fallback(text=text, output_mp3=output_mp3):
            tmp_cache = cache_file.with_suffix(".tmp")
            shutil.copy2(output_mp3, tmp_cache)
            tmp_cache.replace(cache_file)
            print("  [TTS Fallback] gTTS synthesis succeeded.", flush=True)
            return
        print("  [TTS Fallback] gTTS is not installed.", flush=True)
    except Exception as gtts_exc:
        print(f"  [TTS Fallback] gTTS failed: {type(gtts_exc).__name__}: {gtts_exc}", flush=True)

    raise RuntimeError(
        f"Failed to synthesize TTS after {TTS_MAX_ATTEMPTS} edge-tts attempts "
        f"(including fallback voice '{fallback_voice}'): {last_exc}"
    ) from last_exc


def generate_tts(
    text: str,
    voice: str,
    output_mp3: Path,
    rate: str = "+0%",
    pitch: str = "+0Hz",
) -> float:
    """Generate an MP3 voiceover with edge-tts (supports rate/pitch) and return duration."""
    output_mp3.parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(
        _synthesize_tts_async(text=text, voice=voice, output_mp3=output_mp3, rate=rate, pitch=pitch)
    )
    return ffprobe_duration(output_mp3)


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


def _extract_dialogue_lines(scene: dict[str, Any]) -> list[dict[str, str]]:
    """Return normalized list of dialogue line dicts (empty list for silent panels)."""
    raw_lines = scene.get("dialogue_lines")
    if isinstance(raw_lines, list) and raw_lines:
        lines: list[dict[str, str]] = []
        for item in raw_lines:
            text = str(item.get("text") or item.get("dialogue") or "").strip()
            if not text:
                continue
            lines.append(
                {
                    "speaker": str(item.get("speaker") or "").strip(),
                    "voice": str(item.get("voice") or DEFAULT_VOICE).strip(),
                    "text": text,
                    "rate": str(item.get("rate") or "+0%").strip(),
                    "pitch": str(item.get("pitch") or "+0Hz").strip(),
                }
            )
        return lines

    single_text = str(scene.get("dialogue", "")).strip()
    if single_text:
        return [
            {
                "speaker": str(scene.get("speaker") or "").strip(),
                "voice": str(scene.get("voice") or DEFAULT_VOICE).strip(),
                "text": single_text,
                "rate": str(scene.get("rate") or "+0%").strip(),
                "pitch": str(scene.get("pitch") or "+0Hz").strip(),
            }
        ]
    return []


def synthesize_scene_lines(
    scene_id: str,
    lines: list[dict[str, str]],
    episode_dir: Path,
    work_dir: Path,
) -> tuple[Path, list[tuple[float, float, str | None, str]], float]:
    """Synthesize 1+ dialogue lines into a single scene MP3 and return timed ASS events."""
    audio_dir = (episode_dir / "audio").resolve()
    audio_dir.mkdir(parents=True, exist_ok=True)
    events: list[tuple[float, float, str | None, str]] = []

    if len(lines) == 1:
        line = lines[0]
        audio_mp3 = audio_dir / f"{scene_id}.mp3"
        print(f"[{scene_id}] TTS ({line['voice']}, rate={line['rate']}, pitch={line['pitch']})")
        dur = generate_tts(
            text=line["text"],
            voice=line["voice"],
            output_mp3=audio_mp3,
            rate=line["rate"],
            pitch=line["pitch"],
        )
        events.append((0.0, dur + DIALOGUE_TAIL_PADDING, line["speaker"] or None, line["text"]))
        return audio_mp3, events, dur

    part_paths: list[Path] = []
    cursor = 0.0
    for i, line in enumerate(lines, start=1):
        part_mp3 = audio_dir / f"{scene_id}_line{i}.mp3"
        print(f"[{scene_id}:{i}] TTS ({line['voice']}, rate={line['rate']}, pitch={line['pitch']})")
        dur = generate_tts(
            text=line["text"],
            voice=line["voice"],
            output_mp3=part_mp3,
            rate=line["rate"],
            pitch=line["pitch"],
        )
        part_paths.append(part_mp3)
        end_s = cursor + dur
        events.append((cursor, end_s + (0.08 if i < len(lines) else DIALOGUE_TAIL_PADDING), line["speaker"] or None, line["text"]))
        cursor = end_s + (LINE_PAUSE_S if i < len(lines) else 0.0)

    combined_mp3 = audio_dir / f"{scene_id}.mp3"
    cmd = ["ffmpeg", "-y"]
    filter_parts: list[str] = []
    concat_labels: list[str] = []
    for i, part in enumerate(part_paths):
        cmd.extend(["-i", str(part)])
        delay_ms = round(LINE_PAUSE_S * 1000) if i < len(part_paths) - 1 else 0
        if delay_ms > 0:
            filter_parts.append(
                f"[{i}:a]aresample={AUDIO_SAMPLE_RATE},aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"apad=pad_dur={LINE_PAUSE_S:.3f}[p{i}]"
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


def render_dialogue_scene(
    scene: dict[str, Any],
    episode_dir: Path,
    work_dir: Path,
    output_mp4: Path,
    width: int,
    height: int,
    fps: int,
) -> None:
    """Render a static or dialogue panel with 2K Lanczos pre-scale, 100%->104% zoom, TTS, and subtitles."""
    scene_id = scene["id"]
    panel_name = scene["panel"]
    panel_path = (episode_dir / "panels" / panel_name).resolve()
    if not panel_path.is_file():
        raise FileNotFoundError(f"Missing panel for '{scene_id}': {panel_path}")

    lines = _extract_dialogue_lines(scene)
    up_w, up_h = max(2560, width * 2), max(1440, height * 2)

    if lines:
        audio_mp3, events, tts_duration = synthesize_scene_lines(scene_id, lines, episode_dir, work_dir)
        scene_duration = max(float(scene.get("min_duration", 0.0)), tts_duration + DIALOGUE_TAIL_PADDING)
        ass_filename = f"{scene_id}.ass"
        write_timed_dialogue_ass(work_dir / ass_filename, events, width, height)
        total_frames = max(1, round(scene_duration * fps))
        vf = (
            f"scale={up_w}:{up_h}:flags=lanczos:force_original_aspect_ratio=decrease,"
            f"pad={up_w}:{up_h}:(ow-iw)/2:(oh-ih)/2:black,"
            f"zoompan=z='1+0.04*(on/{total_frames})':"
            f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
            f"d={total_frames}:s={width}x{height}:fps={fps},"
            f"ass={ass_filename},"
            f"setsar=1,format=yuv420p,setpts=PTS-STARTPTS"
        )
        audio_inputs = ["-i", str(audio_mp3)]
        audio_filter = ["-af", "apad,asetpts=PTS-STARTPTS"]
        print(f"[{scene_id}] Rendering dialogue scene ({scene_duration:.2f}s, {len(lines)} line(s))")
    else:
        scene_duration = float(scene.get("duration", DEFAULT_SILENT_DURATION))
        total_frames = max(1, round(scene_duration * fps))
        vf = (
            f"scale={up_w}:{up_h}:flags=lanczos:force_original_aspect_ratio=decrease,"
            f"pad={up_w}:{up_h}:(ow-iw)/2:(oh-ih)/2:black,"
            f"zoompan=z='1+0.03*(on/{total_frames})':"
            f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
            f"d={total_frames}:s={width}x{height}:fps={fps},"
            f"setsar=1,format=yuv420p,setpts=PTS-STARTPTS"
        )
        audio_inputs = [
            "-f",
            "lavfi",
            "-i",
            f"anullsrc=channel_layout=stereo:sample_rate={AUDIO_SAMPLE_RATE}",
        ]
        audio_filter = ["-af", "asetpts=PTS-STARTPTS"]
        print(f"[{scene_id}] Rendering static panel ({scene_duration:.2f}s, silent)")

    run_cmd(
        [
            "ffmpeg",
            "-y",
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
    """Render an exact 0.6s zoom_trigger panel with accelerating ease-in zoom."""
    scene_id = scene["id"]
    panel_name = scene["panel"]
    panel_path = (episode_dir / "panels" / panel_name).resolve()
    if not panel_path.is_file():
        raise FileNotFoundError(f"Missing zoom_trigger panel for '{scene_id}': {panel_path}")

    scene_duration = ZOOM_TRIGGER_DURATION
    zoom_target = max(1.01, float(scene.get("zoom_target", ZOOM_TRIGGER_TARGET)))
    total_frames = max(1, round(scene_duration * fps))
    zoom_delta = zoom_target - 1.0

    # Accelerating ease-in quadratic zoom (1.0x -> zoom_target) with zero static hold frames.
    t_expr = f"min(1,on/{total_frames})"
    ease_expr = f"({t_expr}*{t_expr})"
    up_w, up_h = max(2560, width * 2), max(1440, height * 2)

    vf_parts = [
        f"scale={up_w}:{up_h}:flags=lanczos:force_original_aspect_ratio=decrease",
        f"pad={up_w}:{up_h}:(ow-iw)/2:(oh-ih)/2:black",
        (
            f"zoompan=z='1+{zoom_delta:.4f}*{ease_expr}':"
            f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
            f"d={total_frames}:s={width}x{height}:fps={fps}"
        ),
    ]

    dialogue = str(scene.get("dialogue", "")).strip()
    audio_input: list[str]
    audio_filter: list[str]
    if dialogue:
        voice = str(scene.get("voice") or DEFAULT_VOICE)
        speaker = scene.get("speaker")
        audio_mp3 = (episode_dir / "audio" / f"{scene_id}.mp3").resolve()
        generate_tts(text=dialogue, voice=voice, output_mp3=audio_mp3)
        ass_filename = f"{scene_id}.ass"
        write_dialogue_ass(
            ass_path=work_dir / ass_filename,
            dialogue=dialogue,
            duration=scene_duration,
            width=width,
            height=height,
            speaker=str(speaker) if speaker else None,
        )
        vf_parts.append(f"ass={ass_filename}")
        audio_input = ["-i", str(audio_mp3)]
        audio_filter = ["-af", "apad,asetpts=PTS-STARTPTS"]
    else:
        audio_input = [
            "-f",
            "lavfi",
            "-i",
            f"anullsrc=channel_layout=stereo:sample_rate={AUDIO_SAMPLE_RATE}",
        ]
        audio_filter = ["-af", "asetpts=PTS-STARTPTS"]

    vf_parts.append("setsar=1,format=yuv420p,setpts=PTS-STARTPTS")
    vf = ",".join(vf_parts)

    print(
        f"[{scene_id}] Rendering zoom_trigger ({scene_duration:.2f}s, "
        f"ease-in 100%->{round(zoom_target * 100)}%)"
    )
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(panel_path),
            *audio_input,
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


def render_fight_scene(
    scene: dict[str, Any],
    episode_dir: Path,
    output_mp4: Path,
    width: int,
    height: int,
    fps: int,
) -> None:
    """Normalize an animated fight clip MP4 at ~1.35x natural anime speed, trimming leading static frames."""
    scene_id = scene["id"]
    clip_name = scene["clip"]
    clip_path = (episode_dir / "fights" / clip_name).resolve()
    if not clip_path.is_file():
        raise FileNotFoundError(f"Missing fight clip for '{scene_id}': {clip_path}")

    raw_duration = ffprobe_duration(clip_path)
    requested_trim = float(scene.get("trim_start", FIGHT_TRIM_START))
    effective_trim = requested_trim if (requested_trim > 0 and raw_duration > requested_trim + 0.5) else 0.0
    scaled_duration = max(0.2, (raw_duration - effective_trim) * FIGHT_SPEED_PTS_FACTOR)
    clip_duration = (
        min(scaled_duration, float(scene["duration"]))
        if scene.get("duration")
        else scaled_duration
    )
    clip_has_audio = has_audio_stream(clip_path)

    vf = (
        f"scale={width}:{height}:flags=lanczos:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black,"
        f"setpts=PTS-STARTPTS,setpts={FIGHT_SPEED_PTS_FACTOR}*PTS,"
        f"fps={fps},setsar=1,format=yuv420p"
    )

    cmd = ["ffmpeg", "-y"]
    if effective_trim > 0:
        cmd.extend(["-ss", f"{effective_trim:.3f}"])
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
        f"(trim_start={effective_trim:.2f}s, speed={FIGHT_AUDIO_TEMPO:.2f}x, "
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


def resolve_bgm_spec(scene: dict[str, Any]) -> tuple[str, Path, float] | None:
    """Resolve optional scene BGM name -> (key, path, volume), or None when silent."""
    raw = scene.get("bgm")
    if not raw:
        return None
    key = str(raw).strip().lower()
    if key in ("none", "null", "off"):
        return None
    if key in BGM_TRACKS:
        fname, default_vol = BGM_TRACKS[key]
        bgm_path = (BGM_DIR / fname).resolve()
    else:
        bgm_path = (BGM_DIR / (key if key.endswith(".mp3") else f"{key}.mp3")).resolve()
        default_vol = 0.15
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


def mix_scene_audio(
    scene_mp4: Path,
    output_mp4: Path,
    scene: dict[str, Any],
    bgm_state: dict[str, Any],
    next_bgm_key: str | None,
) -> Path:
    """Selectively mix scene BGM and/or SFX onto a rendered scene MP4 (silent by default)."""
    bgm_spec = resolve_bgm_spec(scene)
    sfx_list = resolve_sfx_list(scene)
    scene_id = scene["id"]

    if bgm_spec is None:
        bgm_state["key"] = None
        bgm_state["offset"] = 0.0
    if bgm_spec is None and not sfx_list:
        return scene_mp4

    scene_dur = ffprobe_duration(scene_mp4)
    cmd: list[str] = ["ffmpeg", "-y", "-i", str(scene_mp4.resolve())]
    filter_parts: list[str] = [
        f"[0:a]aresample={AUDIO_SAMPLE_RATE},aformat=sample_fmts=fltp:channel_layouts=stereo[base]"
    ]
    mix_labels: list[str] = ["[base]"]
    input_idx = 1

    if bgm_spec is not None:
        bgm_key, bgm_path, bgm_vol = bgm_spec
        bgm_total = ffprobe_duration(bgm_path)
        is_continuing = bgm_state.get("key") == bgm_key
        start_offset = float(bgm_state.get("offset", 0.0)) % max(0.1, bgm_total) if is_continuing else 0.0
        fade_out_needed = next_bgm_key != bgm_key

        cmd.extend(["-stream_loop", "-1", "-ss", f"{start_offset:.3f}", "-i", str(bgm_path)])
        bgm_filters = [
            f"atrim=0:{scene_dur:.3f}",
            "asetpts=PTS-STARTPTS",
            f"aresample={AUDIO_SAMPLE_RATE}",
            "aformat=sample_fmts=fltp:channel_layouts=stereo",
            f"volume={bgm_vol:.3f}",
        ]
        if not is_continuing:
            fade_in = min(BGM_FADE_IN_S, scene_dur * 0.4)
            bgm_filters.append(f"afade=t=in:st=0:d={fade_in:.3f}")
        if fade_out_needed:
            fade_out = min(BGM_FADE_OUT_S, scene_dur * 0.4)
            fade_st = max(0.0, scene_dur - fade_out)
            bgm_filters.append(f"afade=t=out:st={fade_st:.3f}:d={fade_out:.3f}")

        filter_parts.append(f"[{input_idx}:a]{','.join(bgm_filters)}[bgm]")
        mix_labels.append("[bgm]")
        input_idx += 1

        bgm_state["key"] = bgm_key
        bgm_state["offset"] = (start_offset + scene_dur) % max(0.1, bgm_total) if not fade_out_needed else 0.0
        print(
            f"[{scene_id}] Mixing BGM '{bgm_key}' (vol={bgm_vol:.2f}, offset={start_offset:.2f}s, "
            f"fade_out={fade_out_needed})"
        )

    for sfx_i, (sfx_name, sfx_path, sfx_vol, delay_s) in enumerate(sfx_list):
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
        input_idx += 1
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


def build_episode(storyboard_path: Path) -> None:
    """Read storyboard.json and build the episode video plus flagged shorts."""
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
        prev_type: str | None = None
        prev_mp4: Path | None = None
        prev_short_id: str | None = None
        bgm_state: dict[str, Any] = {"key": None, "offset": 0.0}
        short_groups: dict[str, list[Path]] = {}

        for idx, scene in enumerate(scenes, start=1):
            scene_id = str(scene.get("id") or f"scene_{idx}")
            scene["id"] = scene_id
            scene_type = str(scene.get("type", "")).strip().lower()
            raw_short_id = scene.get("short_id")
            short_id = str(raw_short_id).strip() if raw_short_id else None
            raw_scene_mp4 = work_dir / f"{idx:03d}_{scene_id}.mp4"

            if scene_type in ("dialogue", "static"):
                render_dialogue_scene(scene, episode_dir, work_dir, raw_scene_mp4, width, height, fps)
            elif scene_type == "zoom_trigger":
                render_zoom_trigger_scene(scene, episode_dir, work_dir, raw_scene_mp4, width, height, fps)
            elif scene_type == "fight":
                render_fight_scene(scene, episode_dir, raw_scene_mp4, width, height, fps)
            else:
                raise ValueError(f"Unsupported scene type '{scene_type}' in scene '{scene_id}'.")

            next_bgm_raw = scenes[idx].get("bgm") if idx < len(scenes) else None
            next_bgm_key = (
                str(next_bgm_raw).strip().lower()
                if next_bgm_raw and str(next_bgm_raw).strip().lower() not in ("none", "null", "off")
                else None
            )
            mixed_scene_mp4 = work_dir / f"{idx:03d}_{scene_id}_mixed.mp4"
            scene_mp4 = mix_scene_audio(raw_scene_mp4, mixed_scene_mp4, scene, bgm_state, next_bgm_key)

            merged_with_prev = False
            if scene_type == "fight" and prev_type == "zoom_trigger" and prev_mp4 is not None:
                merged_mp4 = work_dir / f"{idx - 1:03d}_{idx:03d}_xfade.mp4"
                merge_zoom_into_fight(prev_mp4, scene_mp4, merged_mp4, fps)
                rendered_scenes[-1] = merged_mp4
                merged_with_prev = True
            else:
                rendered_scenes.append(scene_mp4)

            if short_id:
                group = short_groups.setdefault(short_id, [])
                if merged_with_prev and prev_short_id == short_id and group:
                    group[-1] = rendered_scenes[-1]
                else:
                    group.append(scene_mp4)
            elif scene.get("create_short", False):
                short_mp4 = shorts_dir / f"{scene_id}_short.mp4"
                export_vertical_short(scene_mp4, short_mp4, fps)

            prev_type = scene_type
            prev_mp4 = scene_mp4
            prev_short_id = short_id

        for sid, clips in short_groups.items():
            short_mp4 = shorts_dir / f"{sid}.mp4"
            if len(clips) == 1:
                short_source = clips[0]
            else:
                short_source = work_dir / f"short_group_{sid}.mp4"
                print(
                    f"[Short:{sid}] Stitching {len(clips)} tagged scene(s) -> {short_mp4.name}"
                )
                concatenate_scenes(clips, work_dir, short_source, fps)
            export_vertical_short(short_source, short_mp4, fps)

        concatenate_scenes(rendered_scenes, work_dir, final_mp4, fps)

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
