#!/usr/bin/env python3
"""Phone-friendly episode preparation pipeline:
1. Reads raw manga pages from episodes/<ep>/raw_pages/ in natural sorted order.
2. Cleans bottom-right Gemini sparkle watermarks using OpenCV (cv2.inpaint INPAINT_TELEA).
3. Splits multi-panel pages into clean 1280x720 full-bleed panels in episodes/<ep>/panels/
   (plus an SS FRAME STUDIOS - TO BE CONTINUED end card).
4. Reads episodes/<ep>/script.txt and aligns dialogue, Kokoro-82M voices, 3-layer audio cues,
   6-10 word visual motion_prompts, and 4 vertical Shorts tags via Gemini API (GEMINI_API_KEY)
   into episodes/<ep>/storyboard.json matching our exact Episode 1 schema.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import pathlib
import re
import sys
from typing import Any

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# Guard against broken system CA bundle env vars
for _env_var in ("REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "SSL_CERT_FILE"):
    _val = os.environ.get(_env_var, "")
    if _val and not pathlib.Path(_val).is_file():
        os.environ.pop(_env_var, None)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
EPISODES_DIR = REPO_ROOT / "episodes"
TARGET_W, TARGET_H = 1280, 720
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
MOTION_SUFFIX = ", 2D anime style, subtle natural motion, no morphing"

LOCKED_VOICES: dict[str, str] = {
    "Roger": "am_onyx",
    "Toby": "am_puck",
    "Friend 1": "am_michael",
    "Friend 2": "bm_george",
    "Poacher 1": "am_eric",
    "Poacher 2": "bm_daniel",
    "Poacher 3": "am_eric",
    "Antagonist 1": "am_eric",
    "Antagonist 2": "bm_daniel",
}

ALLOWED_AMBIENCE = ("forest_day", "cabin_room", "crash_wind", "village_day", "forest_night")
ALLOWED_BGM = (
    "subtle_tension",
    "mystery_suspense",
    "cabin_calm",
    "dark_scifi",
    "light_comedy",
    "building_suspense",
    "dark_atmospheric",
    "horror_action",
    "dramatic_cliffhanger",
)
ALLOWED_SFX = (
    "dart_whoosh",
    "dart_impact",
    "meteor_whistle",
    "explosion_distant",
    "cabin_creak",
    "radio_static",
    "branch_snap",
    "creature_vocalization",
    "ground_thud",
    "cliffhanger_sting",
)
GEMINI_MODELS = ("gemini-2.5-flash", "gemini-2.0-flash")


# ---------------------------------------------------------------------------
# Natural sorting & Gemini 4-point sparkle watermark cleaner (cv2.inpaint)
# ---------------------------------------------------------------------------

def _natural_key(path: pathlib.Path) -> list[Any]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", path.name)]


def _make_star_template(size: int, power: float = 0.52) -> np.ndarray:
    half = size / 2.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    nx = np.abs(xx - (half - 0.5)) / max(1.0, half - 1.0)
    ny = np.abs(yy - (half - 0.5)) / max(1.0, half - 1.0)
    d = np.power(nx, power) + np.power(ny, power)
    return np.clip((1.0 - d) * 6.0, 0.0, 1.0).astype(np.float32)


def clean_bottom_right_watermark(rgb: np.ndarray) -> tuple[np.ndarray, bool]:
    """Detect and remove a bottom-right Gemini 4-point sparkle watermark with cv2.inpaint(INPAINT_TELEA)."""
    h, w = rgb.shape[:2]
    if h < 200 or w < 200:
        return rgb, False

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    # Search bottom-right corner quadrant (proportional to image size)
    rw = min(w, max(240, int(w * 0.22)))
    rh = min(h, max(240, int(h * 0.28)))
    rx0, ry0 = w - rw, h - rh
    roi = bgr[ry0:h, rx0:w]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hp = gray - cv2.GaussianBlur(gray, (0, 0), 25)

    best = (-1.0, 0, 0, 0)
    min_sz = max(36, int(min(h, w) * 0.045))
    max_sz = min(min(rh, rw) - 6, max(120, int(min(h, w) * 0.11)))
    step = max(6, (max_sz - min_sz) // 8)
    for sz in range(min_sz, max_sz + 1, step):
        tmpl = _make_star_template(sz)
        tmpl_zm = tmpl - tmpl.mean()
        res = cv2.matchTemplate(hp, tmpl_zm, cv2.TM_CCOEFF_NORMED)
        _, mv, _, ml = cv2.minMaxLoc(res)
        if mv > best[0]:
            best = (float(mv), sz, int(ml[0]), int(ml[1]))

    score, sz, mx, my = best
    if score < 0.62 or sz <= 0:
        return rgb, False

    sub_hp = hp[my:my + sz, mx:mx + sz]
    star_f = _make_star_template(sz)
    inside = sub_hp[star_f > 0.65]
    outside = sub_hp[star_f < 0.05]
    if len(inside) == 0 or len(outside) == 0:
        return rgb, False
    delta = float(inside.mean() - outside.mean())
    if delta < 12.0:
        return rgb, False

    # Neutral-white watermark sanity check (low chroma inside star)
    hsv_sub = cv2.cvtColor(roi[my:my + sz, mx:mx + sz], cv2.COLOR_BGR2HSV)
    if float(hsv_sub[:, :, 1][star_f > 0.65].mean()) > 95.0:
        return rgb, False

    # Reverse alpha-unblend interior + targeted cv2.inpaint(INPAINT_TELEA) on tight mask rim
    full_mask = np.zeros((h, w), dtype=np.uint8)
    star_bin = (star_f > 0.25).astype(np.uint8) * 255
    full_mask[ry0 + my:ry0 + my + sz, rx0 + mx:rx0 + mx + sz] = star_bin
    dil = cv2.dilate(full_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    cleaned = cv2.inpaint(bgr, dil, inpaintRadius=4, flags=cv2.INPAINT_TELEA)
    return cv2.cvtColor(cleaned, cv2.COLOR_BGR2RGB), True


# ---------------------------------------------------------------------------
# Recursive Manga Panel Splitter (handles white gutters, nested grids, slanted 2x2)
# ---------------------------------------------------------------------------

def _find_runs(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start = None
    for i, val in enumerate(mask):
        if val and start is None:
            start = i
        elif not val and start is not None:
            if i - start >= min_len:
                runs.append((start, i))
            start = None
    if start is not None and len(mask) - start >= min_len:
        runs.append((start, len(mask)))
    return runs


def _is_white_mask(arr: np.ndarray) -> np.ndarray:
    return (arr[:, :, 0] > 230) & (arr[:, :, 1] > 230) & (arr[:, :, 2] > 230)


def _recursive_split(arr: np.ndarray, x1: int, y1: int, x2: int, y2: int, depth: int = 0) -> list[tuple[int, int, int, int]]:
    sub = arr[y1:y2, x1:x2]
    w_mask = _is_white_mask(sub)
    h_px, w_px = w_mask.shape
    if h_px < 180 or w_px < 220 or depth > 5:
        return [(x1, y1, x2, y2)]

    rc = _find_runs(np.mean(~w_mask, axis=1) > 0.04, 120)
    cc = _find_runs(np.mean(~w_mask, axis=0) > 0.04, 120)
    if rc and cc:
        nx1, nx2 = x1 + cc[0][0], x1 + cc[-1][1]
        ny1, ny2 = y1 + rc[0][0], y1 + rc[-1][1]
        if (nx1, ny1, nx2, ny2) != (x1, y1, x2, y2):
            x1, y1, x2, y2 = nx1, ny1, nx2, ny2
            sub = arr[y1:y2, x1:x2]
            w_mask = _is_white_mask(sub)

    h_bands = _find_runs(np.mean(w_mask, axis=1) < 0.95, 140)
    if len(h_bands) >= 2:
        out: list[tuple[int, int, int, int]] = []
        for ry1, ry2 in h_bands:
            out.extend(_recursive_split(arr, x1, y1 + ry1, x2, y1 + ry2, depth + 1))
        return out

    v_bands = _find_runs(np.mean(w_mask, axis=0) < 0.95, 140)
    if len(v_bands) >= 2:
        out = []
        for cx1, cx2 in v_bands:
            out.extend(_recursive_split(arr, x1 + cx1, y1, x1 + cx2, y2, depth + 1))
        return out

    return [(x1, y1, x2, y2)]


def _split_slanted_2x2(arr: np.ndarray) -> list[tuple[int, int, int, int]]:
    w_mask = _is_white_mask(arr)
    rc = _find_runs(np.mean(~w_mask, axis=1) > 0.04, 160)
    cc = _find_runs(np.mean(~w_mask, axis=0) > 0.04, 160)
    if not rc or not cc:
        return [(0, 0, arr.shape[1], arr.shape[0])]
    py1, py2 = rc[0][0], rc[-1][1]
    px1, px2 = cc[0][0], cc[-1][1]
    inner = w_mask[py1:py2, px1:px2]
    iw = inner.shape[1]
    h_bands = _find_runs(np.mean(inner, axis=1) < 0.95, 140)
    if len(h_bands) == 2:
        boxes = []
        for ry1, ry2 in h_bands:
            mid = inner[ry1:ry2, int(iw * 0.25):int(iw * 0.75)]
            split_x = int(iw * 0.25) + int(np.argmax(np.mean(mid, axis=0)))
            boxes.append((px1, py1 + ry1, px1 + split_x - 4, py1 + ry2))
            boxes.append((px1 + split_x + 4, py1 + ry1, px2, py1 + ry2))
        return boxes
    return [(px1, py1, px2, py2)]


def _trim_border(crop_rgb: np.ndarray) -> np.ndarray:
    h, w, _ = crop_rgb.shape
    luma = 0.299 * crop_rgb[:, :, 0] + 0.587 * crop_rgb[:, :, 1] + 0.114 * crop_rgb[:, :, 2]

    def is_border(vals: np.ndarray) -> bool:
        return bool(np.mean(vals > 225) > 0.70 or np.mean(vals < 38) > 0.78)

    top, bot, left, right = 0, h, 0, w
    max_trim = 32
    while top < max_trim and top < bot - 80 and is_border(luma[top, :]):
        top += 1
    while h - bot < max_trim and bot > top + 80 and is_border(luma[bot - 1, :]):
        bot -= 1
    while left < max_trim and left < right - 80 and is_border(luma[top:bot, left]):
        left += 1
    while w - right < max_trim and right > left + 80 and is_border(luma[top:bot, right - 1]):
        right -= 1
    top = min(bot - 40, top + 2)
    bot = max(top + 40, bot - 2)
    left = min(right - 40, left + 2)
    right = max(left + 40, right - 2)
    return crop_rgb[top:bot, left:right]


def _fit_fullbleed_16x9(crop_rgb: np.ndarray) -> Image.Image:
    im = Image.fromarray(crop_rgb, mode="RGB")
    pw, ph = im.size
    scale = max(TARGET_W / float(pw), TARGET_H / float(ph))
    nw, nh = max(TARGET_W, round(pw * scale)), max(TARGET_H, round(ph * scale))
    resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
    resized = resized.filter(ImageFilter.UnsharpMask(radius=0.85, percent=50, threshold=3))
    ox = (nw - TARGET_W) // 2
    oy = (nh - TARGET_H) // 2
    return resized.crop((ox, oy, ox + TARGET_W, oy + TARGET_H))


def _render_end_card(out_path: pathlib.Path) -> None:
    im = Image.new("RGB", (TARGET_W, TARGET_H), (8, 10, 16))
    draw = ImageDraw.Draw(im)
    for y in range(TARGET_H):
        dist_y = abs(y - TARGET_H / 2) / (TARGET_H / 2)
        shade = int(max(4, 18 * (1.0 - dist_y * 0.72)))
        draw.line([(0, y), (TARGET_W, y)], fill=(shade, shade + 2, shade + 8))
    draw.rectangle([280, 270, TARGET_W - 280, 273], fill=(215, 35, 48))
    draw.rectangle([380, 462, TARGET_W - 380, 464], fill=(105, 185, 255))
    font_paths = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf",
    )
    sub_paths = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
    )
    tf = sf = ImageFont.load_default()
    for fp in font_paths:
        if pathlib.Path(fp).is_file():
            tf = ImageFont.truetype(fp, 66)
            break
    for sp in sub_paths:
        if pathlib.Path(sp).is_file():
            sf = ImageFont.truetype(sp, 32)
            break
    t1, t2 = "SS FRAME STUDIOS", "TO BE CONTINUED"
    b1 = draw.textbbox((0, 0), t1, font=tf)
    b2 = draw.textbbox((0, 0), t2, font=sf)
    draw.text(((TARGET_W - (b1[2] - b1[0])) / 2, 305), t1, font=tf, fill=(246, 248, 252))
    draw.text(((TARGET_W - (b2[2] - b2[0])) / 2, 400), t2, font=sf, fill=(170, 212, 255))
    im.save(out_path, "PNG")


def split_raw_pages(raw_dir: pathlib.Path, panels_dir: pathlib.Path) -> list[str]:
    """Split all raw manga pages into clean watermark-free 1280x720 panels + end card."""
    page_files = sorted(
        (p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
        key=_natural_key,
    )
    if not page_files:
        raise FileNotFoundError(f"No raw manga page images found in {raw_dir}")

    panels_dir.mkdir(parents=True, exist_ok=True)
    for old in panels_dir.glob("panel_*.png"):
        old.unlink()

    saved_panels: list[str] = []
    idx = 0
    for pnum, pf in enumerate(page_files, start=1):
        arr = np.asarray(Image.open(pf).convert("RGB"))
        arr, wm_cleaned = clean_bottom_right_watermark(arr)
        boxes = _recursive_split(arr, 0, 0, arr.shape[1], arr.shape[0])
        if len(boxes) == 1 and min(arr.shape[:2]) >= 600:
            # Try slanted 2x2 gutter fallback when a multi-panel page wasn't split by straight gutters
            cand = _split_slanted_2x2(arr)
            if len(cand) >= 2:
                boxes = cand
        print(f"Page {pnum:02d} ({pf.name}): {len(boxes)} panel(s), watermark_cleaned={wm_cleaned}", flush=True)
        for x1, y1, x2, y2 in boxes:
            idx += 1
            clean_rgb = _trim_border(arr[y1:y2, x1:x2])
            clean_rgb, sub_wm = clean_bottom_right_watermark(clean_rgb)
            if sub_wm:
                print(f"  -> Cleaned panel watermark on panel_{idx:03d}.png", flush=True)
            out_im = _fit_fullbleed_16x9(clean_rgb)
            fname = f"panel_{idx:03d}.png"
            out_im.save(panels_dir / fname, "PNG")
            saved_panels.append(fname)

    idx += 1
    end_name = f"panel_{idx:03d}.png"
    _render_end_card(panels_dir / end_name)
    saved_panels.append(end_name)
    print(f"Total saved panels (incl. end card {end_name}): {len(saved_panels)}", flush=True)
    return saved_panels


# ---------------------------------------------------------------------------
# Gemini Multimodal Storyboard Generator
# ---------------------------------------------------------------------------

def _build_contact_sheet_b64(panels_dir: pathlib.Path, panel_names: list[str], cols: int = 5) -> str:
    tw, th = 256, 144
    rows = (len(panel_names) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tw, rows * (th + 20)), (16, 16, 20))
    draw = ImageDraw.Draw(canvas)
    for i, pname in enumerate(panel_names):
        r, c = divmod(i, cols)
        im = Image.open(panels_dir / pname).convert("RGB").resize((tw, th), Image.Resampling.BILINEAR)
        canvas.paste(im, (c * tw, r * (th + 20) + 20))
        draw.text((c * tw + 4, r * (th + 20) + 3), pname, fill=(255, 220, 80))
    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=82)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _call_gemini_storyboard(
    episode_name: str,
    script_text: str,
    panels_dir: pathlib.Path,
    panel_names: list[str],
    api_key: str,
) -> dict[str, Any]:
    story_panels = panel_names[:-1]  # exclude end card from LLM mapping
    # Build up to 6 compact labeled contact sheets (max ~25 panels per sheet)
    sheets_b64 = []
    chunk_size = 25
    for start in range(0, len(story_panels), chunk_size):
        sheets_b64.append(_build_contact_sheet_b64(panels_dir, story_panels[start:start + chunk_size]))

    prompt = f"""You are an anime director creating a strict JSON storyboard for episode '{episode_name}'.
Below are the labeled contact sheet(s) of ALL {len(story_panels)} split manga panels in exact chronological order ({story_panels[0]} .. {story_panels[-1]}), followed by the episode script.

Return ONLY valid JSON (no markdown fences) with this exact schema:
{{
  "episode_title": "Episode title string",
  "scenes": [
    {{
      "id": "s1_p001",
      "panel": "panel_001.png",
      "character_ref": "assets/characters/roger.png or assets/characters/toby.png or null",
      "duration": 2.2,
      "ambience": "one of {list(ALLOWED_AMBIENCE)}",
      "bgm": "one of {list(ALLOWED_BGM)} or null",
      "sfx": "one of {list(ALLOWED_SFX)} or list or null",
      "short_id": "short_01 | short_02 | short_03 | short_04 | null",
      "motion_prompt": "6 to 10 literal words describing visible physical action in that exact frame, 2D anime style, subtle natural motion, no morphing",
      "dialogue_lines": [
        {{
          "speaker": "Roger",
          "voice": "am_onyx",
          "speed": 0.92,
          "voice_volume": "+0%",
          "text": "Spoken line text"
        }}
      ]
    }}
  ]
}}

Rules:
1. Include EVERY panel from {story_panels[0]} through {story_panels[-1]} in exact chronological order (no skipped panels).
2. Leave "dialogue_lines": [] on silent panels.
3. Locked Kokoro-82M voices:
   - Roger -> "am_onyx" (speed 0.92 normal, 0.85 dramatic/cold, 1.05 startled)
   - Toby -> "am_puck" (speed 1.02 normal, 1.18 panic/scream)
   - Friend 1 -> "am_michael" (speed 1.06)
   - Friend 2 -> "bm_george" (speed 1.04)
   - Poachers / Antagonists -> "am_eric" or "bm_daniel" (speed 0.95 stealth, 1.15 panic)
4. Every "motion_prompt" MUST describe ONLY what is visibly drawn in that exact panel (6-10 action words before ", 2D anime style, subtle natural motion, no morphing").
5. Tag 4 standalone high-hook 25-35 second vertical Shorts using "short_id": "short_01", "short_02", "short_03", "short_04".

EPISODE SCRIPT:
{script_text}
"""
    parts: list[dict[str, Any]] = [{"text": prompt}]
    for b64 in sheets_b64:
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})

    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2},
    }

    last_err = None
    for model in GEMINI_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        try:
            resp = requests.post(url, json=payload, timeout=180)
            if resp.status_code >= 400:
                last_err = f"{model} HTTP {resp.status_code}: {resp.text[:300]}"
                print(f"[Gemini] {last_err}", flush=True)
                continue
            body = resp.json()
            raw_text = body["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(raw_text)
        except Exception as exc:
            last_err = f"{model}: {exc}"
            print(f"[Gemini] Error: {last_err}", flush=True)
    raise RuntimeError(f"Gemini storyboard generation failed: {last_err}")


def _normalize_storyboard(
    episode_name: str,
    raw_sb: dict[str, Any],
    panel_names: list[str],
) -> dict[str, Any]:
    """Validate and enforce exact Episode 1 schema, Kokoro voices, clip_file, clip_mode, and suffix."""
    story_panels = panel_names[:-1]
    end_panel = panel_names[-1]
    raw_scenes = raw_sb.get("scenes") or []
    by_panel = {str(s.get("panel")): s for s in raw_scenes if s.get("panel")}

    normalized: list[dict[str, Any]] = []
    for idx, pname in enumerate(story_panels, start=1):
        src = dict(by_panel.get(pname) or {})
        dls = src.get("dialogue_lines") or []
        norm_lines = []
        for ln in dls:
            txt = str(ln.get("text") or "").strip()
            if not txt:
                continue
            spk = str(ln.get("speaker") or "Roger").strip()
            raw_v = str(ln.get("voice") or "").strip()
            voice = raw_v if raw_v in {"am_onyx", "am_adam", "am_puck", "am_fenrir", "am_michael", "bm_george", "am_eric", "bm_daniel"} else LOCKED_VOICES.get(spk, "am_onyx")
            try:
                spd = max(0.75, min(1.30, float(ln.get("speed", 1.0))))
            except Exception:
                spd = 1.0
            vol = str(ln.get("voice_volume") or ln.get("volume") or "+0%").strip()
            entry_ln: dict[str, Any] = {
                "speaker": spk,
                "voice": voice,
                "speed": round(spd, 2),
                "voice_volume": vol,
                "volume": vol,
                "text": txt,
            }
            if ln.get("audio_filter"):
                entry_ln["audio_filter"] = str(ln["audio_filter"])
            norm_lines.append(entry_ln)

        raw_mp = str(src.get("motion_prompt") or "").strip()
        if raw_mp.endswith(MOTION_SUFFIX):
            core_mp = raw_mp[: -len(MOTION_SUFFIX)].strip(" ,.")
        else:
            core_mp = raw_mp.strip(" ,.")
        if not core_mp:
            core_mp = "Subtle anime character breathing and gentle ambient movement"
        words = core_mp.split()
        if len(words) > 10:
            core_mp = " ".join(words[:10])
        full_mp = core_mp + MOTION_SUFFIX

        has_dlg = bool(norm_lines)
        amb = str(src.get("ambience") or "forest_night").strip()
        if amb not in ALLOWED_AMBIENCE:
            amb = "forest_night"
        bgm = src.get("bgm")
        if bgm and str(bgm) not in ALLOWED_BGM:
            bgm = "mystery_suspense"

        scene_out: dict[str, Any] = {
            "id": str(src.get("id") or f"ep_p{idx:03d}"),
            "type": "dialogue" if has_dlg else "static",
            "panel": pname,
            "panel_file": f"episodes/{episode_name}/panels/{pname}",
            "clip_file": f"clip_{idx:03d}.mp4",
            "clip_mode": "dialogue" if has_dlg else "action",
            "character_ref": src.get("character_ref"),
            "ambience": amb,
            "bgm": bgm,
            "motion_prompt": full_mp,
            "prompt": full_mp,
        }
        if has_dlg:
            scene_out["dialogue_lines"] = norm_lines
        else:
            scene_out["duration"] = float(src.get("duration") or 2.2)
        if src.get("sfx"):
            scene_out["sfx"] = src["sfx"]
        if src.get("short_id") in ("short_01", "short_02", "short_03", "short_04"):
            scene_out["short_id"] = src["short_id"]
        normalized.append(scene_out)

    # Append standard SS FRAME STUDIOS end card
    end_idx = len(story_panels) + 1
    normalized.append(
        {
            "id": f"end_p{end_idx:03d}",
            "type": "static",
            "panel": end_panel,
            "panel_file": f"episodes/{episode_name}/panels/{end_panel}",
            "clip_file": f"clip_{end_idx:03d}.mp4",
            "clip_mode": "action",
            "character_ref": None,
            "duration": 3.5,
            "ambience": "forest_night",
            "bgm": "dramatic_cliffhanger",
            "sfx": "cliffhanger_sting",
            "is_end_card": True,
            "motion_prompt": f"Title card holds steady with subtle dark fade{MOTION_SUFFIX}",
            "prompt": f"Title card holds steady with subtle dark fade{MOTION_SUFFIX}",
        }
    )

    ep_num = episode_name.upper()
    return {
        "episode": episode_name,
        "episode_title": str(raw_sb.get("episode_title") or f"{ep_num} — SS Frame Studios"),
        "studio": "SS Frame Studios",
        "resolution": {"width": TARGET_W, "height": TARGET_H},
        "fps": 30,
        "voices": dict(LOCKED_VOICES),
        "scenes": normalized,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare an episode from raw_pages/ and script.txt.")
    p.add_argument("--episode", required=True, help="Episode folder name under episodes/ (e.g. ep02)")
    p.add_argument("--skip-ai", action="store_true", help="Skip Gemini API alignment and output a clean scaffold")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    ep_name = args.episode.strip()
    ep_dir = EPISODES_DIR / ep_name
    raw_dir = ep_dir / "raw_pages"
    panels_dir = ep_dir / "panels"
    clips_dir = ep_dir / "clips"
    script_path = ep_dir / "script.txt"
    sb_path = ep_dir / "storyboard.json"

    clips_dir.mkdir(parents=True, exist_ok=True)
    panel_names = split_raw_pages(raw_dir, panels_dir)

    script_text = script_path.read_text(encoding="utf-8") if script_path.is_file() else ""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()

    if not args.skip_ai and api_key and script_text.strip():
        print(f"[Gemini] Generating storyboard.json from {script_path.name} + {len(panel_names) - 1} panels...", flush=True)
        raw_sb = _call_gemini_storyboard(ep_name, script_text, panels_dir, panel_names, api_key)
    else:
        reason = "--skip-ai set" if args.skip_ai else ("missing GEMINI_API_KEY" if not api_key else "empty/missing script.txt")
        print(f"[Scaffold] Building clean Episode 1-schema scaffold ({reason}).", flush=True)
        raw_sb = {"episode_title": f"{ep_name.upper()} — SS Frame Studios", "scenes": []}

    storyboard = _normalize_storyboard(ep_name, raw_sb, panel_names)
    sb_path.write_text(json.dumps(storyboard, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    dlg_cnt = sum(1 for s in storyboard["scenes"] if s["clip_mode"] == "dialogue")
    act_cnt = sum(1 for s in storyboard["scenes"] if s["clip_mode"] == "action")
    print(f"Done! Wrote {sb_path} ({len(storyboard['scenes'])} scenes: {dlg_cnt} dialogue, {act_cnt} action).", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
