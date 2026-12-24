#!/usr/bin/env python3
"""Resumable batch generator for Episode static manga panels via Agnes AI.

Reads episodes/<ep>/storyboard.json, skips any panel PNG that already exists
(and is > 10 KB), renders crisp Pillow typography for the end card, and
generates all remaining 16:9 (1280x720) anime panels via agnes-image-2.1-flash.

Uses AGNES_API_KEY from os.environ (falling back locally to
~/.gemini/config/mcp_config.json when unset).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import pathlib
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import requests
from PIL import Image, ImageDraw, ImageFont

# Guard against broken system CA bundle env vars (e.g. missing PostgreSQL ca-bundle.crt)
for _env_var in ("REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "SSL_CERT_FILE"):
    _val = os.environ.get(_env_var, "")
    if _val and not pathlib.Path(_val).is_file():
        os.environ.pop(_env_var, None)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
MCP_CONFIG_PATH = pathlib.Path.home() / ".gemini" / "config" / "mcp_config.json"
AGNES_ENDPOINT = "https://apihub.agnes-ai.com/v1/images/generations"
AGNES_MODEL = "agnes-image-2.1-flash"
IMAGE_SIZE = "1280x720"
MIN_VALID_BYTES = 10_000
MAX_RETRIES = 6

STYLE_PREFIX = (
    "Full-color cinematic 2D dark anime illustration, 16:9 widescreen frame, "
    "sharp clean ink linework, dramatic lighting and atmospheric depth, "
    "consistent studio anime production quality. "
)
NO_TEXT_SUFFIX = (
    " Strictly NO text, NO speech bubbles, NO captions, NO subtitles, "
    "NO sound-effect letters, NO watermark, NO comic border."
)

CHAR_DESCRIPTIONS = {
    "assets/characters/roger.png": (
        "Roger (mature 40-year-old athletic Forest Ranger, messy dark black hair, light stubble, "
        "sharp dark eyes, wearing his olive-green tactical Forest Ranger jacket with tree patch over "
        "black shirt, dark cargo pants, tactical watch, combat boots, carrying a tranquilizer-dart rifle)"
    ),
    "assets/characters/toby.png": (
        "Toby (19-year-old athletic young man, messy black hair, expressive dark brown eyes, "
        "wearing an unzipped navy-blue hoodie over a plain white t-shirt, dark cargo pants, black/white sneakers)"
    ),
}

CHAR_REF_URLS = {
    "assets/characters/roger.png": (
        "https://raw.githubusercontent.com/Shree-Satpute/my-anime-pipeline/main/assets/characters/roger.png"
    ),
    "assets/characters/toby.png": (
        "https://raw.githubusercontent.com/Shree-Satpute/my-anime-pipeline/main/assets/characters/toby.png"
    ),
}

_print_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


def load_agnes_key() -> str:
    key = os.environ.get("AGNES_API_KEY", "").strip()
    if not key and MCP_CONFIG_PATH.is_file():
        try:
            cfg = json.loads(MCP_CONFIG_PATH.read_text(encoding="utf-8")).get("mcpServers", {})
            key = (cfg.get("agnes-mcp", {}).get("env") or {}).get("AGNES_API_KEY", "").strip()
        except Exception as exc:
            log(f"[Config] Warning: could not read {MCP_CONFIG_PATH}: {exc}")
    if not key:
        raise EnvironmentError("Missing AGNES_API_KEY (set env var or configure agnes-mcp in mcp_config.json).")
    return key


def render_end_card(out_path: pathlib.Path, width: int = 1280, height: int = 720) -> None:
    """Render a crisp, typo-free 1280x720 studio end card locally with Pillow."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (width, height), (8, 10, 16))
    draw = ImageDraw.Draw(im)

    # Subtle radial vignette gradient
    for y in range(height):
        dist_y = abs(y - height / 2) / (height / 2)
        shade = int(max(4, 18 * (1.0 - dist_y * 0.72)))
        draw.line([(0, y), (width, y)], fill=(shade, shade + 2, shade + 8))

    # Thin crimson/ice-blue accent rules
    draw.rectangle([280, 270, width - 280, 273], fill=(215, 35, 48))
    draw.rectangle([380, 462, width - 380, 464], fill=(105, 185, 255))

    def load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        candidates = (
            [
                r"C:\Windows\Fonts\segoeuib.ttf",
                r"C:\Windows\Fonts\arialbd.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            ]
            if bold
            else [
                r"C:\Windows\Fonts\segoeui.ttf",
                r"C:\Windows\Fonts\arial.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            ]
        )
        for path in candidates:
            if pathlib.Path(path).is_file():
                return ImageFont.truetype(path, size)
        return ImageFont.load_default()

    title_font = load_font(68, bold=True)
    sub_font = load_font(34, bold=False)

    title = "SS FRAME STUDIOS"
    subtitle = "TO BE CONTINUED"

    tb = draw.textbbox((0, 0), title, font=title_font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    draw.text(((width - tw) / 2, 305), title, font=title_font, fill=(246, 248, 252))

    sb = draw.textbbox((0, 0), subtitle, font=sub_font)
    sw, sh = sb[2] - sb[0], sb[3] - sb[1]
    draw.text(((width - sw) / 2, 400), subtitle, font=sub_font, fill=(170, 212, 255))

    im.save(out_path, "PNG")


def build_prompt(scene: dict[str, Any]) -> str:
    raw_prompt = str(scene.get("prompt") or "").strip()
    char_ref = scene.get("character_ref")
    char_hint = ""
    if isinstance(char_ref, str) and char_ref in CHAR_DESCRIPTIONS:
        char_hint = f"Character design lock: {CHAR_DESCRIPTIONS[char_ref]}. "
    return f"{STYLE_PREFIX}{char_hint}{raw_prompt}{NO_TEXT_SUFFIX}"


def generate_one_panel(
    scene: dict[str, Any],
    panels_dir: pathlib.Path,
    api_key: str,
    use_char_refs: bool = False,
) -> tuple[str, str]:
    """Generate a single panel PNG via Agnes AI. Returns (panel_name, status)."""
    panel_name = str(scene["panel"])
    out_path = panels_dir / panel_name

    if out_path.is_file() and out_path.stat().st_size >= MIN_VALID_BYTES:
        return panel_name, "skipped"

    if scene.get("is_end_card"):
        render_end_card(out_path)
        return panel_name, "generated_end_card"

    prompt = build_prompt(scene)
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    extra_body: dict[str, Any] = {"response_format": "url"}
    char_ref = scene.get("character_ref")
    if use_char_refs and isinstance(char_ref, str) and char_ref in CHAR_REF_URLS:
        extra_body["images"] = [CHAR_REF_URLS[char_ref]]

    payload: dict[str, Any] = {
        "model": AGNES_MODEL,
        "prompt": prompt,
        "size": IMAGE_SIZE,
        "extra_body": extra_body,
    }

    last_err = ""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.post(AGNES_ENDPOINT, headers=headers, json=payload, timeout=120)
            if resp.status_code == 400 and "images" in extra_body:
                # Retry cleanly without reference image URL if API rejects it.
                extra_body.pop("images", None)
                continue
            if resp.status_code == 429:
                last_err = f"HTTP 429: {resp.text[:200]}"
                time.sleep(min(65, 25 + attempt * 10))
                continue
            if resp.status_code in (500, 502, 503, 504):
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                time.sleep(min(20, 2 ** attempt))
                continue
            if resp.status_code >= 400:
                return panel_name, f"error:HTTP {resp.status_code}: {resp.text[:220]}"

            data = resp.json()
            item = (data.get("data") or [{}])[0]
            b64_data = item.get("b64_json")
            img_url = item.get("url")

            out_path.parent.mkdir(parents=True, exist_ok=True)
            if b64_data:
                out_path.write_bytes(base64.b64decode(b64_data))
                return panel_name, "generated"
            if img_url:
                dl = requests.get(img_url, timeout=90)
                dl.raise_for_status()
                out_path.write_bytes(dl.content)
                return panel_name, "generated"
            last_err = f"Unexpected response: {str(data)[:200]}"
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(min(15, 2 ** attempt))

    return panel_name, f"error:{last_err}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate static storyboard panels via Agnes AI.")
    parser.add_argument(
        "--storyboard",
        type=pathlib.Path,
        default=REPO_ROOT / "episodes" / "ep01" / "storyboard.json",
        help="Path to storyboard.json",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of concurrent Agnes requests (default: 4)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional max number of panels to process in this run (0 = all)",
    )
    parser.add_argument(
        "--use-char-refs",
        action="store_true",
        help="Pass raw GitHub character portrait URLs as reference images when supported",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    storyboard_path = args.storyboard.resolve()
    if not storyboard_path.is_file():
        raise FileNotFoundError(f"Storyboard not found: {storyboard_path}")

    data = json.loads(storyboard_path.read_text(encoding="utf-8"))
    panels_dir = storyboard_path.parent / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)

    scenes = [
        s
        for s in (data.get("scenes") or [])
        if str(s.get("type", "")).strip().lower() != "fight" and s.get("panel")
    ]
    if args.limit > 0:
        scenes = scenes[: args.limit]

    pending = [
        s
        for s in scenes
        if not ((panels_dir / str(s["panel"])).is_file() and (panels_dir / str(s["panel"])).stat().st_size >= MIN_VALID_BYTES)
    ]
    skipped = len(scenes) - len(pending)
    log(
        f"[Panels] Total={len(scenes)} | Already exist (skipped)={skipped} | "
        f"To generate={len(pending)} | Workers={args.workers}"
    )
    if not pending:
        log("[Panels] All panels already exist. Nothing to do!")
        return 0

    api_key = load_agnes_key()
    generated = 0
    errors: list[tuple[str, str]] = []

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {
            pool.submit(generate_one_panel, scene, panels_dir, api_key, args.use_char_refs): scene
            for scene in pending
        }
        done_count = 0
        for fut in as_completed(futures):
            done_count += 1
            panel_name, status = fut.result()
            if status in ("generated", "generated_end_card"):
                generated += 1
                log(f"  [{done_count}/{len(pending)}] OK   {panel_name} ({status})")
            elif status == "skipped":
                skipped += 1
                log(f"  [{done_count}/{len(pending)}] SKIP {panel_name}")
            else:
                errors.append((panel_name, status))
                log(f"  [{done_count}/{len(pending)}] FAIL {panel_name} -> {status}")

    log(f"\n[Summary] Generated={generated} | Skipped={skipped} | Failed={len(errors)}")
    if errors:
        log("Re-run scripts/generate_panels.py to resume and retry failed panels.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
