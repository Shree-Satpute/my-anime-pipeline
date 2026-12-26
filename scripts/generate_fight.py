#!/usr/bin/env python3
"""Scan all episodes/*/storyboard.json files and generate missing fight clips.

Features:
- Supports field aliases: clip/fight_clip, panel/panel_file/source_panel, prompt/motion_prompt.
- Multi-key rotation with automatic failover on quota/rate-limit errors:
  AGNES_API_KEY_1 / AGNES_API_KEY_2 / AGNES_API_KEY
  HF_TOKEN / HF_TOKEN_1 / HF_TOKEN_2 / HF_TOKEN_3 / HF_TOKEN_4 / HF_TOKEN_5 / HF_TOKEN_6
- Patient Agnes AI retries (6 attempts, 25s wait on 503 video_queue_full).
- Automatic schema-inspecting Hugging Face ZeroGPU Image-to-Video fallback across
  multiple active public Spaces (never crashes on renamed parameters or int/str types).
- Supports --limit N for quick verification or batched runs.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import sys
import time
from typing import Any

import requests

# Guard against broken system CA bundle env vars (e.g. missing PostgreSQL ca-bundle.crt)
for _env_var in ("REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "SSL_CERT_FILE"):
    _val = os.environ.get(_env_var, "")
    if _val and not pathlib.Path(_val).is_file():
        os.environ.pop(_env_var, None)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
EPISODES_DIR = REPO_ROOT / "episodes"
MCP_CONFIG_PATH = pathlib.Path.home() / ".gemini" / "config" / "mcp_config.json"

DEFAULT_FIGHT_PROMPT = (
    "Fast cinematic dark anime action shot with crisp linework, dramatic lighting, "
    "and smooth dynamic motion."
)
NEGATIVE_PROMPT = (
    "extra people, extra limbs, morphing, distorted anatomy, sudden scene cut, "
    "random objects, text, speech bubbles, watermark"
)

AGNES_MAX_ATTEMPTS = 2
AGNES_RETRY_DELAY_S = 15
AGNES_COOLDOWN_S = 600  # Skip Agnes for 10 minutes after 2 consecutive 503 queue_full errors

TARGET_WIDTH = 1280
TARGET_HEIGHT = 720
TARGET_FPS = 16

# Fast Wan 2.2 Lightning Spaces first (~15-25s/clip), LTX-2.5 last.
HF_I2V_SPACES = [
    "AST-1320/Wan-2.2-14B-Image-to-Video-Lightning",
    "Saravutw/WAN2.2_I2V_LIGHTNING_4-8step_custom",
    "Lightricks/LTX-2-3",
    "alexnasa/ltx-2-TURBO",
    "Lightricks/LTX-2.5",
]

PREFERRED_ENDPOINTS = ("/run", "/generate_video", "/generate", "/infer", "/predict")


def load_tokens() -> tuple[list[str], list[str]]:
    """Load deduplicated Agnes API keys and HF tokens from env (or local mcp_config.json)."""
    agnes_keys: list[str] = []
    for var in ("AGNES_API_KEY_1", "AGNES_API_KEY_2", "AGNES_API_KEY"):
        val = os.environ.get(var, "").strip()
        if val and val not in agnes_keys:
            agnes_keys.append(val)

    hf_tokens: list[str] = []
    for var in (
        "HF_TOKEN",
        "HF_TOKEN_1",
        "HF_TOKEN_2",
        "HF_TOKEN_3",
        "HF_TOKEN_4",
        "HF_TOKEN_5",
        "HF_TOKEN_6",
    ):
        val = os.environ.get(var, "").strip()
        if val and val not in hf_tokens:
            hf_tokens.append(val)

    if (not agnes_keys or not hf_tokens) and MCP_CONFIG_PATH.is_file():
        try:
            cfg = json.loads(MCP_CONFIG_PATH.read_text(encoding="utf-8")).get("mcpServers", {})
            if not agnes_keys:
                local_agnes = (cfg.get("agnes-mcp", {}).get("env") or {}).get(
                    "AGNES_API_KEY", ""
                ).strip()
                if local_agnes:
                    agnes_keys.append(local_agnes)
            if not hf_tokens:
                hf_auth = (cfg.get("huggingface", {}).get("headers") or {}).get("Authorization", "")
                if hf_auth.lower().startswith("bearer "):
                    local_hf = hf_auth[7:].strip()
                    if local_hf:
                        hf_tokens.append(local_hf)
        except Exception as exc:
            print(f"[Config] Could not read {MCP_CONFIG_PATH}: {exc}", flush=True)

    return agnes_keys, hf_tokens


def _is_quota_or_rate_error(message: str) -> bool:
    """Return True when an API error indicates exhausted quota or rate limit."""
    low = message.lower()
    return any(
        token in low
        for token in (
            "exceeded your free zerogpu quota",
            "exceeded your zerogpu runs limit",
            "insufficient_user_quota",
            "quota",
            "rate limit",
            "too many requests",
            "http 429",
            "http 402",
            "http 403",
        )
    )


def _resolve_panel_path(episode_dir: pathlib.Path, raw_ref: object) -> pathlib.Path | None:
    if not raw_ref:
        return None
    ref_str = str(raw_ref).strip()
    if not ref_str:
        return None
    # Accept both full repo-relative paths ('episodes/ep01/panels/panel_011.png') and bare filenames
    for candidate in (
        REPO_ROOT / ref_str,
        episode_dir / ref_str,
        episode_dir / "panels" / ref_str,
        pathlib.Path(ref_str),
    ):
        if candidate.is_file():
            return candidate.resolve()
    return None


def find_missing_fight_jobs() -> list[dict[str, Any]]:
    """Scan episodes/*/storyboard.json for fight scenes whose MP4 does not exist yet."""
    jobs: list[dict[str, Any]] = []
    if not EPISODES_DIR.is_dir():
        return jobs

    for storyboard_path in sorted(EPISODES_DIR.glob("*/storyboard.json")):
        episode_dir = storyboard_path.parent
        try:
            data = json.loads(storyboard_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[Scan] Skipping unreadable storyboard {storyboard_path}: {exc}", flush=True)
            continue

        scenes = data.get("scenes") or []
        last_panel_path: pathlib.Path | None = None

        for idx, scene in enumerate(scenes, start=1):
            scene_id = str(scene.get("id") or f"scene_{idx}")
            scene_type = str(scene.get("type", "")).strip().lower()

            panel_ref = (
                scene.get("source_panel")
                or scene.get("panel_file")
                or scene.get("panel")
                or scene.get("reference_panel")
                or scene.get("image")
            )
            resolved_panel = _resolve_panel_path(episode_dir, panel_ref)
            if resolved_panel is not None:
                last_panel_path = resolved_panel

            if scene_type != "fight":
                continue

            clip_name = scene.get("fight_clip") or scene.get("clip")
            if not clip_name:
                print(
                    f"[Scan] {episode_dir.name}/{scene_id}: missing 'clip'/'fight_clip' field, skipping.",
                    flush=True,
                )
                continue

            out_path = episode_dir / "fights" / str(clip_name)
            if out_path.is_file():
                print(f"[Scan] {episode_dir.name}/{scene_id}: {out_path.name} already exists, skipping.", flush=True)
                continue

            anchor_panel = resolved_panel if resolved_panel is not None else last_panel_path
            prompt_text = str(scene.get("motion_prompt") or scene.get("prompt") or DEFAULT_FIGHT_PROMPT).strip()

            jobs.append(
                {
                    "episode": episode_dir.name,
                    "scene_id": scene_id,
                    "out_path": out_path,
                    "prompt": prompt_text,
                    "duration": float(scene.get("duration", 3.0)),
                    "panel_path": anchor_panel,
                    "image_url": str(scene.get("image_url") or "").strip(),
                }
            )

    return jobs


def try_agnes(job: dict[str, Any], agnes_key: str, agnes_state: dict[str, Any]) -> bool:
    """Attempt Agnes agnes-video-2.5-flash with a 10-minute 503 circuit-breaker."""
    if not agnes_key:
        return False

    headers = {"Authorization": f"Bearer {agnes_key}", "Content-Type": "application/json"}
    model = "agnes-video-2.5-flash"
    seconds = str(max(4, min(12, round(job["duration"]))))
    out_path: pathlib.Path = job["out_path"]

    payload: dict[str, Any] = {
        "model": model,
        "prompt": job["prompt"],
        "negative_prompt": NEGATIVE_PROMPT,
        "seconds": seconds,
        "size": "720P",
    }
    if job["image_url"]:
        payload["mode"] = "keyframe"
        payload["first_frame"] = job["image_url"]
    else:
        payload["mode"] = "text"
        payload["aspect_ratio"] = "16:9"

    video_id = None
    consecutive_503 = 0
    for attempt in range(1, AGNES_MAX_ATTEMPTS + 1):
        try:
            resp = requests.post(
                "https://apihub.agnes-ai.com/v1/videos",
                json=payload,
                headers=headers,
                timeout=60,
            )
            if resp.status_code >= 400:
                body = resp.text[:500]
                print(
                    f"[Agnes] SUBMIT ({model}, attempt {attempt}) HTTP {resp.status_code}: {body}",
                    flush=True,
                )
                # Some Agnes 2.5 Flash routes reject negative_prompt; strip once and retry immediately.
                if resp.status_code == 400 and "negative_prompt" in body and "negative_prompt" in payload:
                    payload.pop("negative_prompt", None)
                    print("[Agnes] Stripped unsupported negative_prompt field and retrying once.", flush=True)
                    continue
                if resp.status_code in (402, 403) or _is_quota_or_rate_error(f"HTTP {resp.status_code}: {body}"):
                    if resp.status_code == 429 and attempt < AGNES_MAX_ATTEMPTS:
                        time.sleep(AGNES_RETRY_DELAY_S)
                        continue
                    raise RuntimeError(f"HTTP {resp.status_code}: {body}")
                if resp.status_code == 503 and "video_queue_full" in body:
                    consecutive_503 += 1
                    agnes_state["consecutive_503"] = agnes_state.get("consecutive_503", 0) + 1
                    if agnes_state["consecutive_503"] >= 2:
                        agnes_state["cooldown_until"] = time.time() + AGNES_COOLDOWN_S
                        print(
                            f"[Agnes] Circuit-breaker tripped after 2 consecutive 503 queue_full errors; "
                            f"skipping Agnes for {AGNES_COOLDOWN_S // 60} minutes.",
                            flush=True,
                        )
                        return False
                if resp.status_code in (500, 503) and attempt < AGNES_MAX_ATTEMPTS:
                    time.sleep(AGNES_RETRY_DELAY_S)
                    continue
                break
            agnes_state["consecutive_503"] = 0
            data = resp.json()
            print(f"[Agnes] SUBMIT ({model}, attempt {attempt}) OK:", json.dumps(data), flush=True)
            video_id = data.get("video_id") or data.get("id")
            break
        except requests.RequestException as exc:
            print(f"[Agnes] SUBMIT ({model}, attempt {attempt}) ERROR: {exc}", flush=True)
            if attempt < AGNES_MAX_ATTEMPTS:
                time.sleep(AGNES_RETRY_DELAY_S)
                continue
            break

    if not video_id:
        if consecutive_503 >= AGNES_MAX_ATTEMPTS:
            print("[Agnes] Queue full; moving immediately to Hugging Face ZeroGPU.", flush=True)
        return False

    poll_url = f"https://apihub.agnes-ai.com/agnesapi?video_id={video_id}&model_name={model}"
    start = time.time()
    while time.time() - start < 360:
        try:
            resp = requests.get(poll_url, headers=headers, timeout=60)
            resp.raise_for_status()
            res = resp.json()
        except Exception as exc:
            print(f"[Agnes] POLL RETRY: {exc}", flush=True)
            time.sleep(5)
            continue

        status = res.get("status")
        progress = res.get("progress")
        print(f"[Agnes {int(time.time() - start)}s] status={status} progress={progress}", flush=True)
        if status == "completed":
            vurl = res.get("video_url") or res.get("remixed_from_video_id")
            if not vurl:
                print("[Agnes] Missing video_url in response:", json.dumps(res), flush=True)
                return False
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with requests.get(vurl, stream=True, timeout=120) as dl:
                dl.raise_for_status()
                with out_path.open("wb") as fh:
                    for chunk in dl.iter_content(chunk_size=65536):
                        if chunk:
                            fh.write(chunk)
            print(f"[Agnes] SAVED: {out_path} ({out_path.stat().st_size} bytes)", flush=True)
            return True
        if status == "failed":
            print("[Agnes] FAILED:", json.dumps(res), flush=True)
            return False
        time.sleep(5)

    print("[Agnes] TIMEOUT while polling.", flush=True)
    return False


def _extract_video_path(output: object) -> pathlib.Path | None:
    """Extract a local video filepath from a gradio_client return value."""
    if isinstance(output, str) and pathlib.Path(output).is_file():
        return pathlib.Path(output)
    if isinstance(output, dict):
        for key in ("video", "path"):
            val = output.get(key)
            if isinstance(val, str) and pathlib.Path(val).is_file():
                return pathlib.Path(val)
            if isinstance(val, dict):
                nested = _extract_video_path(val)
                if nested:
                    return nested
    if isinstance(output, (list, tuple)):
        for item in output:
            found = _extract_video_path(item)
            if found:
                return found
    return None


def _pick_i2v_endpoint(api_info: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """Pick the best named I2V endpoint from client.view_api(return_format='dict')."""
    endpoints: dict[str, Any] = api_info.get("named_endpoints") or {}
    if not endpoints:
        return None

    def score(ep_name: str, meta: dict[str, Any]) -> int:
        params = meta.get("parameters") or []
        names = [str(p.get("parameter_name") or "").lower() for p in params]
        has_img = any(
            k in n or "image" in str(p.get("component") or "").lower()
            for p, n in zip(params, names)
            for k in ("image", "first_frame", "input_img")
        )
        has_prompt = any("prompt" in n for n in names)
        if not (has_img and has_prompt):
            return -1
        base = 10
        if ep_name in PREFERRED_ENDPOINTS:
            base += 100 - PREFERRED_ENDPOINTS.index(ep_name) * 5
        return base

    best: tuple[int, str, dict[str, Any]] | None = None
    for ep_name, meta in endpoints.items():
        sc = score(ep_name, meta)
        if sc >= 0 and (best is None or sc > best[0]):
            best = (sc, ep_name, meta)
    return (best[1], best[2]) if best else None


def _coerce_value(val: Any, param: dict[str, Any]) -> Any:
    """Match a parameter's expected Python/Literal type cleanly so gradio_client never mismatches."""
    py_type = str((param.get("python_type") or {}).get("type") or "")
    if py_type.startswith("Literal["):
        if f"'{val}'" in py_type or f'"{val}"' in py_type:
            return val
        if isinstance(val, int) and str(val) in py_type:
            return val
        return param.get("parameter_default")
    if py_type == "int":
        try:
            return int(round(float(val)))
        except Exception:
            return param.get("parameter_default")
    if py_type == "float":
        try:
            return float(val)
        except Exception:
            return param.get("parameter_default")
    if py_type == "bool":
        return bool(val)
    return val


def try_hf_space_auto(space_id: str, job: dict[str, Any], hf_token: str) -> bool:
    """Inspect a Hugging Face I2V Space via view_api() and invoke it with matched types."""
    panel_path: pathlib.Path | None = job["panel_path"]
    if not panel_path or not panel_path.is_file():
        print(f"[HF:{space_id}] No anchor panel image found; skipping.", flush=True)
        return False

    from gradio_client import Client, handle_file

    client = Client(space_id, token=hf_token or None)
    api_info = client.view_api(print_info=False, return_format="dict")
    picked = _pick_i2v_endpoint(api_info)
    if not picked:
        print(f"[HF:{space_id}] No suitable I2V endpoint discovered; skipping.", flush=True)
        return False

    ep_name, meta = picked
    params: list[dict[str, Any]] = meta.get("parameters") or []
    duration_s = max(2.0, min(5.5, float(job["duration"])))

    # Request standard 720p (1280x720) at 16fps for fast ZeroGPU usage (~15s/clip).
    target_w, target_h, target_fps = TARGET_WIDTH, TARGET_HEIGHT, TARGET_FPS

    kwargs: dict[str, Any] = {}
    img_assigned = False
    for p in params:
        name = str(p.get("parameter_name") or "")
        low = name.lower()
        comp = str(p.get("component") or "").lower()
        default = p.get("parameter_default")

        if "last_image" in low or "end_image" in low or "last_frame" in low or "end_frame" in low:
            kwargs[name] = None
        elif (not img_assigned) and (
            comp == "image" or low in ("input_image", "image_path", "image", "first_frame", "img")
        ):
            kwargs[name] = handle_file(str(panel_path))
            img_assigned = True
        elif low in ("prompt", "text", "positive_prompt"):
            kwargs[name] = job["prompt"]
        elif "negative_prompt" in low:
            kwargs[name] = NEGATIVE_PROMPT
        elif low in ("duration", "duration_s", "duration_seconds"):
            kwargs[name] = _coerce_value(duration_s, p)
        elif low == "width":
            kwargs[name] = _coerce_value(target_w, p)
        elif low == "height":
            kwargs[name] = _coerce_value(target_h, p)
        elif low in ("fps", "frame_rate", "target_fps"):
            kwargs[name] = _coerce_value(target_fps, p)
        elif low == "frame_multiplier":
            kwargs[name] = _coerce_value(16, p)
        elif low in ("guidance_scale", "guidance_scale_2", "cfg_scale"):
            kwargs[name] = _coerce_value(1.0, p)
        elif low == "flow_shift":
            kwargs[name] = _coerce_value(2.0, p)
        elif low == "quality":
            kwargs[name] = _coerce_value(6, p)
        elif low == "randomize_seed":
            kwargs[name] = True
        elif low == "auto_len":
            kwargs[name] = False
        elif low == "video_component":
            kwargs[name] = True
        elif p.get("parameter_has_default"):
            kwargs[name] = default

    print(
        f"[HF:{space_id}] Calling {ep_name} ({duration_s:.1f}s, {target_w}x{target_h}@{target_fps}fps) "
        f"anchored on {panel_path.name}...",
        flush=True,
    )
    result = client.predict(api_name=ep_name, **kwargs)
    video_file = _extract_video_path(result)
    if not video_file:
        print(f"[HF:{space_id}] Unexpected output (no local file): {str(result)[:250]}", flush=True)
        return False

    out_path: pathlib.Path = job["out_path"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(video_file, out_path)
    print(f"[HF:{space_id}] SAVED: {out_path} ({out_path.stat().st_size} bytes)", flush=True)
    return True


def generate_job(
    job: dict[str, Any],
    agnes_keys: list[str],
    hf_tokens: list[str],
    exhausted_agnes: set[int],
    exhausted_hf: set[int],
    agnes_state: dict[str, Any],
) -> bool:
    """Try active Agnes keys (respecting 10-min circuit breaker), then fast Wan 2.2 / HF Spaces."""
    print(
        f"\n=== Generating {job['episode']}/{job['scene_id']} -> {job['out_path']} ===",
        flush=True,
    )

    now = time.time()
    cooldown_until = float(agnes_state.get("cooldown_until", 0.0))
    if now < cooldown_until:
        rem = int(cooldown_until - now)
        print(f"[Agnes] Circuit-breaker active ({rem}s remaining); jumping straight to Hugging Face.", flush=True)
    else:
        for idx, agnes_key in enumerate(agnes_keys, start=1):
            if idx in exhausted_agnes:
                print(f"[Agnes] Skipping key #{idx} (exhausted for this run).", flush=True)
                continue
            print(f"[Agnes] Trying key #{idx}/{len(agnes_keys)}...", flush=True)
            try:
                if try_agnes(job, agnes_key, agnes_state):
                    return True
            except Exception as exc:
                msg = f"{type(exc).__name__}: {exc}"
                print(f"[Agnes] Key #{idx} FAILED: {msg}", flush=True)
                if _is_quota_or_rate_error(msg):
                    exhausted_agnes.add(idx)
            if time.time() < float(agnes_state.get("cooldown_until", 0.0)):
                break

    for space_id in HF_I2V_SPACES:
        token_slots = list(enumerate(hf_tokens, start=1)) if hf_tokens else [(0, "")]
        for idx, hf_token in token_slots:
            if idx and idx in exhausted_hf:
                print(f"[HF:{space_id}] Skipping token #{idx} (exhausted for this run).", flush=True)
                continue
            slot_desc = f"token #{idx}/{len(hf_tokens)}" if idx else "anonymous"
            print(f"[HF:{space_id}] Trying {slot_desc}...", flush=True)
            try:
                if try_hf_space_auto(space_id, job, hf_token):
                    return True
            except Exception as exc:
                msg = f"{type(exc).__name__}: {exc}"
                print(f"[HF:{space_id}] ({slot_desc}) FAILED: {msg}", flush=True)
                if idx and _is_quota_or_rate_error(msg):
                    exhausted_hf.add(idx)
                    print(
                        f"[HF] Token #{idx} hit quota/rate limit; switching automatically to next token.",
                        flush=True,
                    )

    print(f"FAILED to generate {job['out_path']} across all backends and keys.", flush=True)
    return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate missing fight clips from storyboard.json.")
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional max number of missing fight clips to generate in this run (0 = all)",
    )
    parser.add_argument(
        "--max-runtime",
        type=int,
        default=2000,
        help="Stop cleanly after N seconds so CI saves partial progress (default: 2000s / ~33m; 0 = unlimited)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_start = time.time()
    jobs = find_missing_fight_jobs()
    if not jobs:
        print("No missing fight clips found across episodes/*/storyboard.json.", flush=True)
        return 0

    if args.limit > 0:
        jobs = jobs[: args.limit]

    agnes_keys, hf_tokens = load_tokens()
    print(
        f"Processing {len(jobs)} missing fight clip(s) | "
        f"Agnes keys={len(agnes_keys)} | HF tokens={len(hf_tokens)} | "
        f"max_runtime={args.max_runtime}s",
        flush=True,
    )

    exhausted_agnes: set[int] = set()
    exhausted_hf: set[int] = set()
    agnes_state: dict[str, Any] = {"consecutive_503": 0, "cooldown_until": 0.0}
    generated = 0
    failures = 0
    for job in jobs:
        elapsed = time.time() - run_start
        if args.max_runtime > 0 and elapsed >= args.max_runtime:
            print(
                f"[Runtime Guard] Reached {int(elapsed)}s >= {args.max_runtime}s; "
                "stopping cleanly to commit completed clips.",
                flush=True,
            )
            break
        if generate_job(job, agnes_keys, hf_tokens, exhausted_agnes, exhausted_hf, agnes_state):
            generated += 1
        else:
            failures += 1

    remaining = len(find_missing_fight_jobs())
    print(
        f"Summary: generated={generated} | failed={failures} | remaining_missing={remaining}",
        flush=True,
    )
    if failures and generated == 0 and (args.max_runtime <= 0 or (time.time() - run_start) < args.max_runtime):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
