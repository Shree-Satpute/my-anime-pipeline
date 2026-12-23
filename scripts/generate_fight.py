import json
import os
import pathlib
import shutil
import time
import urllib.error
import urllib.request

# Guard against broken system CA bundle env vars (e.g. missing PostgreSQL ca-bundle.crt)
for _env_var in ("REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "SSL_CERT_FILE"):
    _val = os.environ.get(_env_var, "")
    if _val and not pathlib.Path(_val).is_file():
        os.environ.pop(_env_var, None)

MCP_CONFIG_PATH = pathlib.Path.home() / ".gemini" / "config" / "mcp_config.json"
REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
PANEL_02_PATH = REPO_ROOT / "episodes" / "ep01" / "panels" / "panel_02.png"
PANEL_02_URL = os.getenv(
    "PANEL_02_URL",
    "https://platform-outputs.agnes-ai.space/images/t2i/"
    "task_uNN6yBjLTLIsNl87NresYCqpWh6xpsIs/"
    "output_370dbfb522cd4deab362382103dacc5e.png",
)
OUT_PATH = REPO_ROOT / "episodes" / "ep01" / "fights" / "fight_01.mp4"

PROMPT = (
    "Fast explosive dark anime sword-slash action sequence in heavy pouring rain at night. "
    "His glowing cyan-blue eyes flare intensely with lightning trails, he violently unsheathes "
    "his katana and whips a blazing horizontal blue-white energy slash right across the camera "
    "frame, scattering slicing raindrops, electric sparks, and intense black ink speed lines. "
    "Dynamic camera shake and punchy anime sakuga impact frame."
)
NEGATIVE_PROMPT = (
    "blurry, low quality, static, deformed, bad anatomy, watermark, subtitles, text, "
    "overexposed, still picture, messy background"
)

AGNES_MAX_ATTEMPTS = 2
AGNES_RETRY_DELAY_S = 10


def load_tokens() -> tuple[str, str]:
    """Load AGNES_API_KEY and optional Hugging Face token from env or mcp_config.json."""
    agnes_key = os.getenv("AGNES_API_KEY", "").strip()
    hf_token = os.getenv("HF_TOKEN", "").strip()

    if MCP_CONFIG_PATH.is_file():
        cfg = json.loads(MCP_CONFIG_PATH.read_text(encoding="utf-8")).get("mcpServers", {})
        if not agnes_key:
            agnes_key = (cfg.get("agnes-mcp", {}).get("env") or {}).get("AGNES_API_KEY", "").strip()
        if not hf_token:
            hf_auth = (cfg.get("huggingface", {}).get("headers") or {}).get("Authorization", "")
            if hf_auth.lower().startswith("bearer "):
                hf_token = hf_auth[7:].strip()

    return agnes_key, hf_token


def try_agnes(agnes_key: str) -> bool:
    """Attempt Agnes agnes-video-2.5-flash up to AGNES_MAX_ATTEMPTS times."""
    if not agnes_key:
        print("[Agnes] AGNES_API_KEY not configured; falling back to Hugging Face ZeroGPU.", flush=True)
        return False

    headers = {"Authorization": f"Bearer {agnes_key}", "Content-Type": "application/json"}
    model = "agnes-video-2.5-flash"
    payload = {
        "model": model,
        "mode": "keyframe",
        "prompt": PROMPT,
        "seconds": "4",
        "size": "720P",
        "first_frame": PANEL_02_URL,
    }

    video_id = None
    queue_full_count = 0
    for attempt in range(1, AGNES_MAX_ATTEMPTS + 1):
        req = urllib.request.Request(
            "https://apihub.agnes-ai.com/v1/videos",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            print(f"[Agnes] SUBMIT ({model}, attempt {attempt}) OK:", json.dumps(data), flush=True)
            video_id = data.get("video_id") or data.get("id")
            break
        except urllib.error.HTTPError as err:
            body = err.read().decode("utf-8", errors="replace")[:500]
            print(f"[Agnes] SUBMIT ({model}, attempt {attempt}) HTTP {err.code}: {body}", flush=True)
            if err.code == 503 and "video_queue_full" in body:
                queue_full_count += 1
            if err.code in (429, 500, 503) and attempt < AGNES_MAX_ATTEMPTS:
                time.sleep(AGNES_RETRY_DELAY_S)
                continue
            break

    if not video_id:
        if queue_full_count >= AGNES_MAX_ATTEMPTS:
            print(
                f"[Agnes] Queue full after {AGNES_MAX_ATTEMPTS} tries; falling back to Hugging Face ZeroGPU.",
                flush=True,
            )
        else:
            print("[Agnes] Failed to queue job; falling back to Hugging Face ZeroGPU.", flush=True)
        return False

    poll_url = f"https://apihub.agnes-ai.com/agnesapi?video_id={video_id}&model_name={model}"
    start = time.time()
    while time.time() - start < 360:
        req = urllib.request.Request(poll_url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                res = json.loads(resp.read().decode("utf-8"))
        except Exception as err:
            print("[Agnes] POLL RETRY:", err, flush=True)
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
            OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(vurl, OUT_PATH)
            print(f"[Agnes] SAVED: {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)", flush=True)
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


def try_hf_ltx25(hf_token: str) -> bool:
    """Fallback #1: Official Lightricks/LTX-2.5 ZeroGPU Space (720p+ I2V with audio)."""
    from gradio_client import Client, handle_file

    space_id = "Lightricks/LTX-2.5"
    print(f"[HF:{space_id}] Connecting...", flush=True)
    client = Client(space_id, token=hf_token or None)

    height, width = 704, 1280
    try:
        dims = client.predict(path=handle_file(str(PANEL_02_PATH)), api_name="/set_dims_from_image")
        if isinstance(dims, (list, tuple)) and len(dims) == 2:
            h_val, w_val = int(round(dims[0])), int(round(dims[1]))
            if w_val >= h_val and 512 <= h_val <= 1088 and 512 <= w_val <= 1536:
                height, width = h_val, w_val
    except Exception as exc:
        print(f"[HF:{space_id}] Could not auto-detect dims ({exc}); using {width}x{height}.", flush=True)

    print(f"[HF:{space_id}] Generating 3.0s clip at {width}x{height} from {PANEL_02_PATH.name}...", flush=True)
    result = client.predict(
        prompt=PROMPT,
        image_path=handle_file(str(PANEL_02_PATH)),
        height=height,
        width=width,
        duration_s=3.0,
        seed=42,
        decoder="conv",
        auto_len=False,
        randomize_seed=True,
        do_enhance=True,
        api_name="/run",
    )
    video_file = _extract_video_path(result)
    if not video_file:
        print(f"[HF:{space_id}] Unexpected output (no local file): {result}", flush=True)
        return False

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(video_file, OUT_PATH)
    print(f"[HF:{space_id}] SAVED: {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)", flush=True)
    return True


def try_hf_wan22(hf_token: str) -> bool:
    """Fallback #2: AST-1320/Wan-2.2-14B-Image-to-Video-Lightning ZeroGPU Space."""
    from gradio_client import Client, handle_file

    space_id = "AST-1320/Wan-2.2-14B-Image-to-Video-Lightning"
    print(f"[HF:{space_id}] Connecting...", flush=True)
    client = Client(space_id, token=hf_token or None)

    print(f"[HF:{space_id}] Generating 3.5s clip from {PANEL_02_PATH.name}...", flush=True)
    result = client.predict(
        input_image=handle_file(str(PANEL_02_PATH)),
        last_image=None,
        prompt=PROMPT,
        steps=6,
        negative_prompt=NEGATIVE_PROMPT,
        duration_seconds=3.5,
        guidance_scale=1,
        guidance_scale_2=1,
        seed=0,
        randomize_seed=True,
        quality=6,
        scheduler="UniPCMultistep",
        flow_shift=3.0,
        frame_multiplier="16",
        safe_mode=True,
        auto_lora_enabled=True,
        video_component=True,
        api_name="/generate_video",
    )
    video_file = _extract_video_path(result)
    if not video_file:
        print(f"[HF:{space_id}] Unexpected output (no local file): {result}", flush=True)
        return False

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(video_file, OUT_PATH)
    print(f"[HF:{space_id}] SAVED: {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)", flush=True)
    return True


def main() -> int:
    if not PANEL_02_PATH.is_file():
        raise FileNotFoundError(f"Missing panel_02.png: {PANEL_02_PATH}")

    agnes_key, hf_token = load_tokens()
    if try_agnes(agnes_key):
        return 0

    for label, fn in (
        ("Lightricks/LTX-2.5", try_hf_ltx25),
        ("AST-1320/Wan-2.2-14B-Image-to-Video-Lightning", try_hf_wan22),
    ):
        try:
            if fn(hf_token):
                return 0
        except Exception as exc:
            print(f"[HF:{label}] FAILED: {type(exc).__name__}: {exc}", flush=True)

    print("All video generation backends failed.", flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
