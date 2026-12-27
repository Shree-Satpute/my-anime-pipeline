#!/usr/bin/env python3
"""Upload rendered episode and vertical Shorts to YouTube as unlisted videos."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
from typing import Any

# Guard against broken system CA bundle env vars (e.g. missing PostgreSQL ca-bundle.crt)
for _env_var in ("REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "SSL_CERT_FILE"):
    _val = os.environ.get(_env_var, "")
    if _val and not pathlib.Path(_val).is_file():
        os.environ.pop(_env_var, None)

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
YOUTUBE_UPLOAD_SCOPE = "https://www.googleapis.com/auth/youtube.upload"
TOKEN_URI = "https://oauth2.googleapis.com/token"
RETRIABLE_STATUS_CODES = {500, 502, 503, 504}
CHUNK_SIZE_BYTES = 8 * 1024 * 1024


def get_youtube_client():
    """Authenticate using OAuth refresh token credentials from environment variables."""
    client_id = os.environ.get("YOUTUBE_CLIENT_ID", "").strip()
    client_secret = os.environ.get("YOUTUBE_CLIENT_SECRET", "").strip()
    refresh_token = os.environ.get("YOUTUBE_REFRESH_TOKEN", "").strip()

    missing = [
        name
        for name, value in (
            ("YOUTUBE_CLIENT_ID", client_id),
            ("YOUTUBE_CLIENT_SECRET", client_secret),
            ("YOUTUBE_REFRESH_TOKEN", refresh_token),
        )
        if not value
    ]
    if missing:
        raise EnvironmentError(
            f"Missing required YouTube environment variable(s): {', '.join(missing)}"
        )

    creds = Credentials(
        token=None,
        refresh_token=refresh_token,
        token_uri=TOKEN_URI,
        client_id=client_id,
        client_secret=client_secret,
        scopes=[YOUTUBE_UPLOAD_SCOPE],
    )
    creds.refresh(Request())
    return build("youtube", "v3", credentials=creds, cache_discovery=False)


def upload_video(
    youtube: Any,
    video_path: pathlib.Path,
    title: str,
    description: str,
    tags: list[str] | None = None,
    privacy_status: str = "unlisted",
    category_id: str = "1",
) -> str:
    """Upload a video MP4 with resumable upload and containsSyntheticMedia enabled."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    body: dict[str, Any] = {
        "snippet": {
            "title": title[:100],
            "description": description,
            "categoryId": category_id,
        },
        "status": {
            "privacyStatus": privacy_status,
            "selfDeclaredMadeForKids": False,
            "containsSyntheticMedia": True,
        },
    }
    if tags:
        body["snippet"]["tags"] = tags

    media = MediaFileUpload(
        str(video_path),
        mimetype="video/mp4",
        chunksize=CHUNK_SIZE_BYTES,
        resumable=True,
    )
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    print(f"Uploading '{video_path.name}' as '{title[:100]}' ({privacy_status})...", flush=True)
    response = None
    retries = 0
    while response is None:
        try:
            status, response = request.next_chunk()
            if status:
                print(f"  Progress: {int(status.progress() * 100)}%", flush=True)
        except HttpError as err:
            if err.resp.status in RETRIABLE_STATUS_CODES and retries < 5:
                retries += 1
                wait_s = 2 ** retries
                print(f"  Transient HTTP {err.resp.status}; retrying in {wait_s}s...", flush=True)
                time.sleep(wait_s)
                continue
            raise

    video_id = response["id"]
    print(f"Uploaded: https://youtu.be/{video_id} (synthetic flag=True)", flush=True)
    return video_id


def load_episode_metadata(episode_dir: pathlib.Path, episode_name: str) -> tuple[str, list[Any]]:
    """Read title and scenes list from storyboard.json when available."""
    storyboard_path = episode_dir / "storyboard.json"
    if storyboard_path.is_file():
        try:
            data = json.loads(storyboard_path.read_text(encoding="utf-8"))
            title = str(data.get("episode_title") or data.get("title") or "").strip()
            scenes = data.get("scenes") or []
            return (title or f"SS Frame Studios - {episode_name.upper()}"), scenes
        except Exception:
            pass
    return f"SS Frame Studios - {episode_name.upper()}", []


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upload episode and Shorts to YouTube (unlisted).")
    parser.add_argument(
        "--episode",
        default="ep01",
        help="Episode folder name under episodes/ (default: ep01)",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--only-episode",
        action="store_true",
        help="Upload ONLY final_<episode>.mp4 (skip Shorts).",
    )
    group.add_argument(
        "--only-shorts",
        action="store_true",
        help="Upload ONLY episodes/<episode>/shorts/short_*.mp4 (skip main episode).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    episode_name = args.episode
    episode_dir = REPO_ROOT / "episodes" / episode_name
    final_mp4 = episode_dir / f"final_{episode_name}.mp4"
    shorts_dir = episode_dir / "shorts"

    do_episode = not args.only_shorts
    do_shorts = not args.only_episode

    episode_title, scenes = load_episode_metadata(episode_dir, episode_name)
    if not scenes:
        print(f"No scenes defined for {episode_name}; skipping YouTube upload.", flush=True)
        return 0

    if do_episode and not final_mp4.is_file():
        raise FileNotFoundError(f"Final episode video not found: {final_mp4}")

    short_files = sorted(shorts_dir.glob("short_*.mp4")) if (do_shorts and shorts_dir.is_dir()) else []
    if not short_files and do_shorts and shorts_dir.is_dir():
        short_files = sorted(shorts_dir.glob("*.mp4"))

    if not do_episode and not short_files:
        print(f"No short MP4 files found in {shorts_dir}; skipping YouTube upload.", flush=True)
        return 0

    youtube = get_youtube_client()

    if do_episode:
        upload_video(
            youtube=youtube,
            video_path=final_mp4,
            title=episode_title,
            description=(
                f"Automated manga-to-anime episode ({episode_name}) by SS Frame Studios.\n\n"
                "Created with AI-assisted imagery, motion, and voice synthesis."
            ),
            tags=["anime", "manga", "SS Frame Studios", episode_name],
            privacy_status="unlisted",
        )

    if do_shorts:
        if not short_files:
            print(f"No short MP4 files found in {shorts_dir}.", flush=True)
        for short_mp4 in short_files:
            stem_label = short_mp4.stem.replace("_short", "").replace("_", " ").title()
            short_title = f"{episode_title} - {stem_label} #Shorts"
            if len(short_title) > 100:
                short_title = f"{short_title[:92].rstrip()} #Shorts"
            upload_video(
                youtube=youtube,
                video_path=short_mp4,
                title=short_title,
                description=(
                    f"Clip from {episode_title} by SS Frame Studios. #Shorts #Anime\n\n"
                    "Created with AI-assisted imagery, motion, and voice synthesis."
                ),
                tags=["Shorts", "anime", "manga", "SS Frame Studios", episode_name],
                privacy_status="unlisted",
            )

    print(
        f"Done! Uploaded main_episode={do_episode}, shorts={len(short_files) if do_shorts else 0}.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
