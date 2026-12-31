"""Download pretrained multimodal & text emotion checkpoints from GitHub Releases.

Usage:
    python download_models.py
    python download_models.py --tag v1.0.0 --repo teamcho123-lgtm/CD_KHDL
    python download_models.py --force
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

DEFAULT_REPO = "teamcho123-lgtm/CD_KHDL"
DEFAULT_TAG = "v1.0.0"
DEFAULT_DEST = Path("results") / "multimodal_bilingual_gpu" / "1986"
CHUNK_SIZE = 1024 * 1024  # 1 MiB

RELEASE_FILES = [
    {
        "filename": "multimodal_classifier.pt",
        "sha256": "e8475926e02639995e916e6b459d08bd1016cf00095f5c0f56226da471e164f6",
        "local_fallback": None,
        "approx_size": "~1.37 GB",
    },
    {
        "filename": "text_emotion_head.pt",
        "sha256": "65efe8f0ebcaade793fc10d5a6b86ac2e483708c00b886caa64424c9f61cfb87",
        "local_fallback": None,
        "approx_size": "~81.9 MB",
    },
    {
        "filename": "calibration_config.json",
        "sha256": "e26c202c9c7f9133947096dbeb9cd37384d51b20b87224b8f30143092016c75d",
        "local_fallback": Path("docs") / "metrics" / "calibration_config.json",
        "approx_size": "~5 KB",
    },
]


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().lower()


def format_mb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def download_file(
    url: str,
    dest_path: Path,
    expected_sha256: str,
    token: Optional[str] = None,
    skip_verify: bool = False,
) -> None:
    headers = {"User-Agent": "CD_KHDL-model-downloader/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(url, headers=headers)
    part_path = dest_path.with_name(f"{dest_path.name}.part")

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            total_header = resp.headers.get("Content-Length")
            total_bytes = int(total_header) if total_header and total_header.isdigit() else 0
            downloaded = 0
            last_pct = -1

            with part_path.open("wb") as out:
                while True:
                    chunk = resp.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if total_bytes > 0:
                        pct = int(downloaded * 100 / total_bytes)
                        if pct != last_pct and (pct % 5 == 0 or pct == 100):
                            print(
                                f"\r  Downloading {dest_path.name}: "
                                f"{format_mb(downloaded)} / {format_mb(total_bytes)} ({pct}%)",
                                end="",
                                flush=True,
                            )
                            last_pct = pct
                    else:
                        print(
                            f"\r  Downloading {dest_path.name}: {format_mb(downloaded)}",
                            end="",
                            flush=True,
                        )
            print()

        if not skip_verify:
            print(f"  Verifying SHA-256 for {dest_path.name}...")
            actual = compute_sha256(part_path)
            if actual != expected_sha256.lower():
                raise ValueError(
                    f"SHA-256 mismatch for {dest_path.name}:\n"
                    f"  expected: {expected_sha256}\n"
                    f"  actual:   {actual}"
                )

        os.replace(part_path, dest_path)
        print(f"  OK -> {dest_path}")
    finally:
        if part_path.exists():
            part_path.unlink(missing_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download trained checkpoints from GitHub Releases for CD_KHDL."
    )
    parser.add_argument("--repo", default=DEFAULT_REPO, help=f"GitHub repo (default: {DEFAULT_REPO})")
    parser.add_argument("--tag", default=DEFAULT_TAG, help=f"Release tag (default: {DEFAULT_TAG})")
    parser.add_argument(
        "--dest",
        type=Path,
        default=DEFAULT_DEST,
        help=f"Destination directory (default: {DEFAULT_DEST.as_posix()})",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Optional GitHub token (or set GITHUB_TOKEN / GH_TOKEN) for private repos.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if a verified file already exists.",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip SHA-256 verification after downloading.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    dest_dir: Path = args.dest if args.dest.is_absolute() else (repo_root / args.dest)
    dest_dir.mkdir(parents=True, exist_ok=True)

    token = (
        args.token
        or os.environ.get("GITHUB_TOKEN", "").strip()
        or os.environ.get("GH_TOKEN", "").strip()
        or None
    )

    print(f"Target directory: {dest_dir}")
    print(f"Release source:   https://github.com/{args.repo}/releases/tag/{args.tag}\n")

    for entry in RELEASE_FILES:
        filename = entry["filename"]
        expected = entry["sha256"]
        target = dest_dir / filename

        if target.is_file() and not args.force:
            if args.skip_verify or compute_sha256(target) == expected.lower():
                print(f"[SKIP] {filename} already present and verified.")
                continue
            print(f"[WARN] {filename} exists but SHA-256 mismatch; re-downloading.")

        fallback_rel = entry["local_fallback"]
        if fallback_rel is not None and not args.force:
            fallback_path = repo_root / fallback_rel
            if fallback_path.is_file() and (
                args.skip_verify or compute_sha256(fallback_path) == expected.lower()
            ):
                shutil.copy2(fallback_path, target)
                print(f"[COPY] {filename} copied from local {fallback_rel.as_posix()} (SHA-256 verified).")
                continue

        url = f"https://github.com/{args.repo}/releases/download/{args.tag}/{filename}"
        print(f"[GET] {filename} ({entry['approx_size']}) <- {url}")
        try:
            download_file(
                url=url,
                dest_path=target,
                expected_sha256=expected,
                token=token,
                skip_verify=args.skip_verify,
            )
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                print(
                    f"\n[ERROR] HTTP 404 for {filename}.\n"
                    f"Please verify that Release '{args.tag}' has been published with all 3 files attached:\n"
                    f"  https://github.com/{args.repo}/releases\n"
                    f"Required assets: multimodal_classifier.pt, text_emotion_head.pt, calibration_config.json",
                    file=sys.stderr,
                )
            elif exc.code in (401, 403):
                print(
                    f"\n[ERROR] HTTP {exc.code} downloading {filename}. "
                    "If the repository is private, pass --token or set GITHUB_TOKEN.",
                    file=sys.stderr,
                )
            else:
                print(f"\n[ERROR] HTTP {exc.code} downloading {filename}: {exc.reason}", file=sys.stderr)
            return 1
        except Exception as exc:
            print(f"\n[ERROR] Failed to download {filename}: {exc}", file=sys.stderr)
            return 1

    print("\nAll required model files are ready. Start the server with:")
    print("  uvicorn api.main:app --host 127.0.0.1 --port 8000")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
