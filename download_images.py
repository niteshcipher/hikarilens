import argparse
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import requests

# Set PEXELS_API_KEY in your environment before running this script.
API_KEY = os.environ.get("PEXELS_API_KEY", "")
HEADERS = {"Authorization": API_KEY}

DATASET_DIR = Path("dataset")
MANIFEST_FILE = DATASET_DIR / ".pexels_manifest.json"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Matches the 4 folders expected by train_cnn.py and app.py
CLASSES = {
    "star_photos": [
        "milky way night sky",
        "starry night sky stars",
        "stars cosmos night dark",
        "astrophotography milky way",
        "constellations starry sky",
        "desert night sky stars",
        "mountain milky way stars",
        "galaxy night sky stars",
    ],
    "clear": [
        "clear night sky",
        "clear dark night sky",
        "moon clear night sky",
        "night sky blue clear",
        "crescent moon night sky",
        "full moon clear night",
        "calm clear night horizon",
        "twilight clear sky dusk",
    ],
    "partly_cloudy": [
        "partly cloudy night sky",
        "scattered clouds night sky",
        "moon behind clouds night",
        "night sky with clouds",
        "clouds stars night sky",
        "broken clouds moonlight",
        "dramatic clouds dusk sky",
        "evening sky scattered clouds",
    ],
    "cloudy": [
        "cloudy night sky",
        "overcast night sky",
        "dark storm clouds night",
        "heavy clouds night sky",
        "thick clouds dark sky",
        "overcast dark sky clouds",
        "rain clouds night sky",
        "moody dark cloudy sky",
    ],
}

# Keywords in Pexels alt text that usually indicate off-topic non-sky photos
BLOCKED_ALT_TERMS = {
    "wedding", "bride", "groom", "selfie", "portrait of", "coffee", "food",
    "restaurant", "bedroom", "living room", "kitchen", "office", "laptop",
    "smartphone", "makeup", "fashion", "birthday", "cake", "dog ", "cat ",
    "puppy", "kitten", "neon sign", "interior", "crowd at", "concert",
    "fireworks", "festival", "christmas", "halloween", "pumpkin",
}

# Positive keywords: if alt text is non-empty, require at least one sky-related term
REQUIRED_ALT_TERMS = {
    "sky", "star", "milky", "moon", "cloud", "night", "cosmos", "galaxy",
    "constellation", "astro", "dusk", "twilight", "evening", "overcast",
    "storm", "horizon", "universe", "space", "aurora", "nebula", "darkness",
    "midnight", "lunar", "eclipse", "meteor", "comet", "atmosphere",
}

lock = threading.Lock()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_manifest() -> dict:
    if MANIFEST_FILE.exists():
        try:
            with open(MANIFEST_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"photo_ids": {}, "hashes": {}}


def save_manifest(manifest: dict) -> None:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_FILE, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def is_valid_image_bytes(data: bytes, min_dim: int = 200) -> tuple[bool, str]:
    if len(data) < 5_000:
        return False, "too_small_bytes"
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return False, "decode_error"
    h, w = img.shape[:2]
    if min(h, w) < min_dim:
        return False, "low_res"
    # Reject flat/solid images (e.g., blank black/white frames)
    if float(np.std(img)) < 3.0:
        return False, "flat_image"
    return True, "ok"


def scan_existing_class(class_name: str, manifest: dict) -> int:
    folder = DATASET_DIR / class_name
    folder.mkdir(parents=True, exist_ok=True)
    valid_count = 0
    for path in folder.iterdir():
        if not path.is_file():
            continue
        if path.suffix.lower() not in IMAGE_EXTS:
            continue
        try:
            data = path.read_bytes()
        except Exception:
            continue
        ok, _ = is_valid_image_bytes(data, min_dim=64)
        if not ok:
            continue
        digest = sha256_bytes(data)
        manifest["hashes"].setdefault(digest, class_name)
        # Track existing Pexels ID if saved by this script
        if "_pexels_" in path.stem:
            pid = path.stem.split("_pexels_")[-1]
            if pid.isdigit():
                manifest["photo_ids"].setdefault(pid, class_name)
        valid_count += 1
    return valid_count


def is_relevant_photo(photo: dict) -> bool:
    alt = (photo.get("alt") or "").strip().lower()
    if not alt:
        return True
    for term in BLOCKED_ALT_TERMS:
        if term in alt:
            return False
    return any(term in alt for term in REQUIRED_ALT_TERMS)


def fetch_pexels_page(query: str, page: int, per_page: int = 80, retries: int = 3) -> list[dict]:
    url = "https://api.pexels.com/v1/search"
    params = {"query": query, "per_page": per_page, "page": page}
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=HEADERS, params=params, timeout=20)
            if resp.status_code == 429:
                wait = 10 * (attempt + 1)
                print(f"  [429 rate limit] waiting {wait}s...")
                time.sleep(wait)
                continue
            if resp.status_code >= 500:
                time.sleep(2 * (attempt + 1))
                continue
            if not resp.ok:
                print(f"  [API {resp.status_code}] query='{query}' page={page}: {resp.text[:120]}")
                return []
            return resp.json().get("photos", [])
        except Exception as exc:
            if attempt == retries - 1:
                print(f"  [API error] query='{query}' page={page}: {exc}")
                return []
            time.sleep(2 * (attempt + 1))
    return []


def collect_candidates(
    class_name: str,
    queries: list[str],
    needed: int,
    seen_ids: set[str],
    max_pages_per_query: int = 6,
) -> tuple[list[dict], int]:
    """Gather diverse candidate photos round-robin across queries."""
    candidates: list[dict] = []
    skipped_irrelevant = 0
    oversample_goal = int(needed * 1.35) + 40
    exhausted = {q: False for q in queries}

    for page in range(1, max_pages_per_query + 1):
        if len(candidates) >= oversample_goal:
            break
        if all(exhausted.values()):
            break
        for query in queries:
            if len(candidates) >= oversample_goal:
                break
            if exhausted[query]:
                continue
            photos = fetch_pexels_page(query, page=page, per_page=80)
            if not photos:
                exhausted[query] = True
                continue
            added_this_page = 0
            for photo in photos:
                pid = str(photo.get("id", ""))
                if not pid or pid in seen_ids:
                    continue
                if not is_relevant_photo(photo):
                    skipped_irrelevant += 1
                    continue
                img_url = photo.get("src", {}).get("large") or photo.get("src", {}).get("medium")
                if not img_url:
                    continue
                seen_ids.add(pid)
                candidates.append({"id": pid, "url": img_url, "query": query})
                added_this_page += 1
            if len(photos) < 80:
                exhausted[query] = True
            print(f"  [{class_name}] page {page} '{query}': +{added_this_page} candidates (total={len(candidates)})")
            time.sleep(0.15)

    return candidates, skipped_irrelevant


def download_one(class_name: str, cand: dict, seen_hashes: set[str]) -> tuple[str, str, str]:
    pid = cand["id"]
    url = cand["url"]
    out_path = DATASET_DIR / class_name / f"{class_name}_pexels_{pid}.jpg"
    if out_path.exists():
        return "exists", pid, ""

    data = None
    for attempt in range(3):
        try:
            resp = requests.get(url, timeout=25)
            if resp.status_code == 200 and resp.content:
                data = resp.content
                break
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 * (attempt + 1))
                continue
            return f"http_{resp.status_code}", pid, ""
        except Exception:
            if attempt == 2:
                return "network_error", pid, ""
            time.sleep(1.5 * (attempt + 1))

    if not data:
        return "empty", pid, ""

    # Also verify Pillow-compatible hash uniqueness; decode once with OpenCV
    if len(data) < 5_000:
        return "too_small_bytes", pid, ""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return "decode_error", pid, ""
    h, w = img.shape[:2]
    if min(h, w) < 200:
        return "low_res", pid, ""
    if float(np.std(img)) < 3.0:
        return "flat_image", pid, ""

    digest = sha256_bytes(data)
    with lock:
        if digest in seen_hashes:
            return "duplicate_hash", pid, digest
        seen_hashes.add(digest)

    success, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not success:
        return "encode_error", pid, digest

    out_path.write_bytes(enc.tobytes())
    return "saved", pid, digest


def main():
    parser = argparse.ArgumentParser(description="Download diverse, quality-filtered night sky images from Pexels.")
    parser.add_argument("--target", type=int, default=800, help="Target valid images per class (default: 800 -> 3,200 total).")
    parser.add_argument("--workers", type=int, default=12, help="Parallel download threads (default: 12).")
    parser.add_argument("--max-pages", type=int, default=6, help="Max Pexels pages per query (80 photos/page).")
    parser.add_argument("--dry-run", action="store_true", help="Only fetch metadata and report counts, do not download.")
    args = parser.parse_args()

    if not API_KEY:
        raise SystemExit("Missing PEXELS_API_KEY.")

    manifest = load_manifest()
    seen_ids = set(manifest["photo_ids"].keys())
    seen_hashes = set(manifest["hashes"].keys())

    print("Scanning existing dataset...")
    existing_counts = {}
    for cls in CLASSES:
        cnt = scan_existing_class(cls, manifest)
        existing_counts[cls] = cnt
        print(f"  {cls}: {cnt} existing valid images")
    seen_ids = set(manifest["photo_ids"].keys())
    seen_hashes = set(manifest["hashes"].keys())
    save_manifest(manifest)

    total_saved = 0
    for cls, queries in CLASSES.items():
        current = existing_counts[cls]
        needed = max(0, args.target - current)
        print(f"\n=== Class '{cls}': {current}/{args.target} valid (need {needed}) ===")
        if needed == 0:
            continue

        candidates, skipped_irrelevant = collect_candidates(
            cls, queries, needed=needed, seen_ids=seen_ids, max_pages_per_query=args.max_pages
        )
        print(f"  Collected {len(candidates)} unique candidates (filtered out {skipped_irrelevant} off-topic)")

        if args.dry_run:
            continue

        saved = 0
        stats: dict[str, int] = {}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {}
            idx = 0
            # Submit in batches so we stop promptly once we reach the target
            while saved < needed and idx < len(candidates):
                batch_len = max(1, min(needed - saved, 80))
                batch = candidates[idx : idx + batch_len]
                idx += len(batch)
                futures = [pool.submit(download_one, cls, c, seen_hashes) for c in batch]
                for fut in as_completed(futures):
                    status, pid, digest = fut.result()
                    stats[status] = stats.get(status, 0) + 1
                    if status == "saved":
                        saved += 1
                        manifest["photo_ids"][pid] = cls
                        if digest:
                            manifest["hashes"][digest] = cls
                        if saved % 100 == 0 or saved == needed:
                            print(f"  [{cls}] downloaded {saved}/{needed} (total={current + saved})")
                    elif status == "exists":
                        manifest["photo_ids"][pid] = cls
                save_manifest(manifest)

        total_saved += saved
        print(f"  [{cls}] done: +{saved} saved -> {current + saved} valid | stats={stats}")

    save_manifest(manifest)
    print(f"\nFinished. Newly downloaded: {total_saved}")
    print("Final valid counts (approx, run verification to confirm):")
    for cls in CLASSES:
        cnt = sum(
            1 for p in (DATASET_DIR / cls).iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        print(f"  {cls}: {cnt} readable-extension files")


if __name__ == "__main__":
    main()
