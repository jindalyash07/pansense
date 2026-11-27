"""Collect public cooking videos with yt-dlp and write an editable manifest.

Usage:  python -m pansense.video.collect
Then open data/videos/manifest.csv and, for each video, set:
  keep     = 0 to drop it (talking heads, plating montages, wrong dish)
  start_s  = second where the food first hits the pan
  end_s    = second where it is done (blank = end of video)
10-15 minutes of curation here is the single biggest lever on Stage 2 quality.
"""
from __future__ import annotations

import argparse
import csv

from pansense.common import load_config

FIELDS = ["video_id", "dish", "keep", "start_s", "end_s", "duration_s", "title", "path"]


def read_manifest(path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_manifest(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})


def main():
    import yt_dlp

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    v = cfg["video"]
    out_dir = cfg["data_dir"] / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.csv"
    rows = read_manifest(manifest_path)
    seen = {r["video_id"] for r in rows}

    def duration_ok(info, *, incomplete):
        d = info.get("duration")
        if d is None:
            return None
        if d < v["min_duration_s"] or d > v["max_duration_s"]:
            return f"duration {d}s outside range"
        if info.get("id") in seen:
            return "already collected"
        return None

    for dish, spec in v["dishes"].items():
        (out_dir / dish).mkdir(exist_ok=True)
        opts = {
            # Video-only stream (audio is not needed, and no ffmpeg merge is required).
            # Prefer H.264 mp4, which OpenCV on Windows always decodes; fall back progressively.
            "format": (f"bv*[height<={v['max_height']}][vcodec^=avc1]/"
                       f"bv*[height<={v['max_height']}][ext=mp4]/"
                       f"bv*[height<={v['max_height']}]/"
                       f"b[height<={v['max_height']}]/wv*/w"),
            "outtmpl": str(out_dir / dish / "%(id)s.%(ext)s"),
            "match_filter": duration_ok,
            "quiet": True,
            "no_warnings": True,
            "ignoreerrors": True,
            "noplaylist": True,
        }
        with yt_dlp.YoutubeDL(opts) as ydl:
            for q in spec["queries"]:
                info = ydl.extract_info(f"ytsearch{v['per_query']}:{q}", download=True)
                for e in (info or {}).get("entries") or []:
                    if not e or e.get("id") in seen:
                        continue
                    files = list((out_dir / dish).glob(f"{e['id']}.*"))
                    files = [f for f in files if f.suffix in (".mp4", ".webm", ".mkv")]
                    if not files:
                        continue
                    seen.add(e["id"])
                    rows.append({"video_id": e["id"], "dish": dish, "keep": 1, "start_s": 0,
                                 "end_s": "", "duration_s": e.get("duration", ""),
                                 "title": (e.get("title") or "")[:120],
                                 "path": files[0].relative_to(cfg["data_dir"]).as_posix()})
                    print(f"  [{dish}] {e['id']}  {e.get('duration')}s  {e.get('title', '')[:60]}")
        write_manifest(manifest_path, rows)
    print(f"{len(rows)} videos. Review {manifest_path} before extracting frames.")


if __name__ == "__main__":
    main()
