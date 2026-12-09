"""Download Google Speech Commands v0.02 (~2.3 GB, CC BY 4.0) and extract it to
paths.data_root from the config (default: data/SpeechCommands/speech_commands_v0.02).

Usage: python scripts/download_data.py [--config FILE ...] [--url URL] [--keep-archive]
Skips everything if the dataset is already there (testing_list.txt exists).
The dataset is git-ignored (data/); never commit it.
"""
import shutil
import sys
import tarfile
import urllib.request

from kws.config import cli

URL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"  # from the dataset's own README

cfg, args = cli(__doc__, lambda p: (p.add_argument("--url", default=URL),
                                    p.add_argument("--keep-archive", action="store_true")))
dest = cfg["paths"]["data_root"]
if (dest / "testing_list.txt").exists():
    print("already present:", dest)
    sys.exit(0)

dest.mkdir(parents=True, exist_ok=True)
archive = dest.parent / "speech_commands_v0.02.tar.gz"
if not archive.exists():
    print("downloading", args.url, "->", archive, flush=True)
    tmp = archive.with_suffix(".part")
    with urllib.request.urlopen(args.url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    tmp.replace(archive)

print("extracting to", dest, flush=True)
with tarfile.open(archive, "r:gz") as tar:
    tar.extractall(dest, filter="data")  # "data" filter blocks absolute paths / path traversal

missing = [n for n in ("testing_list.txt", "validation_list.txt", "_background_noise_") if not (dest / n).exists()]
words = [p for p in dest.iterdir() if p.is_dir() and not p.name.startswith("_")]
if missing or len(words) != 35:
    sys.exit(f"extraction looks incomplete: missing={missing}, word folders={len(words)} (expected 35)")
if not args.keep_archive:
    archive.unlink()
print(f"done: {len(words)} word folders + _background_noise_ in {dest}")
