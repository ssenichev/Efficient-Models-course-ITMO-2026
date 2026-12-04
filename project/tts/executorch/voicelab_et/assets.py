"""Download the exact original Kokoro assets; no access tokens are required."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import urllib.request

REPOSITORY = "hexgrad/Kokoro-82M"
REVISION = "f3ff3571791e39611d31c381e3a41a3af07b4987"
FILES = ("config.json", "kokoro-v1_0.pth", "voices/af_heart.pt")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download(destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    previous = destination / "source.json"
    known = json.loads(previous.read_text()) if previous.exists() else {}
    if known and known.get("revision") != REVISION:
        raise ValueError("Asset directory contains a different model revision")
    hashes = {}
    for name in FILES:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and known.get("sha256", {}).get(name) == sha256(target):
            hashes[name] = sha256(target)
            print(f"verified {name}", flush=True)
            continue
        url = f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{name}"
        temporary = target.with_name(target.name + ".partial")
        print(f"downloading {name}", flush=True)
        try:
            with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as out:
                while block := response.read(1024 * 1024):
                    out.write(block)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        hashes[name] = sha256(target)
    source = {"repository": REPOSITORY, "revision": REVISION, "sha256": hashes}
    previous.write_text(json.dumps(source, indent=2) + "\n")
    return source


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("../artifacts/et-source"))
    args = p.parse_args()
    download(args.output)


if __name__ == "__main__":
    main()
