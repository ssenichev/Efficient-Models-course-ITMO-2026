"""Download only public safetensors headers for the exact snapshots used in this run."""
import argparse
import json
import struct
import urllib.request
from pathlib import Path

MODELS = [
    ("bf16", "mlx-community/Kokoro-82M-bf16", "a71e4d38b236d968966a2002c4c895dbd12b1c3c"),
    ("8bit", "mlx-community/Kokoro-82M-8bit", "7e173a214392b1e0cb397e71c9745cbd14c06063"),
]


def fetch_header(repository, revision):
    url = f"https://huggingface.co/{repository}/resolve/{revision}/kokoro-v1_0.safetensors"
    request = urllib.request.Request(url, headers={"Range": "bytes=0-7"})
    with urllib.request.urlopen(request, timeout=30) as response:
        size = struct.unpack("<Q", response.read(8))[0]
    if not 0 < size < 8 * 1024 * 1024:
        raise ValueError("Unexpected safetensors header size")
    request = urllib.request.Request(url, headers={"Range": f"bytes=0-{size + 7}"})
    with urllib.request.urlopen(request, timeout=30) as response:
        block = response.read(size + 8)
    if len(block) != size + 8:
        raise ValueError("Incomplete header download")
    return json.loads(block[8:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/data/checkpoint-headers"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for label, repository, revision in MODELS:
        header = fetch_header(repository, revision)
        path = args.output / (label + "-header.json")
        path.write_text(json.dumps(header, indent=2) + "\n")
        print(path)


if __name__ == "__main__":
    main()
