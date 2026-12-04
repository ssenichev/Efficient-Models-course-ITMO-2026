"""Preload the three pinned public MLX checkpoints, with only the benchmark voice."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import urllib.request

MODELS = {
    'bf16': 'a71e4d38b236d968966a2002c4c895dbd12b1c3c',
    '8bit': '7e173a214392b1e0cb397e71c9745cbd14c06063',
    '4bit': 'e4468a460f6f70b9125a003e0adb1ab7d4904bbd',
}
FILES = ['config.json', 'kokoro-v1_0.safetensors', 'voices/af_heart.safetensors']


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-root', type=Path, default=Path.home() / '.cache/huggingface/hub/mlx-audio')
    parser.add_argument('--presets', default='bf16,8bit,4bit')
    args = parser.parse_args()
    for preset in args.presets.split(','):
        revision = MODELS[preset]
        repository = 'mlx-community/Kokoro-82M-' + preset
        directory = args.cache_root / repository.replace('/', '_')
        directory.mkdir(parents=True, exist_ok=True)
        receipt = directory / '.voicelab-pin.json'
        previous = json.loads(receipt.read_text()) if receipt.exists() else {}
        hashes = {}
        for name in FILES:
            target = directory / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if previous.get('revision') == revision and target.exists() and previous.get('sha256', {}).get(name) == digest(target):
                hashes[name] = previous['sha256'][name]
                print('Verified', target, flush=True)
                continue
            temporary = target.with_name(target.name + '.voicelab-download')
            print('Downloading', repository, revision, name, flush=True)
            try:
                with urllib.request.urlopen(f'https://huggingface.co/{repository}/resolve/{revision}/{name}', timeout=120) as response, temporary.open('wb') as stream:
                    while block := response.read(1024 * 1024): stream.write(block)
                if name.endswith('.safetensors'):
                    with temporary.open('rb') as stream:
                        length = struct.unpack('<Q', stream.read(8))[0]
                        if not 0 < length < 8 * 1024**2: raise ValueError('Invalid safetensors header')
                        header = json.loads(stream.read(length))
                    end = max(v['data_offsets'][1] for k, v in header.items() if k != '__metadata__')
                    if temporary.stat().st_size != 8 + length + end: raise ValueError('Incomplete safetensors payload')
                hashes[name] = digest(temporary)
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
        receipt.write_text(json.dumps({'repository': repository, 'revision': revision, 'sha256': hashes}, indent=2) + '\n')
        (directory / '.mlx-audio-snapshot.json').write_text(json.dumps({'repository': repository, 'revision': revision}) + '\n')


if __name__ == '__main__': main()
