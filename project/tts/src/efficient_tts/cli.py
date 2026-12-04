import argparse
import json
import os
import random
import time
from pathlib import Path

from .metrics import paired_speedup, summarize
from .provenance import MODEL_REPO, MODEL_REVISION, environment, sha256, write_json


def read_corpus(path, split):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    selected = [row for row in rows if row["split"] == split]
    if not selected or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Empty split or duplicate utterance IDs")
    return selected


def download(args):
    from huggingface_hub import snapshot_download
    root = Path(args.model_dir)
    snapshot_download(repo_id=MODEL_REPO, revision=MODEL_REVISION, local_dir=root,
                      allow_patterns=["config.json", "kokoro-v1_0.pth", "voices/af_heart.pt", "LICENSE"])
    files = ["config.json", "kokoro-v1_0.pth", "voices/af_heart.pt"]
    write_json(root / "manifest.json", {"repo": MODEL_REPO, "revision": MODEL_REVISION,
               "files": {name: sha256(root / name) for name in files}})
    print(root / "manifest.json")


def benchmark(args):
    from .kokoro_backend import KokoroBackend
    import numpy as np
    import soundfile as sf
    import torch

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    corpus = read_corpus(args.corpus, args.split)
    root = Path(args.model_dir)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["repo"] != MODEL_REPO or manifest["revision"] != MODEL_REVISION:
        raise ValueError("Model revision differs from the pinned experiment")
    for name, expected in manifest["files"].items():
        if sha256(root / name) != expected:
            raise ValueError(f"Checksum mismatch: {name}")
    fallback = os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1"
    if args.device == "mps" and fallback and not args.allow_mps_fallback:
        raise ValueError("MPS CPU fallback enabled; unset it or label the run with --allow-mps-fallback")
    started = time.perf_counter()
    backend = KokoroBackend(root, args.device, args.precision, args.threads)
    backend.sync()
    load_s = time.perf_counter() - started
    meta = {**environment(), "schema_version": 1, "model": manifest,
            "device_label": args.device_label, "device": args.device, "precision": args.precision,
            "runtime": "pytorch-eager", "threads": args.threads, "split": args.split,
            "corpus_sha256": sha256(args.corpus), "warmup": args.warmup,
            "repeats": args.repeats, "seed": args.seed, "sample_rate": 24000,
            "voice": "af_heart", "speed": 1.0, "load_and_g2p_init_s": load_s,
            "mps_cpu_fallback_enabled": fallback, "quantized_modules": backend.quantized_modules,
            "timing_scope": "warm text-to-host-waveform; excludes file I/O and playback",
            "ttfa_definition": "first complete sentence chunk on host; excludes playback",
            "mobile_artifact": False}
    write_json(output / "metadata.json", meta)
    for _ in range(args.warmup):
        backend.synthesize(corpus[0]["text"])
    schedule = [(row, repeat) for row in corpus for repeat in range(args.repeats)]
    random.Random(args.seed).shuffle(schedule)
    measurements = []
    with (output / "measurements.jsonl").open("w") as file:
        for row, repeat in schedule:
            torch.manual_seed(args.seed + repeat)
            backend.sync()
            first = []
            start = time.perf_counter()
            audio = backend.synthesize(row["text"], lambda: first.append(time.perf_counter() - start))
            backend.sync()
            wall_s = time.perf_counter() - start
            measurement = {"utterance_id": row["id"], "repeat": repeat, "wall_s": wall_s,
                           "audio_s": len(audio) / 24000, "ttfa_s": first[0],
                           "clipped_fraction": float(np.mean(np.abs(audio) >= 1.0))}
            file.write(json.dumps(measurement, allow_nan=False) + "\n")
            file.flush()
            measurements.append(measurement)
            # Saving audio is deliberately outside the measured interval.
            if repeat == 0:
                sf.write(output / f"{row['id']}.wav", audio, 24000, subtype="FLOAT")
    write_json(output / "summary.json", summarize(measurements))
    print(json.dumps(summarize(measurements), indent=2))


def compare(args):
    left, right = Path(args.baseline), Path(args.candidate)
    lm, rm = [json.loads((path / "metadata.json").read_text()) for path in [left, right]]
    for key in ["model", "corpus_sha256", "split", "voice", "speed", "sample_rate", "timing_scope", "seed", "repeats"]:
        if lm[key] != rm[key]:
            raise ValueError(f"Incompatible runs: {key}")
    if (lm["device_label"], lm["device"], lm["threads"]) != (rm["device_label"], rm["device"], rm["threads"]):
        raise ValueError("CPU quantization speedup requires the same device and thread count")
    def rows(path):
        return [json.loads(line) for line in (path / "measurements.jsonl").read_text().splitlines()]
    result = paired_speedup(rows(left), rows(right))
    write_json(args.output, result)
    print(json.dumps(result, indent=2))


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(description="Efficient NN: TTS experiment starter")
    sub = parser.add_subparsers(dest="command", required=True)
    doctor = sub.add_parser("doctor", help="Write hardware/package metadata without downloading weights")
    doctor.add_argument("--output", default="artifacts/environment.json")
    doctor.set_defaults(func=lambda a: (write_json(a.output, environment()), print(a.output)))
    fetch = sub.add_parser("download", help="Download the exact public Kokoro revision")
    fetch.add_argument("--model-dir", default="artifacts/kokoro")
    fetch.set_defaults(func=download)
    bench = sub.add_parser("benchmark", help="Desktop baseline or eager INT8 diagnostic")
    bench.add_argument("--device", choices=["cpu", "mps", "cuda"], required=True)
    bench.add_argument("--device-label", required=True, help="For example macbook-m5-24gb")
    bench.add_argument("--precision", choices=["fp32", "eager-int8"], default="fp32")
    bench.add_argument("--threads", type=positive_int, default=4)
    bench.add_argument("--warmup", type=positive_int, default=3)
    bench.add_argument("--repeats", type=positive_int, default=5)
    bench.add_argument("--seed", type=int, default=42)
    bench.add_argument("--model-dir", default="artifacts/kokoro")
    bench.add_argument("--corpus", default="data/prompts.jsonl")
    bench.add_argument("--split", choices=["smoke", "calibration", "evaluation"], default="smoke")
    bench.add_argument("--allow-mps-fallback", action="store_true")
    bench.add_argument("--output", required=True)
    bench.set_defaults(func=benchmark)
    comparison = sub.add_parser("compare", help="Paired bootstrap for matched CPU runs")
    comparison.add_argument("--baseline", required=True)
    comparison.add_argument("--candidate", required=True)
    comparison.add_argument("--output", default="artifacts/comparison.json")
    comparison.set_defaults(func=compare)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
