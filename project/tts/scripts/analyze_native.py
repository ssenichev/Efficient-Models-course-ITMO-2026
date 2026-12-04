"""Validate native VoiceLab sessions and rebuild their tables and figures."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import shutil
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from summarize_mlx import build_report, summarize

PROMPTS = ["short", "question", "numbers", "names", "medium", "long"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze(paths, output):
    data = output / "data"
    figures = output / "figures"
    data.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    checks, provenance = [], []
    for path in paths:
        report = json.loads(path.read_text())
        name = f"native-{report['platform']}-{report['sessionID']}"
        shutil.copyfile(path, data / (name + ".json"))
        csv = path.with_suffix(".csv")
        if csv.exists():
            shutil.copyfile(csv, data / (name + ".csv"))
        provenance.append({"sessionID": report["sessionID"], "reportSHA256": digest(path),
                           "platform": report["platform"], "hardware": report["hardware"]})
        for row in report["measurements"]:
            filename = row["wavFilename"]
            if Path(filename).name != filename or not filename.endswith(".wav"):
                raise ValueError("Unsafe WAV filename")
            wav = path.parent / filename
            audio, rate = sf.read(wav, dtype="float32", always_2d=True)
            finite = bool(np.isfinite(audio).all())
            valid = (finite and len(audio) > 0 and audio.shape[1] == 1 and rate == 24000
                     and len(audio) == row["samples"]
                     and abs(len(audio) / rate - row["audioSeconds"]) < 1e-6)
            checks.append({"sessionID": report["sessionID"], "id": row["id"],
                           "valid": valid, "frames": len(audio), "sampleRate": rate,
                           "channels": audio.shape[1], "finite": finite,
                           "clippedFraction": float(np.mean(np.abs(audio) >= 1)),
                           "peakAbsolute": float(np.max(np.abs(audio))), "sha256": digest(wav)})
    (data / "native-audio-checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    (data / "native-provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    if not checks or not all(row["valid"] for row in checks):
        raise ValueError("Audio validation failed; see native-audio-checks.json")
    (output / "NATIVE_RESULTS.md").write_text(build_report(paths))
    groups, _ = summarize(paths)
    platforms = sorted({key[0] for key in groups})
    fig, axes = plt.subplots(len(platforms), 2, figsize=(13, 4 * len(platforms)),
                             squeeze=False, constrained_layout=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    for i, platform in enumerate(platforms):
        selected = [(key, rows) for key, rows in groups.items() if key[0] == platform]
        width = .8 / len(selected)
        for j, (key, rows) in enumerate(selected):
            label = key[7] if key[5] == "ExecuTorch" else "MLX " + ("original (F32 storage)" if key[7] == "BF16" else key[7])
            color = {"BF16": "tab:blue", "8-bit": "tab:orange",
                     "ExecuTorch FP32 · CPU": "tab:green", "ExecuTorch INT8 · CPU": "tab:red"}.get(key[7], "tab:gray")
            x = np.arange(len(PROMPTS)) + (j - (len(selected) - 1) / 2) * width
            medians = [statistics.median(r["synthesisSeconds"] for r in rows if r["promptID"] == p) for p in PROMPTS]
            rtfs = [statistics.median(r["synthesisSeconds"] / r["audioSeconds"] for r in rows if r["promptID"] == p) for p in PROMPTS]
            axes[i, 0].bar(x, medians, width, label=label, color=color)
            axes[i, 1].bar(x, rtfs, width, label=label, color=color)
        for ax in axes[i]:
            ax.set_xticks(np.arange(len(PROMPTS)), PROMPTS)
            ax.set_title(platform)
            ax.grid(axis="y", alpha=.2)
        axes[i, 0].set_ylabel("Median synthesis latency (s)")
        axes[i, 1].set_ylabel("Median real-time factor")
        axes[i, 0].legend(fontsize=8)
    fig.suptitle("VoiceLab native Release: 6 prompts, 3 repeats; warmup excluded")
    fig.savefig(figures / "native-results.png", dpi=160)
    fig.savefig(figures / "native-results.pdf")
    plt.close(fig)
    print(f"Validated {len(checks)} WAV; {len(groups)} configurations")
    for key, rows in groups.items():
        rtf = sum(r["synthesisSeconds"] for r in rows) / sum(r["audioSeconds"] for r in rows)
        thermal = dict(collections.Counter(r["thermalState"] for r in rows))
        print(key[0], key[7], f"N={len(rows)} aggregate RTF={rtf:.6f}", thermal)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports"))
    args = parser.parse_args()
    analyze(args.reports, args.output)
