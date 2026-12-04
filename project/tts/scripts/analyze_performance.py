"""Analyze the native performance-v1 corpus; latency tails, paired speedups and memory."""
import argparse
import csv
from collections import defaultdict, Counter
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ORDER = ["mlx32", "mlx16", "mlx8", "mlx4", "et32", "et8"]
LABEL = {"mlx32": "MLX F32", "mlx16": "MLX F16", "mlx8": "MLX W8", "mlx4": "MLX W4",
         "et32": "ET FP32 CPU", "et8": "ET W8A8 CPU"}
COLOR = dict(zip(ORDER, ["#245b91", "#3b88c3", "#25967a", "#72a23b", "#855099", "#cc6d32"]))
BUCKETS = ["short", "medium", "long"]


def condition(model):
    label = model["checkpointLabel"]
    if model["runtime"] == "ExecuTorch":
        return "et8" if "INT8" in label else "et32"
    if model['runtime'] != 'MLX Audio Swift': raise ValueError('Expected native MLX / ExecuTorch report')
    if "FP16" in label:
        return "mlx16"
    if "4-bit" in label:
        return "mlx4"
    if "8-bit" in label:
        return "mlx8"
    return "mlx32"


def percentile(values, q):
    return float(np.quantile(values, q, method="linear"))


def metrics(rows):
    wall = [r["synthesisSeconds"] for r in rows]
    audio = [r["audioSeconds"] for r in rows]
    rtf = [w / a for w, a in zip(wall, audio)]
    perf = [r["performance"] for r in rows]
    cpu = [p["userCPUSeconds"] + p["systemCPUSeconds"] for p in perf]
    footprints = [p["footprintAfterBytes"] / 1024**2 for p in perf if p.get("footprintAfterBytes") is not None]
    return {"n": len(rows), "uniquePrompts": len({r['promptID'] for r in rows}),
            "latencyP50": percentile(wall, .5), "latencyP95": percentile(wall, .95),
            "latencyP99": percentile(wall, .99), "latencyMean": float(np.mean(wall)),
            "latencyStd": float(np.std(wall)), "latencyMax": max(wall),
            "tailAmplification": percentile(wall, .99) / percentile(wall, .5),
            "aggregateRTF": sum(wall) / sum(audio), "rtfP50": percentile(rtf, .5),
            "rtfP95": percentile(rtf, .95), "rtfP99": percentile(rtf, .99),
            "synthesisTotalSeconds": sum(wall), "audioTotalSeconds": sum(audio),
            "cpuSecondsPerAudioSecond": sum(cpu) / sum(audio),
            "cpuSecondsPerWallSecond": sum(cpu) / sum(wall),
            "footprintP50MiB": percentile(footprints, .5) if footprints else None,
            "footprintMaxMiB": max(footprints) if footprints else None,
            "peakRSSMiB": max(p["lifetimePeakRSSBytes"] for p in perf) / 1024**2,
            "mlxPeakMiB": max([r["peakMLXActiveBytes"] for r in rows if r.get("peakMLXActiveBytes") is not None], default=0) / 1024**2 if any(r.get("peakMLXActiveBytes") is not None for r in rows) else None,
            "thermalBefore": dict(Counter(r["thermalState"] for r in rows)),
            "thermalAfter": dict(Counter(p["thermalStateAfter"] for p in perf))}


def paired(reference, candidate):
    def by_prompt(rows):
        result = defaultdict(list)
        for row in rows:
            signature = tuple(row[k] for k in ("promptID", "text", "voice", "speed", "seed"))
            result[signature].append(row["synthesisSeconds"] / row["audioSeconds"])
        return result
    left, right = by_prompt(reference), by_prompt(candidate)
    if left.keys() != right.keys():
        raise ValueError("Paired comparison requires the same text/voice/speed/seed set")
    ratios = np.array([statistics.median(left[k]) / statistics.median(right[k]) for k in sorted(left)])
    rng = np.random.default_rng(20261204)
    estimates = np.median(rng.choice(ratios, size=(5000, len(ratios)), replace=True), axis=1)
    return {"prompts": len(ratios), "medianSpeedup": float(np.median(ratios)),
            "corpusBootstrap95": [percentile(estimates, .025), percentile(estimates, .975)],
            "ratios": ratios.tolist(),
            "scope": "paired per-prompt median RTF ratio; bootstrap resamples prompts, not independent device sessions"}


def load(paths, output):
    groups, reports = {}, []
    corpus = json.loads(Path("data/performance_prompts.json").read_text())
    expected = {r["id"]: r for r in corpus}
    expected_sha = hashlib.sha256(Path("data/performance_prompts.json").read_bytes()).hexdigest()
    for path in paths:
        report = json.loads(path.read_text())
        if report.get("schemaVersion") != 3 or report.get("benchmark", {}).get("corpusSHA256") != expected_sha:
            raise ValueError(f"Wrong performance corpus/schema: {path}")
        rows = [r for r in report["measurements"] if not r["warmup"] and not r["firstSynthesisAfterLoad"]]
        if len(rows) != len(corpus) * report["benchmark"]["repeats"]:
            raise ValueError(f"Incomplete benchmark: {path}")
        for row in rows:
            if row["text"] != expected[row["promptID"]]["text"]:
                raise ValueError("Prompt changed")
            p = row["performance"]
            if p["context"]["bucket"] != expected[row["promptID"]]["bucket"]:
                raise ValueError("Length bucket changed")
            if not all(math.isfinite(row[k]) and row[k] > 0 for k in ["synthesisSeconds", "audioSeconds"]):
                raise ValueError("Invalid duration")
            if p["userCPUSeconds"] < 0 or p["systemCPUSeconds"] < 0:
                raise ValueError("Non-monotonic CPU counters")
            if row.get("audioSaved") is not False:
                raise ValueError("Expected performance mode without WAV I/O")
        counts = Counter(row["promptID"] for row in rows)
        if set(counts) != set(expected) or set(counts.values()) != {report["benchmark"]["repeats"]}:
            raise ValueError("Repeat counts differ")
        for repeat in range(report["benchmark"]["repeats"]):
            ids = [r['promptID'] for r in rows if r['performance']['context']['pass'] == repeat]
            if len(ids) != len(expected) or set(ids) != set(expected):
                raise ValueError("Each pass must contain every prompt exactly once")
        key = (report["platform"], condition(rows[0]["model"]))
        if key in groups:
            raise ValueError("Duplicate condition; select one complete session per configuration")
        groups[key] = rows
        reports.append(report)
        target = output / "data" / f"performance-{report['platform']}-{key[1]}.json"
        if path.resolve() != target.resolve(): shutil.copyfile(path, target)
    return groups, reports


def save(fig, name, folder):
    fig.savefig(folder / (name + ".svg"))
    fig.savefig(folder / (name + ".png"), dpi=150)
    fig.savefig(folder / (name + ".pdf"))
    plt.close(fig)


def plots(groups, summary, comparisons, folder):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "svg.fonttype": "path"})
    platforms = sorted({key[0] for key in groups}, reverse=True)
    for name, field, ylabel in [("performance-latency", "latency", "Synthesis latency (s)"),
                                 ("performance-rtf", "rtf", "Real-time factor (lower is better)")]:
        fig, axes = plt.subplots(1, len(platforms), figsize=(14, 5), sharey=True, squeeze=False, constrained_layout=True)
        for ax, platform in zip(axes[0], platforms):
            variants = [c for c in ORDER if (platform, c) in groups]
            x = np.arange(len(variants))
            for offset, percentile_name, alpha in [(-.19, "P50", 1), (.19, "P99", .45)]:
                ax.bar(x + offset, [summary[platform][c][field + percentile_name] for c in variants], .36,
                       color=[COLOR[c] for c in variants], alpha=alpha, label=percentile_name)
            ax.set_xticks(x, [LABEL[c] for c in variants], rotation=27, ha="right")
            ax.set_ylabel(ylabel); ax.set_title(platform + " · 90 texts × 5 repeats"); ax.legend()
            ax.grid(axis="y", alpha=.2)
        save(fig, name, folder)
    for key in ["latency", "rtf"]:
        fig, axes = plt.subplots(1, len(platforms), figsize=(14, 5), sharex=True, sharey=True, squeeze=False, constrained_layout=True)
        for j, platform in enumerate(platforms):
            for c in ORDER:
                rows = groups.get((platform, c))
                if not rows: continue
                values = np.sort([r["synthesisSeconds"] / (r["audioSeconds"] if key == "rtf" else 1) for r in rows])
                axes[0, j].plot(values, np.arange(1, len(values) + 1) / len(values), color=COLOR[c], label=LABEL[c], lw=2)
            axes[0, j].set_xlabel("Latency (s)" if key == "latency" else "Real-time factor")
            axes[0, j].set_ylabel("Empirical CDF"); axes[0, j].grid(alpha=.2)
            axes[0, j].set_title(platform); axes[0, j].legend(fontsize=9)
        save(fig, "performance-ecdf-" + key, folder)
    for field, name in [("latencyP50", "performance-length-p50"), ("latencyP99", "performance-length-p99")]:
        fig, axes = plt.subplots(1, len(platforms), figsize=(14, 5), sharey=True, squeeze=False, constrained_layout=True)
        for ax, platform in zip(axes[0], platforms):
            variants = [c for c in ORDER if (platform, c) in groups]
            width = .8 / len(variants)
            for j, c in enumerate(variants):
                values = [metrics([r for r in groups[platform, c] if r["performance"]["context"]["bucket"] == b])[field] for b in BUCKETS]
                ax.bar(np.arange(3) + (j - (len(variants) - 1) / 2) * width, values, width, color=COLOR[c], label=LABEL[c])
            ax.set_xticks(range(3), ["short: 7 words", "medium: 16–18", "long: 33–43"])
            ax.set_ylabel(field + " (s)"); ax.set_title(platform + " · 150 observations per length")
            ax.legend(fontsize=8); ax.grid(axis="y", alpha=.2)
        save(fig, name, folder)
    fig, axes = plt.subplots(1, len(platforms), figsize=(14, 5), squeeze=False, constrained_layout=True)
    for ax, platform in zip(axes[0], platforms):
        values = comparisons.get(platform, {})
        variants = [c for c in ORDER if c in values]
        centers = [values[c]["medianSpeedup"] for c in variants]
        errors = [[centers[i] - values[c]["corpusBootstrap95"][0] for i, c in enumerate(variants)],
                  [values[c]["corpusBootstrap95"][1] - centers[i] for i, c in enumerate(variants)]]
        ax.barh(range(len(variants)), centers, color=[COLOR[c] for c in variants], xerr=errors, capsize=4)
        ax.set_yticks(range(len(variants)), [LABEL[c] for c in variants]); ax.axvline(1, color="black", lw=1)
        ax.set_xlabel("Median paired RTF speedup vs ET FP32 CPU (×)"); ax.set_title(platform)
        ax.invert_yaxis(); ax.grid(axis="x", alpha=.2)
    save(fig, "performance-paired-speedup", folder)
    fig, axes = plt.subplots(1, len(platforms), figsize=(14, 5), squeeze=False, constrained_layout=True)
    for ax, platform in zip(axes[0], platforms):
        for c in ORDER:
            rows = groups.get((platform, c))
            if not rows: continue
            x = [len(r["text"]) for r in rows]
            y = [r["synthesisSeconds"] for r in rows]
            ax.scatter(x, y, color=COLOR[c], label=LABEL[c], alpha=.32, s=12)
        ax.set_title(platform); ax.set_xlabel("Input characters"); ax.set_ylabel("Latency (s)"); ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    save(fig, "performance-latency-vs-length", folder)
    fig, axes = plt.subplots(1, len(platforms), figsize=(14, 5), squeeze=False, constrained_layout=True)
    for ax, platform in zip(axes[0], platforms):
        variants = [c for c in ORDER if c in summary[platform]]
        x = np.arange(len(variants))
        ax.bar(x - .2, [summary[platform][c]["footprintP50MiB"] for c in variants], .38, label="Median endpoint footprint", color="#2a6d93")
        ax.bar(x + .2, [summary[platform][c]["peakRSSMiB"] for c in variants], .38, label="OS lifetime peak RSS", color="#d28a56")
        ax.set_xticks(x, [LABEL[c] for c in variants], rotation=27, ha="right")
        ax.set_ylabel("Process memory (MiB)"); ax.set_title(platform); ax.legend(fontsize=9); ax.grid(axis="y", alpha=.2)
    save(fig, "performance-memory", folder)
    fig, axes = plt.subplots(1, len(platforms), figsize=(14, 5), squeeze=False, constrained_layout=True)
    for ax, platform in zip(axes[0], platforms):
        offsets = [(22, -28), (-10, -28), (-35, 30), (40, 18), (5, 10), (5, -18)]
        for index, c in enumerate(ORDER):
            m = summary[platform].get(c)
            if not m: continue
            ax.scatter(m["footprintP50MiB"], m["aggregateRTF"], color=COLOR[c], s=110, marker="s" if c.startswith('et') else 'o')
            ax.annotate(LABEL[c], (m["footprintP50MiB"], m["aggregateRTF"]), xytext=offsets[index], textcoords="offset points", fontsize=10,
                        arrowprops={'arrowstyle': '-', 'color': COLOR[c], 'lw': .9})
        ax.set_title(platform); ax.set_xlabel("Median endpoint process footprint (MiB)")
        ax.set_ylabel("Aggregate RTF (lower is better)"); ax.grid(alpha=.2); ax.margins(.2)
    save(fig, "performance-memory-speed", folder)
    for field, ylabel, name in [("cpuSecondsPerAudioSecond", "Process CPU seconds / audio second", "performance-cpu"),
                                 ("loadSeconds", "Model load + G2P + SHA checks (s), warm files", "performance-load")]:
        fig, axes = plt.subplots(1, len(platforms), figsize=(14, 5), squeeze=False, constrained_layout=True)
        for ax, platform in zip(axes[0], platforms):
            variants = [c for c in ORDER if c in summary[platform]]
            ax.bar(range(len(variants)), [summary[platform][c][field] for c in variants], color=[COLOR[c] for c in variants])
            ax.set_xticks(range(len(variants)), [LABEL[c] for c in variants], rotation=27, ha="right")
            ax.set_ylabel(ylabel); ax.set_title(platform); ax.grid(axis="y", alpha=.2)
        save(fig, name, folder)
    fig, axes = plt.subplots(1, len(platforms), figsize=(14, 5), squeeze=False, constrained_layout=True)
    for ax, platform in zip(axes[0], platforms):
        for c in ORDER:
            rows = groups.get((platform, c))
            if not rows: continue
            passes = sorted({r["performance"]["context"]["pass"] for r in rows})
            points = [metrics([r for r in rows if r["performance"]["context"]["pass"] == p])["aggregateRTF"] for p in passes]
            ax.plot(np.array(passes) + 1, points, '.-', label=LABEL[c], color=COLOR[c], lw=2)
        ax.set_title(platform); ax.set_xlabel("Pass through the 90-prompt corpus")
        ax.set_ylabel("Aggregate RTF"); ax.legend(fontsize=8); ax.grid(alpha=.2)
    save(fig, "performance-pass-drift", folder)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    # Directory sizes include different unused voice caches: compare weights / PTE instead.
    available = {c: next(summary[p][c] for p in platforms if c in summary[p]) for c in ORDER
                 if any(c in summary[p] for p in platforms)}
    variants = [c for c in ORDER[:4] if c in available]
    axes[0].bar(range(len(variants)), [available[c]['model']['parameterBytes'] / 1024**2 for c in variants], color=[COLOR[c] for c in variants])
    axes[0].set_xticks(range(len(variants)), [LABEL[c] for c in variants])
    axes[0].set_ylabel('Registered model tensor payload (MiB)'); axes[0].set_title('MLX weights · voices/cache excluded')
    manifest = json.loads(Path('reports/data/executorch-bundle-manifest.json').read_text())
    variants = [c for c in ['et32', 'et8'] if c in available]
    axes[1].bar(range(len(variants)), [manifest['variants']['fp32' if c == 'et32' else 'int8']['bytes'] / 1024**2 for c in variants], color=[COLOR[c] for c in variants])
    axes[1].set_xticks(range(len(variants)), [LABEL[c] for c in variants])
    axes[1].set_ylabel('Compiled PTE program (MiB)'); axes[1].set_title('ExecuTorch · graph + weights')
    for ax in axes: ax.grid(axis='y', alpha=.2)
    save(fig, "performance-storage", folder)
    fig, axes = plt.subplots(1, len(platforms), figsize=(14, 5), squeeze=False, constrained_layout=True)
    for ax, platform in zip(axes[0], platforms):
        variants = [c for c in ORDER if c in summary[platform]]
        bottom = np.zeros(len(variants))
        for thermal, color in [("nominal", "#3a9674"), ("fair", "#d1a142"), ("serious", "#bd5842"), ("critical", "#662b43")]:
            values = np.array([100 * summary[platform][c]["thermalAfter"].get(thermal, 0) / summary[platform][c]["n"] for c in variants])
            ax.bar(range(len(variants)), values, bottom=bottom, label=thermal, color=color)
            bottom += values
        ax.set_xticks(range(len(variants)), [LABEL[c] for c in variants], rotation=27, ha="right")
        ax.set_ylim(0, 100); ax.set_ylabel("Requests by reported thermal state (%)"); ax.set_title(platform)
        ax.legend(fontsize=9)
    save(fig, "performance-thermal", folder)
    fig, axes = plt.subplots(1, len(platforms), figsize=(14, 5), squeeze=False, constrained_layout=True)
    for ax, platform in zip(axes[0], platforms):
        if (platform, 'mlx32') not in groups: continue
        variants = [c for c in ['mlx16', 'mlx8', 'mlx4'] if (platform, c) in groups]
        values = [paired(groups[platform, 'mlx32'], groups[platform, c]) for c in variants]
        center = [v['medianSpeedup'] for v in values]
        errors = [[v['medianSpeedup'] - v['corpusBootstrap95'][0] for v in values],
                  [v['corpusBootstrap95'][1] - v['medianSpeedup'] for v in values]]
        ax.bar(range(len(variants)), center, yerr=errors, color=[COLOR[c] for c in variants], capsize=5)
        ax.set_xticks(range(len(variants)), [LABEL[c] for c in variants])
        ax.axhline(1, color='black', lw=1); ax.set_title(platform)
        ax.set_ylabel('Paired RTF speedup vs MLX F32 (×)'); ax.grid(axis='y', alpha=.2)
    save(fig, 'performance-mlx-precision', folder)
    fig, axes = plt.subplots(1, len(platforms), figsize=(14, 5), squeeze=False, constrained_layout=True)
    for ax, platform in zip(axes[0], platforms):
        if 'mlx32' not in summary[platform]: continue
        variants = [c for c in ORDER if c in summary[platform]]
        base = summary[platform]['mlx32']['audioTotalSeconds']
        values = [summary[platform][c]['audioTotalSeconds'] / base for c in variants]
        for index, (c, value) in enumerate(zip(variants, values)):
            ax.scatter(index, value, s=100, color=COLOR[c])
            ax.annotate(f'{value:.3f}×', (index, value), xytext=(0, 10), textcoords='offset points', ha='center', fontsize=10)
        ax.axhline(1, color='black', lw=1)
        ax.set_ylim(min(.98, min(values) - .04), max(1.04, max(values) + .06))
        ax.set_xticks(range(len(variants)), [LABEL[c] for c in variants], rotation=27, ha='right')
        ax.set_ylabel('Total generated audio duration / MLX F32 (×)'); ax.set_title(platform); ax.grid(axis='y', alpha=.2)
    save(fig, 'performance-audio-duration', folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports"))
    args = parser.parse_args()
    for sub in ["data", "figures"]: (args.output / sub).mkdir(parents=True, exist_ok=True)
    groups, reports = load(args.reports, args.output)
    summary, comparisons = defaultdict(dict), defaultdict(dict)
    for (platform, c), rows in groups.items():
        m = metrics(rows); model = rows[0]["model"]
        m.update({"model": model, "loadSeconds": model["loadSeconds"],
                  "byBucket": {b: metrics([r for r in rows if r["performance"]["context"]["bucket"] == b]) for b in BUCKETS},
                  "byPass": {str(p): metrics([r for r in rows if r["performance"]["context"]["pass"] == p]) for p in range(reports[0]["benchmark"]["repeats"])}})
        summary[platform][c] = m
    for platform in summary:
        reference = groups.get((platform, "et32"))
        if reference:
            for c in ORDER:
                if (platform, c) in groups: comparisons[platform][c] = paired(reference, groups[platform, c])
    mlx_comparisons = {platform: {c: paired(groups[platform, 'mlx32'], groups[platform, c])
                       for c in ['mlx16', 'mlx8', 'mlx4'] if (platform, c) in groups}
                       for platform in summary if (platform, 'mlx32') in groups}
    result = {"scope": "native full text-to-host synthesis; one process per configuration; 90 synthetic texts, 5 passes; no WAV I/O",
              "quantiles": "linear interpolation, h=(n-1)*q; p99 is empirical, not an SLO guarantee",
              "summary": summary, "pairedVersusETFP32": comparisons, "pairedVersusMLXF32": mlx_comparisons}
    (args.output / "data/performance-summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    with (args.output / 'data/performance-summary.csv').open('w', newline='') as stream:
        fields = ['n', 'latencyP50', 'latencyP95', 'latencyP99', 'aggregateRTF', 'footprintP50MiB', 'peakRSSMiB', 'cpuSecondsPerAudioSecond', 'loadSeconds']
        writer = csv.DictWriter(stream, fieldnames=['platform', 'configuration', *fields], lineterminator='\n')
        writer.writeheader()
        for platform in summary:
            for c, m in summary[platform].items(): writer.writerow({'platform': platform, 'configuration': LABEL[c], **{k: m[k] for k in fields}})
    lines = ["# VoiceLab: расширенный нативный performance benchmark", "",
             "90 синтетических английских фраз × 5 проходов. По 450 измерений на условие, 150 на группу длины.",
             "Загрузка, SHA, запись WAV и воспроизведение исключены из latency. G2P, alignment, RNG и materialization включены.", "",
             "| Platform | Configuration | N | p50, ms | p95, ms | p99, ms | RTF | Footprint p50, MiB | Peak RSS, MiB |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    thermal_path = args.output / 'data/thermal-recheck-summary.json'
    if thermal_path.exists():
        probe = json.loads(thermal_path.read_text())
        lines[5:5] = [f"**iPhone не сбалансирован по thermal state:** initial F32 nominal/fair, поздние условия serious. Повтор того же F32 в конце медленнее в {probe['pairedSlowdown']['medianSpeedup']:.2f}× по paired RTF; это сопоставимо с межbackend ratios. Эффект backend/битности не отделён от изменения состояния. Контроль: [THERMAL_RECHECK.md](THERMAL_RECHECK.md).", '']
    for platform in sorted(summary, reverse=True):
        for c in ORDER:
            if c not in summary[platform]: continue
            m = summary[platform][c]
            lines.append(f"| {platform} | {LABEL[c]} | {m['n']} | {m['latencyP50']*1000:.1f} | {m['latencyP95']*1000:.1f} | {m['latencyP99']*1000:.1f} | {m['aggregateRTF']:.4f} | {m['footprintP50MiB']:.1f} | {m['peakRSSMiB']:.1f} |")
    lines += ["", "## Парное сравнение с ET FP32 CPU", "", "Сопоставлены медианы RTF каждого одинакового текста. Интервал: bootstrap по 90 текстам, не по независимым запускам устройства.", "", "| Platform | Configuration | Median speedup, × | Corpus bootstrap 95% |", "|---|---|---:|---|"]
    for platform in sorted(comparisons, reverse=True):
        for c in ORDER:
            if c not in comparisons[platform]: continue
            p = comparisons[platform][c];lo,hi=p['corpusBootstrap95']
            lines.append(f"| {platform} | {LABEL[c]} | {p['medianSpeedup']:.3f} | [{lo:.3f}, {hi:.3f}] |")
    lines += ['', '## Что показывают измерения', '']
    for platform in sorted(summary, reverse=True):
        variants = summary[platform]
        if all(c in variants for c in ['mlx32', 'et32']):
            a, b = variants['mlx32'], variants['et32']
            lines.append(f"- **{platform}: MLX F32 / GPU против ET FP32 / CPU** — {comparisons[platform]['mlx32']['medianSpeedup']:.2f}× по paired RTF. p99 {a['latencyP99']*1000:.0f} против {b['latencyP99']*1000:.0f} ms; endpoint footprint {a['footprintP50MiB']:.0f} против {b['footprintP50MiB']:.0f} MiB.")
        if all(c in variants for c in ['mlx32', 'mlx16']):
            a, b = variants['mlx32'], variants['mlx16']
            lines.append(f"- **{platform}: F16 против F32 внутри MLX** — {mlx_comparisons[platform]['mlx16']['medianSpeedup']:.2f}× по paired RTF, footprint меняется на {(b['footprintP50MiB']/a['footprintP50MiB']-1)*100:+.1f}%. Длина готового аудио меняется на {(b['audioTotalSeconds']/a['audioTotalSeconds']-1)*100:+.1f}%, поэтому RTF и абсолютную latency следует читать вместе.")
        fastest = min(variants, key=lambda c: variants[c]['aggregateRTF'])
        tail = min(variants, key=lambda c: variants[c]['latencyP99'])
        lines.append(f"- **{platform}: минимальный aggregate RTF** — {LABEL[fastest]} ({variants[fastest]['aggregateRTF']:.4f}); минимальный p99 — {LABEL[tail]} ({variants[tail]['latencyP99']*1000:.0f} ms). Это выбор по performance, без новой оценки качества.")
    lines += ['', '## Битность внутри MLX', '', '| Platform | Variant | Paired RTF speedup vs F32 | Weight payload, MiB | Audio duration / F32 |', '|---|---|---:|---:|---:|']
    for platform in sorted(mlx_comparisons, reverse=True):
        for c, comparison in mlx_comparisons[platform].items():
            m = summary[platform][c]
            lines.append(f"| {platform} | {LABEL[c]} | {comparison['medianSpeedup']:.3f} | {m['model']['parameterBytes']/1024**2:.2f} | {m['audioTotalSeconds']/summary[platform]['mlx32']['audioTotalSeconds']:.3f} |")
    lines += ['', '## CPU time и загрузка', '', '| Platform | Variant | CPU sec / audio sec | CPU sec / wall sec | Load + SHA, sec |', '|---|---|---:|---:|---:|']
    for platform in sorted(summary, reverse=True):
        for c in ORDER:
            if c not in summary[platform]: continue
            m = summary[platform][c]
            lines.append(f"| {platform} | {LABEL[c]} | {m['cpuSecondsPerAudioSecond']:.3f} | {m['cpuSecondsPerWallSecond']:.2f} | {m['loadSeconds']:.3f} |")
    lines += ['', '## Срезы по длине', '', '| Platform | Variant | Bucket | N | p50, ms | p99, ms | Aggregate RTF |', '|---|---|---|---:|---:|---:|---:|']
    for platform in sorted(summary, reverse=True):
        for c in ORDER:
            if c not in summary[platform]: continue
            for bucket, m in summary[platform][c]['byBucket'].items():
                lines.append(f"| {platform} | {LABEL[c]} | {bucket} | {m['n']} | {m['latencyP50']*1000:.0f} | {m['latencyP99']*1000:.0f} | {m['aggregateRTF']:.4f} |")
    lines += ["", "## Ограничения", "",
              "- MLX acoustic model использует GPU, ExecuTorch acoustic model — CPU. Общий Swift G2P включает MLX BART fallback для неизвестных слов; его device отдельно не фиксировался. CPU здесь обозначает backend акустической модели, не гарантирует отсутствие GPU во всём frontend.",
              "- Сравниваются целые конфигурации с общим Swift frontend и разными адаптациями графа; это не изолированное сравнение framework.",
              "- Original MLX repository bf16 хранит F32. F16 — сохранённая производная версия с F16 весами; dtype всех промежуточных операций не заявляется.",
              "- W8/W4 MLX и INT8 ExecuTorch имеют разное покрытие quantization. Bits не определяют одинаковую точность всего графа.",
              "- Одно приложение-процесс на конфигурацию, фиксированный порядок конфигураций; нет независимых запусков и контроля фоновой нагрузки.",
              "- На iPhone начальный MLX F32 был nominal/fair, а поздние условия преимущественно serious. Это несбалансированная по тепловому состоянию серия: CPU/GPU и precision ratios не изолируют backend / bits от нагрева и порядка.",
              "- p99 по 450 наблюдениям опирается на несколько самых медленных запросов; для группы длины N=150 ещё менее устойчив.",
              "- Footprint снят на границах запросов и может пропустить кратковременный пик. Peak RSS — максимум OS за жизнь этого процесса, включая load/warmup.",
              "- При загрузке MLX acoustic model recycled-buffer cache ограничен 128 MiB; это не лимит всей памяти. У других runtime cache policy остаётся стандартной. Эффект этих настроек отдельно не выделен.",
              "- CPU time включает потоки процесса, не равен wall time или энергии. Энергия и реальный streaming TTFA не измерялись.",
              "- Новая оценка качества/ASR не выполнялась по запросу пользователя; waveform проверяется на непустой конечный массив.", ""]
    (args.output / "PERFORMANCE_RESULTS.md").write_text("\n".join(lines))
    plots(groups, summary, comparisons, args.output / "figures")
    print('Conditions:',len(groups),'measured requests:',sum(len(v)for v in groups.values()))
    print(args.output / 'PERFORMANCE_RESULTS.md')


if __name__ == "__main__": main()
