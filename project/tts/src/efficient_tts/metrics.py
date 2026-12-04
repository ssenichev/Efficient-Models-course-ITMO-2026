"""Metric definitions shared by the experiment protocol and report generator."""

import math
import random
import statistics


def percentile(values, q):
    if not values or not 0 <= q <= 1:
        raise ValueError("Expected nonempty values and q in [0, 1]")
    ordered = sorted(values)
    if any(not math.isfinite(x) for x in ordered):
        raise ValueError("Non-finite measurement")
    index = (len(ordered) - 1) * q
    low, high = math.floor(index), math.ceil(index)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def summarize(rows):
    if not rows:
        raise ValueError("No measurements")
    if any(r["wall_s"] <= 0 or r["audio_s"] <= 0 for r in rows):
        raise ValueError("Durations must be positive")
    wall = [r["wall_s"] for r in rows]
    rtf = [r["wall_s"] / r["audio_s"] for r in rows]
    return {
        "n": len(rows),
        "latency_p50_s": percentile(wall, 0.5),
        "latency_p95_s": percentile(wall, 0.95),
        "rtf_p50": percentile(rtf, 0.5),
        "rtf_p95": percentile(rtf, 0.95),
        "rtf_aggregate": sum(wall) / sum(r["audio_s"] for r in rows),
        "ttfa_p50_s": percentile([r["ttfa_s"] for r in rows], 0.5),
    }


def paired_speedup(baseline, candidate, samples=2000, seed=42):
    """Pair medians by utterance; bootstrap utterances, not repeated timings."""
    def aggregate(rows):
        grouped = {}
        for row in rows:
            grouped.setdefault(row["utterance_id"], []).append(row["wall_s"])
        return {key: statistics.median(value) for key, value in grouped.items()}

    left, right = aggregate(baseline), aggregate(candidate)
    if not left or left.keys() != right.keys():
        raise ValueError("Paired comparison requires identical nonempty utterance sets")
    if samples < 100 or any(x <= 0 for x in [*left.values(), *right.values()]):
        raise ValueError("Invalid bootstrap settings or latency")
    ratios = [left[key] / right[key] for key in sorted(left)]
    rng = random.Random(seed)
    boot = [statistics.mean(rng.choices(ratios, k=len(ratios))) for _ in range(samples)]
    return {"mean_utterance_speedup": statistics.mean(ratios),
            "ci95_low": percentile(boot, 0.025), "ci95_high": percentile(boot, 0.975),
            "n_utterances": len(ratios), "bootstrap_samples": samples, "seed": seed}
