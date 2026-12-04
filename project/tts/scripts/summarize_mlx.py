"""Turn VoiceLab JSON exports into a compact report. Python standard library only."""
import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def quantile(values, q):
    values = sorted(values)
    position = (len(values) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def summarize(paths, include_custom=False):
    groups = defaultdict(list)
    cold = []
    seen = set()
    for path in paths:
        report = json.loads(Path(path).read_text())
        if report.get("schemaVersion") not in (1, 2, 3):
            raise ValueError("Unsupported report schema: " + str(path))
        for row in report["measurements"]:
            key_id = (report["sessionID"], row["id"])
            if key_id in seen:
                continue
            seen.add(key_id)
            wall, audio = row["synthesisSeconds"], row["audioSeconds"]
            if not all(math.isfinite(v) and v > 0 for v in (wall, audio)):
                raise ValueError("Invalid duration: " + str(key_id))
            if row["warmup"]:
                continue
            model = row["model"]
            key = (report["platform"], report["hardware"], model["repository"],
                   model.get("revision") or "unknown", report["buildConfiguration"],
                   model.get("runtime") or report.get("runtime", "MLX Audio Swift"),
                   model.get("backend") or report.get("backend", "MLX Metal GPU"),
                   model.get("checkpointLabel", model["repository"].split("/")[-1]),
                   model.get("artifactSHA256") or "")
            if row["firstSynthesisAfterLoad"]:
                cold.append((key, wall, wall / audio))
            elif include_custom or row.get("promptID") != "custom":
                groups[key].append(row)
    return groups, cold


def compare_prompts(reference, candidate):
    """Compare per-prompt medians, matching text/voice/settings despite unequal repeat counts."""
    def grouped(rows):
        result = defaultdict(list)
        for row in rows:
            signature = tuple(row[k] for k in ("promptID", "text", "voice", "speed", "seed"))
            result[signature].append(row)
        return result

    left, right = grouped(reference), grouped(candidate)
    if not left or left.keys() != right.keys():
        raise ValueError("Comparison requires identical prompts, texts, voices, speeds and seeds")
    return [{"promptID": key[0], "referenceN": len(left[key]), "candidateN": len(right[key]),
             "referenceSeconds": statistics.median(r["synthesisSeconds"] for r in left[key]),
             "candidateSeconds": statistics.median(r["synthesisSeconds"] for r in right[key]),
             "referenceAudioSeconds": statistics.median(r["audioSeconds"] for r in left[key]),
             "candidateAudioSeconds": statistics.median(r["audioSeconds"] for r in right[key])}
            for key in left]


def build_report(paths, include_custom=False):
    groups, cold = summarize(paths, include_custom=include_custom)
    lines = ["# VoiceLab: результаты синтеза", "",
             "Измерен текст → готовые host samples; загрузка, запись WAV и playback исключены.",
             "Прогрев и первый синтез после загрузки исключены из основной таблицы.",
             "Произвольные запросы custom " + ("включены." if include_custom else "исключены; сравнивается фиксированный набор."), "",
             "| Платформа / hardware | Модель / backend | Snapshot / PTE SHA | Build | N | Latency p50, s | RTF aggregate | RTF p50 | RTF p95 | Peak MLX active, MiB |",
             "|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for key, rows in sorted(groups.items()):
        platform, hardware, model, revision, build = key[:5]
        rtf = [r["synthesisSeconds"] / r["audioSeconds"] for r in rows]
        wall = [r["synthesisSeconds"] for r in rows]
        aggregate = sum(wall) / sum(r["audioSeconds"] for r in rows)
        peaks = [r["peakMLXActiveBytes"] for r in rows if r.get("peakMLXActiveBytes") is not None]
        peak = f"{max(peaks) / 1024**2:.1f}" if peaks else "—"
        label = key[7] if key[5] == "ExecuTorch" else model.split('/')[-1]
        artifact = f" / {key[8][:12]}" if key[8] else ""
        lines.append(f"| {platform} / {hardware} | {label} / {key[6]} | {revision[:12]}{artifact} | {build} | {len(rows)} | {statistics.median(wall):.3f} | {aggregate:.3f} | {statistics.median(rtf):.3f} | {quantile(rtf, .95):.3f} | {peak} |")
    if not groups:
        lines += ["", "Прогретых измерений пока нет: запустите в приложении «6 фраз»."]
    if cold:
        lines += ["", "## Первые синтезы после загрузки", "",
                  "| Устройство | Модель | Синтез, s | RTF |", "|---|---|---:|---:|"]
        for key, wall, rtf in cold:
            lines.append(f"| {key[0]} / {key[1]} | {key[2].split('/')[-1]} | {wall:.3f} | {rtf:.3f} |")
    lines += ["", "## Ограничения", "",
              "Малый демонстрационный набор. MLX allocator memory отличается от RAM всего процесса.",
              "Модель с названием 8-bit/4-bit может содержать участки другой точности.",
              "Разные backend и адаптации модели сравниваются как целые системы; это не изолированная оценка квантизации. ANE не используется.",
              "Качество оценивается отдельным прослушиванием сохранённых WAV.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--include-custom", action="store_true", help="Also include arbitrary user prompts")
    parser.add_argument("--output", type=Path, default=Path("reports/MLX_RESULTS.md"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(build_report(args.reports, include_custom=args.include_custom))
    print(args.output)


if __name__ == "__main__":
    main()
