"""Analyze original VoiceLab ZIP exports, validate WAV files, and generate figures."""
import argparse
import collections
import hashlib
import io
import json
import math
import re
import statistics
import zipfile
from pathlib import Path, PurePosixPath

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from summarize_mlx import build_report, summarize, compare_prompts

PROMPTS = ["short", "question", "numbers", "names", "medium", "long"]


def ingest(archives, output):
    data = output / "data"
    data.mkdir(parents=True, exist_ok=True)
    paths, reports, checks, provenance = [], [], [], []
    seen = set()
    for archive in archives:
        with zipfile.ZipFile(archive) as z:
            names = [n for n in z.namelist() if PurePosixPath(n).name == "results.json" and not n.startswith("__MACOSX/")]
            if not names:
                raise ValueError(f"No results.json in {archive}")
            for name in names:
                report = json.loads(z.read(name))
                if report["sessionID"] in seen:
                    continue
                seen.add(report["sessionID"])
                stem = re.sub(r"[^A-Za-z0-9_-]", "_", report["platform"] + "-" + report["sessionID"])
                target = data / (stem + ".json")
                target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
                prefix = PurePosixPath(name).parent
                csv_name = str(prefix / "results.csv")
                if csv_name in z.namelist():
                    (data / (stem + ".csv")).write_bytes(z.read(csv_name))
                for row in report["measurements"]:
                    filename = row["wavFilename"]
                    if PurePosixPath(filename).name != filename or not filename.endswith(".wav"):
                        raise ValueError("Invalid WAV filename")
                    buffer = z.read(str(prefix / filename))
                    audio, rate = sf.read(io.BytesIO(buffer), dtype="float32", always_2d=True)
                    finite = bool(np.isfinite(audio).all())
                    valid = (finite and len(audio) > 0 and audio.shape[1] == 1
                             and rate == row["model"]["sampleRate"] and len(audio) == row["samples"]
                             and abs(len(audio) / rate - row["audioSeconds"]) < 1e-6)
                    checks.append({"sessionID": report["sessionID"], "id": row["id"],
                                   "valid": valid, "sampleRate": rate, "frames": len(audio),
                                   "channels": audio.shape[1], "finite": finite,
                                   "clippedFraction": float(np.mean(np.abs(audio) >= 1)) if finite else None,
                                   "peakAbsolute": float(np.max(np.abs(audio))) if finite and len(audio) else None,
                                   "sha256": hashlib.sha256(buffer).hexdigest()})
                paths.append(target)
                reports.append(report)
                provenance.append({"archive": archive.name, "archiveSHA256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                                   "sessionID": report["sessionID"], "reportSHA256": hashlib.sha256(z.read(name)).hexdigest()})
    (data / "audio-checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    (data / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return paths, reports, checks


def header_audit(directory, output):
    baseline_path, quant_path = directory / "bf16-header.json", directory / "8bit-header.json"
    if not baseline_path.exists() or not quant_path.exists():
        return None
    baseline = {k: v for k, v in json.loads(baseline_path.read_text()).items() if k != "__metadata__"}
    quant = {k: v for k, v in json.loads(quant_path.read_text()).items() if k != "__metadata__"}
    packed = [k for k, v in quant.items() if v["dtype"] == "U32"]
    matched = [k for k in packed if k in baseline]
    all_elements = sum(math.prod(v["shape"]) for v in baseline.values())
    quant_elements = sum(math.prod(baseline[k]["shape"]) for k in matched)
    result = {
        "baselineTensorDtypes": dict(collections.Counter(v["dtype"] for v in baseline.values())),
        "quantizedTensorDtypes": dict(collections.Counter(v["dtype"] for v in quant.values())),
        "packedWeightTensors": len(packed), "matchedBaselineTensors": len(matched),
        "baselineElements": all_elements, "elementsInPackedWeightTensors": quant_elements,
        "packedWeightElementFraction": quant_elements / all_elements,
        "baselinePayloadBytes": sum(v["data_offsets"][1] - v["data_offsets"][0] for v in baseline.values()),
        "quantizedPayloadBytes": sum(v["data_offsets"][1] - v["data_offsets"][0] for v in quant.values()),
        "note": "Storage inspection, not a profile of runtime arithmetic or FLOPs. U32 stores packed quantized values.",
    }
    (output / "data/checkpoint-audit.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def figures(groups, output):
    root = output / "figures"
    root.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    x = np.arange(len(PROMPTS))
    pairs = list(sorted(groups.items()))
    width = .7 / max(len(pairs), 1)
    for index, (key, rows) in enumerate(pairs):
        grouped = {p: [r for r in rows if r["promptID"] == p] for p in PROMPTS}
        label = f"{key[0]} / {key[7] if key[5] == 'ExecuTorch' else key[2].split('/')[-1]}"
        offset = x + (index - (len(pairs) - 1) / 2) * width
        def median(prompt, value):
            return statistics.median(value(r) for r in grouped[prompt]) if grouped[prompt] else np.nan
        axes[0].bar(offset, [median(p, lambda r: r["synthesisSeconds"]) for p in PROMPTS], width, label=label)
        axes[1].bar(offset, [median(p, lambda r: r["synthesisSeconds"] / r["audioSeconds"]) for p in PROMPTS], width)
        axes[2].bar(offset, [median(p, lambda r: r["peakMLXActiveBytes"] / 1024**2 if r.get("peakMLXActiveBytes") is not None else np.nan) for p in PROMPTS], width)
    for ax in axes:
        ax.set_xticks(x, PROMPTS, rotation=35, ha="right")
    axes[0].set_ylabel("Median synthesis latency (s)")
    axes[1].set_ylabel("Median RTF (lower is better)")
    axes[2].set_ylabel("Median peak active MLX allocation (MiB)")
    fig.suptitle("Measured speech synthesis configurations")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=1, frameon=False)
    fig.savefig(root / "apple-mlx-results.png", dpi=180)
    fig.savefig(root / "apple-mlx-results.pdf")
    plt.close(fig)


def checkpoint_comparison(groups):
    lines = []
    for key, original in groups.items():
        if key[0] != "macOS" or key[2] != "mlx-community/Kokoro-82M-bf16":
            continue
        for quant_key, quantized in groups.items():
            if (quant_key[0], quant_key[1], quant_key[4]) != (key[0], key[1], key[4]):
                continue
            if quant_key[2] != "mlx-community/Kokoro-82M-8bit":
                continue
            paired = compare_prompts(original, quantized)
            original_rtf = sum(r["synthesisSeconds"] for r in original) / sum(r["audioSeconds"] for r in original)
            quant_rtf = sum(r["synthesisSeconds"] for r in quantized) / sum(r["audioSeconds"] for r in quantized)
            original_peak = max(r["peakMLXActiveBytes"] for r in original)
            quant_peak = max(r["peakMLXActiveBytes"] for r in quantized)
            lines += ["## Mac: original и mixed 8-bit", "",
                      "Одинаковые hardware и Release build, тексты, голос, speed и seed. Это разные сессии; порядок и число повторов не сбалансированы.",
                      "Таблица сопоставляет медианы каждой фразы: два original-повтора и один 8-bit-повтор. Суммарные времена 12 и 6 запросов напрямую не сравниваются.", "",
                      "| Фраза | Original, s | 8-bit, s | 8-bit / original | Аудио original / 8-bit, s |",
                      "|---|---:|---:|---:|---:|"]
            for row in paired:
                lines.append(f"| {row['promptID']} | {row['referenceSeconds']:.4f} | {row['candidateSeconds']:.4f} | {row['candidateSeconds']/row['referenceSeconds']:.3f}× | {row['referenceAudioSeconds']:.3f} / {row['candidateAudioSeconds']:.3f} |")
            lines += ["", f"Aggregate RTF original {original_rtf:.4f}, 8-bit {quant_rtf:.4f}: в этих выгрузках RTF 8-bit выше на {quant_rtf/original_rtf-1:.1%}. Общего ускорения от готового 8-bit checkpoint не показано.",
                      f"Максимальный peak active MLX: {original_peak/1024**2:.1f} → {quant_peak/1024**2:.1f} MiB, снижение {1-quant_peak/original_peak:.1%}. Это память allocator на этом наборе, не только веса и не вся RAM процесса.",
                      "Главное расхождение — long; единичный замер не устанавливает причину. Для остальных пяти фраз значения 8-bit ниже, но малые различия нельзя считать устойчивым выигрышем без повторов.",
                      "Original short в двух проходах также заметно различается (см. MAC_BENCHMARK.md). Batch warmup не доказывает прогрев всех форм/вычислений. Следующий полезный замер — несколько повторов обоих checkpoint с теми же текстами."]
            for phone_key, phone in groups.items():
                if phone_key[0] != "iOS" or (phone_key[2], phone_key[3], phone_key[4]) != (quant_key[2], quant_key[3], quant_key[4]):
                    continue
                compare_prompts(quantized, phone)
                mac_wall = sum(r["synthesisSeconds"] for r in quantized)
                phone_wall = sum(r["synthesisSeconds"] for r in phone)
                phone_rtf = phone_wall / sum(r["audioSeconds"] for r in phone)
                lines += ["", "## Один 8-bit checkpoint: Mac и iPhone", "",
                          f"Один repository и snapshot `{quant_key[3]}`, одинаковые тексты/голос/speed/seed и Release. По одному проходу на каждом устройстве.",
                          f"Синтез шести фраз: Mac {mac_wall:.3f} s, iPhone {phone_wall:.3f} s; отношение времени iPhone / Mac {phone_wall/mac_wall:.2f}×. RTF {quant_rtf:.4f} и {phone_rtf:.4f} соответственно.",
                          "Это сравнение двух устройств на одном checkpoint. Длительности аудио немного различаются; равный seed не доказывает побитовую идентичность выходов. Оно не измеряет преимущество MLX перед другим runtime."]
    return lines


def analysis(paths, reports, checks, audit, output):
    groups, _ = summarize(paths)
    lines = ["# Анализ запусков VoiceLab на Mac и iPhone", "",
             "В основной таблице только фиксированные фразы. Warmup, первый синтез и custom-запросы исключены.",
             "Одинаковые тексты, голос af_heart, speed 1 и seed 42. Mac original: два прохода; Mac 8-bit и iPhone 8-bit: по одному. Все запуски Release.", "",
             "| Устройство | Checkpoint | N | Аудио, s | Синтез, s | RTF aggregate | Быстрее real time | Latency p50, s | Peak MLX, MiB |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, rows in sorted(groups.items()):
        wall = sum(r["synthesisSeconds"] for r in rows)
        duration = sum(r["audioSeconds"] for r in rows)
        peaks = [r["peakMLXActiveBytes"] for r in rows if r.get("peakMLXActiveBytes") is not None]
        peak = f"{max(peaks)/1024**2:.1f}" if peaks else "—"
        label = key[7] if key[5] == "ExecuTorch" else key[2].split('/')[-1]
        lines.append(f"| {key[0]} / {key[1]} | {label} | {len(rows)} | {duration:.3f} | {wall:.3f} | {wall/duration:.4f} | {duration/wall:.2f}× | {statistics.median(r['synthesisSeconds'] for r in rows):.3f} | {peak} |")
    lines += ["", "![Measured configurations](figures/apple-mlx-results.png)", "", "## Что подтверждено", "",
              "Локальный синтез через MLX/Metal работает в Release на Mac и физическом iPhone. На выгруженном фиксированном наборе все три конфигурации быстрее реального времени.",
              "Максимальный latency фиксированного iPhone batch приходится на long. Память в таблице — active allocation MLX, а не footprint всего приложения.",
              "В сохранённых записях thermalState nominal; это не длительный тест нагрева или энергопотребления.",
              "Теперь есть original/8-bit на одном Mac и один 8-bit snapshot на двух устройствах. Число повторов мало; превосходство MLX над CPU/ONNX/ANE не измерено.", ""]
    comparison = checkpoint_comparison(groups)
    if comparison:
        lines += comparison + [""]
        (output / "CHECKPOINT_COMPARISON.md").write_text("# Сопоставление checkpoint и устройств\n\n" + "\n".join(comparison) + "\n")
    lines += ["## Первый синтез после загрузки модели", "",
              "| Устройство | Session suffix | Checkpoint | Первый синтез, s | Аудио, s | Подготовка модели, s |", "|---|---|---|---:|---:|---:|"]
    for report in reports:
        for row in report["measurements"]:
            if row["firstSynthesisAfterLoad"]:
                lines.append(f"| {report['platform']} / {report['hardware']} | {report['sessionID'][-6:]} | {row['model']['checkpointLabel']} | {row['synthesisSeconds']:.3f} | {row['audioSeconds']:.3f} | {row['model']['loadSeconds']:.3f} |")
    lines += ["", "Первый синтез после загрузки модели не обязательно означает холодный процесс/GPU-кэш. В новом Mac-архиве он занимает около 0.67 s, а загрузка — 0.12–0.15 s; первые предыдущие запуски были значительно медленнее. Это не взаимозаменяемые cold-start измерения. По логам нельзя разделить вклад компиляции GPU, G2P и других инициализаций. Подготовка модели может включать сетевую загрузку; это не чистое чтение локальных весов.",
              "Для демонстрации полезен предварительный синтез при открытом приложении. Это переносит стоимость подготовки, а не отменяет её.", "", "## Техническая проверка аудио", "",
              f"Проверены {len(checks)} WAV. Валидных: {sum(c['valid'] for c in checks)}. Проверяются finite samples, mono, частота дискретизации, число samples и совпадение длительности с JSON.",
              f"Максимальная доля samples с |amplitude| ≥ 1: {max((c['clippedFraction'] or 0) for c in checks):.6f}.",
              "Эти проверки не измеряют естественность, разборчивость или полноту произнесённого текста. В экспорт попадают успешные записи; частота всех ошибок приложения по этим файлам не определяется."]
    non_english = [(report["platform"], r["text"]) for report in reports for r in report["measurements"]
                   if any("\u0400" <= char <= "\u04ff" for char in r["text"])]
    if non_english:
        lines += ["", "Обнаружен custom-запрос с кириллицей. Он исключён из основной таблицы; английский голос af_heart не является валидированным русским TTS-режимом."]
    if audit:
        lines += ["", "## Что хранится в checkpoint", "",
                  f"В заголовке использованного repository `Kokoro-82M-bf16` все {sum(audit['baselineTensorDtypes'].values())} тензоров имеют storage dtype F32. Название BF16 не описывает точность этих опубликованных весов.",
                  f"В 8-bit найдены {audit['packedWeightTensors']} упакованных U32 weight-тензоров. Они соответствуют {audit['elementsInPackedWeightTensors']:,} из {audit['baselineElements']:,} элементов baseline ({audit['packedWeightElementFraction']:.1%}). U32 здесь контейнер упакованных 8-bit значений; scales/biases и многие другие веса остаются F32.",
                  f"Tensor payload: {audit['baselinePayloadBytes']/1024**2:.2f} → {audit['quantizedPayloadBytes']/1024**2:.2f} MiB, сокращение {1-audit['quantizedPayloadBytes']/audit['baselinePayloadBytes']:.1%}. Voice/config resources сюда не включены.",
                  "Это анализ хранения весов, не измерение dtype каждой операции или доли FLOPs INT8. Заголовки и audit JSON сохранены в reports/data/."]
    lines += ["", "## Что ещё полезно сделать", "",
              "1. При наличии времени ещё 2–3 прохода original и 8-bit на Mac, особенно long; повторять оба checkpoint, чтобы оценить вариативность.",
              "2. Original checkpoint на iPhone — необязательное дополнение для сравнения внутри телефона.",
              "3. Прослушивание нескольких WAV людьми с комментариями; офлайн-запуск с подготовленным кэшем и короткое видео.",
              "4. CPU/INT8 и ExecuTorch остаются отложенной частью исходного задания.", ""]
    (output / "LOCAL_ANALYSIS.md").write_text("\n".join(lines))
    (output / "MLX_RESULTS.md").write_text(build_report(paths))
    figures(groups, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports"))
    parser.add_argument("--headers", type=Path, default=Path("reports/data/checkpoint-headers"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    paths, reports, checks = ingest(args.archives, args.output)
    audit = header_audit(args.headers, args.output)
    analysis(paths, reports, checks, audit, args.output)
    print(args.output / "LOCAL_ANALYSIS.md")


if __name__ == "__main__":
    main()
