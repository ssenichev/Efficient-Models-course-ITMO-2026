"""Prepare three same-device FP32/INT8 listening pairs, without publishing scores."""
import argparse
import csv
import json
from pathlib import Path
import random
import shutil
import zipfile


def prepare(report_path, destination, key_path):
    report = json.loads(report_path.read_text())
    destination.mkdir(parents=True, exist_ok=False)
    rng = random.Random(42)
    key, instructions = {}, ["Оценка речи: FP32 / INT8 на одном устройстве", "",
        "Прослушайте A и B каждой пары. Заполните ratings.csv: понятность и",
        "естественность от 1 до 5, отметьте шумы, искажения, пропуски и паузы.",
        "Порядок условий перемешан. Ключ и любые результаты заранее не включены.", ""]
    for index, prompt in enumerate(["short", "numbers", "long"], 1):
        selected = []
        for precision in ["FP32", "INT8"]:
            selected.append(next(row for row in report["measurements"]
                if row["promptID"] == prompt and not row["warmup"]
                and row["model"].get("runtime") == "ExecuTorch"
                and precision in row["model"]["checkpointLabel"]))
        rng.shuffle(selected)
        for label, row in zip(["A", "B"], selected):
            filename = f"pair-{index}-{label}.wav"
            shutil.copyfile(report_path.parent / row["wavFilename"], destination / filename)
            key[filename] = {"model": row["model"]["checkpointLabel"], "measurementID": row["id"],
                             "sessionID": report["sessionID"], "platform": report["platform"]}
        instructions.extend([f"Пара {index}: {selected[0]['text']}", ""])
    (destination / "README.txt").write_text("\n".join(instructions))
    with (destination / "ratings.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["listener", "english_level", "pair", "sample", "intelligibility_1_to_5",
                         "naturalness_1_to_5", "artifacts", "comment"])
        for pair in range(1, 4):
            for label in ["A", "B"]:
                writer.writerow(["", "", pair, label, "", "", "", ""])
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_text(json.dumps(key, ensure_ascii=False, indent=2) + "\n")
    archive = destination.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(destination.iterdir()):
            z.write(path, path.name)
    print(archive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/native-listening"))
    parser.add_argument("--key", type=Path, default=Path("reports/data/native-listening-key.json"))
    args = parser.parse_args()
    prepare(args.report, args.output, args.key)
