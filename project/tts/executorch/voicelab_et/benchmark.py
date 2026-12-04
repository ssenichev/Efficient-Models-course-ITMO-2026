"""Benchmark real FP32/INT8 .pte programs with the same six VoiceLab English texts."""
import argparse
import csv
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import platform
import time
import uuid

import soundfile as sf

from .runtime import KokoroRuntime

PROMPTS = [
    ("short", "Hello! Your local assistant is ready."),
    ("question", "Would you like me to read the next message?"),
    ("numbers", "Your meeting starts at three thirty in room twenty four."),
    ("names", "Elizabeth and Jonathan are waiting in Cambridge."),
    ("medium", "This answer was generated and spoken entirely on your device, without sending the text to a speech service."),
    ("long", "Here is the summary of your schedule. Start with the project review in the morning, leave enough time for lunch, and finish the day by checking the results of the experiment."),
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, default=Path("../artifacts/VoiceLabET"))
    p.add_argument("--output", type=Path, default=Path("../artifacts/et-benchmark"))
    p.add_argument("--precision", choices=["fp32", "int8", "both"], default="both")
    p.add_argument("--repeats", type=int, choices=range(1, 11), default=1)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    session = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ-") + uuid.uuid4().hex[:6]
    output = args.output / session
    output.mkdir(parents=True)
    report = {"schemaVersion": 2, "sessionID": session, "platform": platform.system(),
              "hardware": platform.machine(), "operatingSystem": platform.platform(),
              "buildConfiguration": "Python runtime", "runtime": "ExecuTorch", "backend": "XNNPACK CPU",
              "threads": args.threads, "memoryDefinition": "MLX fields absent; process footprint not measured",
              "measurements": []}
    for precision in (["fp32", "int8"] if args.precision == "both" else [args.precision]):
        load_start = time.perf_counter()
        runtime = KokoroRuntime(args.bundle, precision, args.threads)
        loaded_seconds = time.perf_counter() - load_start
        variant = runtime.manifest["variants"][precision]
        model = {"repository": runtime.manifest["source"]["repository"],
                 "revision": runtime.manifest["source"]["revision"],
                 "checkpointLabel": f"ExecuTorch {precision.upper()} · CPU",
                 "runtime": "ExecuTorch", "runtimeVersion": runtime.manifest["runtimeVersion"],
                 "backend": "XNNPACK CPU", "artifactSHA256": variant["sha256"],
                 "sampleRate": 24000, "loadSeconds": loaded_seconds, "modelFilesBytes": variant["bytes"],
                 "quantizationConfig": variant["quantization"]["scheme"]}
        tasks = [("warmup", "Your local assistant is ready.")]
        tasks += PROMPTS * args.repeats
        for prompt_id, text in tasks:
            audio, row = runtime.synthesize(text)
            row.update(id=str(uuid.uuid4()).upper(), model=model, promptID=prompt_id,
                       warmup=prompt_id == "warmup", thermalState="not measured",
                       timestamp=datetime.now(timezone.utc).isoformat())
            row["wavFilename"] = row["id"] + ".wav"
            sf.write(output / row["wavFilename"], audio, 24000, subtype="FLOAT")
            report["measurements"].append(row)
            (output / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
            print(f"{precision} {prompt_id}: {row['synthesisSeconds']:.3f}s / {row['audioSeconds']:.3f}s; RTF {row['rtf']:.3f}", flush=True)
        del runtime
        gc.collect()
    with (output / "results.csv").open("w", newline="") as f:
        columns = ["precision", "promptID", "warmup", "synthesisSeconds", "audioSeconds", "rtf", "wavFilename"]
        writer = csv.DictWriter(f, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["measurements"])
    print(output)


if __name__ == "__main__":
    main()
