"""Optional ASR intelligibility proxy. This does not replace expert listening."""
import argparse
import json
import hashlib
from pathlib import Path
import re
import urllib.request

MODEL = "facebook/wav2vec2-base-960h"
REVISION = "22aad52d435eb6dbaf354bdad9b0da84ce7d6156"
FILES = ["config.json", "preprocessor_config.json", "vocab.json", "tokenizer_config.json",
         "special_tokens_map.json", "model.safetensors"]


def words(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, a in enumerate(reference, 1):
        current = [i]
        for j, b in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j-1] + (a != b)))
        previous = current
    return previous[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="results.json from voicelab_et.benchmark")
    parser.add_argument("--model-dir", type=Path, default=Path("../artifacts/et-asr"))
    parser.add_argument("--output", type=Path, default=Path("../reports/data/executorch-asr.json"))
    args = parser.parse_args()
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    import torch
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    args.model_dir.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        path = args.model_dir / name
        if path.exists():
            continue
        print(f"downloading ASR {name}", flush=True)
        temporary = path.with_suffix(path.suffix + ".partial")
        with urllib.request.urlopen(f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}", timeout=60) as response, temporary.open("wb") as f:
            while block := response.read(1024 * 1024):
                f.write(block)
        temporary.replace(path)
    torch.set_num_threads(4)
    processor = Wav2Vec2Processor.from_pretrained(str(args.model_dir), local_files_only=True)
    model = Wav2Vec2ForCTC.from_pretrained(str(args.model_dir), local_files_only=True).eval()
    report = json.loads(args.report.read_text())
    rows, totals, hypotheses = [], {}, {}
    for row in report["measurements"]:
        if row["warmup"] or row["firstSynthesisAfterLoad"] or row["promptID"] == "custom":
            continue
        wav = args.report.parent / row["wavFilename"]
        audio, rate = sf.read(wav, dtype="float32")
        if rate != 24000 or audio.ndim != 1 or not np.isfinite(audio).all():
            raise ValueError("Expected finite mono 24 kHz audio")
        audio_sha256 = hashlib.sha256(wav.read_bytes()).hexdigest()
        if audio_sha256 not in hypotheses:
            inputs = processor(resample_poly(audio, 2, 3), sampling_rate=16000, return_tensors="pt")
            with torch.inference_mode():
                prediction = model(**inputs).logits.argmax(-1)
            hypotheses[audio_sha256] = processor.batch_decode(prediction)[0]
        hypothesis = hypotheses[audio_sha256]
        reference_words, hypothesis_words = words(row["text"]), words(hypothesis)
        errors = distance(reference_words, hypothesis_words)
        condition = row["model"]["checkpointLabel"]
        total = totals.setdefault(condition, {"errors": 0, "words": 0, "utterances": 0})
        total["errors"] += errors; total["words"] += len(reference_words); total["utterances"] += 1
        rows.append({"condition": condition, "id": row["id"], "promptID": row["promptID"],
                     "reference": row["text"], "hypothesis": hypothesis, "errors": errors,
                     "referenceWords": len(reference_words), "audioSHA256": audio_sha256})
        print(f"{condition} {row['promptID']}: {errors} word errors", flush=True)
    for total in totals.values():
        total["wer"] = total["errors"] / max(total["words"], 1)
    from .assets import sha256
    result = {"model": MODEL, "revision": REVISION, "sourceSession": report["sessionID"],
              "reportSHA256": sha256(args.report), "normalization": "lowercase ASCII words; punctuation removed",
              "scope": "ASR proxy on a small English set, not naturalness, MOS or human expert evaluation",
              "distinctAudioFiles": len(hypotheses),
              "totals": totals, "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
