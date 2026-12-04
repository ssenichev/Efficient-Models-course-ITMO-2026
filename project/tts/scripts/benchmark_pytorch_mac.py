"""Optional native eager PyTorch CPU/MPS reference on the identical performance corpus."""
import argparse
import contextlib
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
import platform
from pathlib import Path
import resource
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "executorch"))


def ordered(rows, pass_index):
    rows = list(rows)
    state = 20261204 + pass_index
    for index in range(len(rows) - 1, 0, -1):
        state = (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        other = state % (index + 1)
        rows[index], rows[other] = rows[other], rows[index]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--precision", choices=["fp32", "amp-fp16"], default="fp32")
    parser.add_argument("--assets", type=Path, default=ROOT / "artifacts/et-source")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if sys.platform != "darwin":
        raise SystemExit("Run this baseline natively on the Mac")
    if args.precision != "fp32" and args.device != "mps":
        raise SystemExit("AMP FP16 reference is MPS only")
    import numpy as np
    import torch
    from kokoro import KModel, KPipeline
    from voicelab_et.assets import sha256

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable")
    library_path = ROOT / "artifacts/libvoicelab_stats.dylib"
    if not library_path.exists():
        subprocess.run(["clang", "-dynamiclib", "-O2", str(ROOT / "scripts/mac_process_stats.c"), "-o", str(library_path)], check=True)
    library = ctypes.CDLL(str(library_path))
    library.voicelab_memory.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]

    def snapshot():
        usage = resource.getrusage(resource.RUSAGE_SELF)
        footprint, resident = ctypes.c_uint64(), ctypes.c_uint64()
        status = library.voicelab_memory(ctypes.byref(footprint), ctypes.byref(resident))
        return {"footprintBytes": footprint.value if status == 0 else None,
                "residentBytes": resident.value if status == 0 else None,
                "lifetimePeakRSSBytes": usage.ru_maxrss,
                "userCPUSeconds": usage.ru_utime, "systemCPUSeconds": usage.ru_stime}

    def sync():
        if args.device == "mps": torch.mps.synchronize()

    corpus_path = ROOT / "data/performance_prompts.json"
    prompts = json.loads(corpus_path.read_text())[:args.limit]
    load_start = time.perf_counter()
    # Kokoro's upstream real STFT option avoids unsupported complex MPS tensors.
    model = KModel(repo_id="hexgrad/Kokoro-82M", config=str(args.assets / "config.json"),
                   model=str(args.assets / "kokoro-v1_0.pth"), disable_complex=args.device == "mps").to(args.device).eval()
    pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", model=model)
    voice = torch.load(args.assets / "voices/af_heart.pt", map_location="cpu", weights_only=True)
    pipeline.load_voice(voice)
    sync()
    model_info = {"repository": "hexgrad/Kokoro-82M", "revision": "f3ff3571791e39611d31c381e3a41a3af07b4987",
                  "checkpointLabel": f"PyTorch {args.device.upper()} {args.precision}", "runtime": "PyTorch",
                  "runtimeVersion": torch.__version__, "backend": "MPS GPU (upstream real STFT)" if args.device == "mps" else "eager CPU (original complex STFT)",
                  "sampleRate": 24000, "modelFilesBytes": (args.assets / "kokoro-v1_0.pth").stat().st_size,
                  "artifactSHA256": sha256(args.assets / "kokoro-v1_0.pth"), "threads": args.threads,
                  "mpsCPUFallbackEnvironment": os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', 'not set'),
                  "precision": args.precision, "processAfterLoad": snapshot()}
    model_info["loadSeconds"] = time.perf_counter() - load_start
    session = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ-") + uuid.uuid4().hex[:6]
    output = ROOT / "artifacts/pytorch-native" / session
    output.mkdir(parents=True)
    report = {"schemaVersion": 3, "sessionID": session, "platform": "macOS",
              "hardware": subprocess.check_output(["sysctl", "-n", "hw.model"], text=True).strip(),
              "operatingSystem": platform.platform(), "buildConfiguration": "Python eager, inference_mode",
              "benchmark": {"corpus": "performance-v1", "corpusSHA256": sha256(corpus_path),
                            "uniquePrompts": len(prompts), "repeats": args.repeats, "audioSaved": False,
                            "ordering": "deterministic Fisher-Yates, seed 20261204 + pass",
                            "warmup": "one first prompt from each length bucket; excluded"}, "measurements": []}
    started = time.perf_counter()
    tasks = [(next(p for p in prompts if p["bucket"] == bucket), -1) for bucket in ["short", "medium", "long"] if any(p["bucket"] == bucket for p in prompts)]
    tasks += [(p, k) for k in range(args.repeats) for p in ordered(prompts, k)]
    for index, (prompt, pass_index) in enumerate(tasks):
        torch.manual_seed(42)
        sync(); before = snapshot(); start = time.perf_counter()
        chunks = []
        with torch.inference_mode(), (torch.autocast("mps", dtype=torch.float16) if args.precision == "amp-fp16" else contextlib.nullcontext()):
            for generated in pipeline(prompt["text"], voice=voice, speed=1.0):
                if generated.audio is None: raise RuntimeError("Missing audio")
                chunks.append(generated.audio.detach().float().cpu().numpy())
        sync()
        audio = np.concatenate(chunks)
        elapsed = time.perf_counter() - start
        after = snapshot()
        if not len(audio) or not np.isfinite(audio).all(): raise RuntimeError("Invalid waveform")
        row = {"id": str(uuid.uuid4()), "model": model_info, "promptID": prompt["id"], "text": prompt["text"],
               "voice": "af_heart", "speed": 1, "seed": 42, "warmup": pass_index < 0,
               "firstSynthesisAfterLoad": index == 0, "synthesisSeconds": elapsed,
               "audioSeconds": len(audio) / 24000, "samples": len(audio), "audioSaved": False,
               "thermalState": "not measured", "peakMLXActiveBytes": None, "chunkCount": len(chunks),
               "performance": {"context": {"pass": pass_index, "requestIndex": index - 3, "bucket": prompt["bucket"]},
                 "footprintBeforeBytes": before["footprintBytes"], "footprintAfterBytes": after["footprintBytes"],
                 "residentAfterBytes": after["residentBytes"], "lifetimePeakRSSBytes": after["lifetimePeakRSSBytes"],
                 "userCPUSeconds": after["userCPUSeconds"] - before["userCPUSeconds"],
                 "systemCPUSeconds": after["systemCPUSeconds"] - before["systemCPUSeconds"],
                 "thermalStateAfter": "not measured", "secondsSinceModelLoad": time.perf_counter() - started}}
        report["measurements"].append(row)
        if index % 10 == 0 or index == len(tasks) - 1:
            (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"{args.device} {args.precision} {index+1}/{len(tasks)} {prompt['id']}: {elapsed:.3f}s", flush=True)
    print(output / "results.json")


if __name__ == "__main__": main()
