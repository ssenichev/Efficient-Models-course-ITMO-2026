"""Local text -> Kokoro .pte -> XNNPACK CPU -> host Float32 waveform."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import platform
import time

import numpy as np
import soundfile as sf
import torch

from .assets import sha256
from .frontend import EnglishFrontend, alignment, chunk_phonemes, token_ids
from .threads import configure


def checked_path(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Bundle path escapes its directory")
    return path


class KokoroRuntime:
    def __init__(self, bundle, precision="fp32", threads=4):
        from executorch.runtime import Runtime
        if precision not in ("fp32", "int8"):
            raise ValueError("Choose fp32 or int8")
        self.root, self.precision = Path(bundle), precision
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        if self.manifest["schemaVersion"] != 1 or self.manifest["backend"] != "XNNPACK CPU":
            raise ValueError("Unsupported bundle")
        if version("executorch") != self.manifest["runtimeVersion"]:
            raise ValueError("Runtime version does not match bundle")
        variant = self.manifest["variants"][precision]
        for relative, digest in {**self.manifest["files"], variant["path"]: variant["sha256"]}.items():
            if sha256(checked_path(self.root, relative)) != digest:
                raise ValueError(f"SHA256 mismatch: {relative}")
        self.threads = configure(threads)
        self.frontend = EnglishFrontend()
        self.vocab = json.loads((self.root / "config.json").read_text())["vocab"]
        self.voice = np.fromfile(self.root / "voices/af_heart.bin", dtype="<f4").reshape(510, 256)
        self.program = Runtime.get().load_program(str(checked_path(self.root, variant["path"])))
        self.predict = self.program.load_method("predict")
        self.vocode = self.program.load_method("vocode")
        self.index = 0

    def synthesize(self, text, seed=42):
        started = time.perf_counter()
        phonemes = self.frontend(text)
        chunks = chunk_phonemes(phonemes, self.manifest["maxPhonemes"])
        generator = torch.Generator().manual_seed(seed)
        audio, details = [], []
        with torch.inference_mode():
            for chunk in chunks:
                ids = torch.from_numpy(token_ids(chunk, self.vocab))
                ref = torch.from_numpy(self.voice[min(len(chunk) - 1, 509)].copy()[None])
                pred_start = time.perf_counter()
                d, t_en, duration = self.predict.execute([ids, ref, torch.tensor([1.0])])
                # Own contiguous buffers: input layout must match the export contract.
                d, t_en, duration = d.contiguous().clone(), t_en.contiguous().clone(), duration.clone()
                predict_seconds = time.perf_counter() - pred_start
                aln_array = alignment(duration.numpy(), self.manifest["maxFrames"])
                frames = aln_array.shape[-1]
                noise = [torch.rand(1, 9, generator=generator),
                         torch.randn(1, 9, frames * 600, generator=generator)]
                voc_start = time.perf_counter()
                waveform = self.vocode.execute([d, t_en, torch.from_numpy(aln_array), ref, *noise])[0]
                samples = waveform.reshape(-1).float().clone().numpy()
                if len(samples) != frames * 600 or not np.isfinite(samples).all():
                    raise RuntimeError("Invalid waveform from ExecuTorch")
                audio.append(samples)
                details.append({"phonemes": chunk, "tokens": ids.shape[1], "frames": frames,
                                "predictSeconds": predict_seconds,
                                "vocodeSeconds": time.perf_counter() - voc_start})
        samples = np.concatenate(audio)
        elapsed = time.perf_counter() - started
        measurement = {"runtime": "ExecuTorch", "runtimeVersion": version("executorch"),
                       "backend": "XNNPACK CPU", "precision": self.precision, "text": text,
                       "executorchThreads": self.threads, "pytorchThreads": torch.get_num_threads(),
                       "voice": "af_heart", "speed": 1, "seed": seed,
                       "firstSynthesisAfterLoad": self.index == 0,
                       "synthesisSeconds": elapsed, "audioSeconds": len(samples) / 24000,
                       "rtf": elapsed / (len(samples) / 24000), "samples": len(samples),
                       "clippedFraction": float(np.mean(np.abs(samples) >= 1)), "chunks": details,
                       "timingScope": "text -> host waveform, includes G2P, alignment, noise and copies; excludes loading/WAV/playback"}
        self.index += 1
        return samples, measurement


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, default=Path("../artifacts/VoiceLabET"))
    p.add_argument("--precision", choices=["fp32", "int8"], default="fp32")
    p.add_argument("--text", default="Hello! Your local assistant is ready.")
    p.add_argument("--output", type=Path, default=Path("../artifacts/et-audio"))
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    model = KokoroRuntime(args.bundle, args.precision, args.threads)
    samples, measurement = model.synthesize(args.text, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    stem = args.output / args.precision
    sf.write(stem.with_suffix(".wav"), samples, 24000, subtype="FLOAT")
    report = {"createdAt": datetime.now(timezone.utc).isoformat(), "platform": platform.system(),
              "hardware": platform.machine(), "threads": args.threads,
              "bundleManifestSHA256": sha256(args.bundle / "manifest.json"),
              "source": model.manifest["source"], "measurement": measurement}
    stem.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: measurement[k] for k in ("precision", "synthesisSeconds", "audioSeconds", "rtf")}))
    print(stem.with_suffix(".wav"))


if __name__ == "__main__":
    main()
