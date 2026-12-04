"""Export and verify Kokoro FP32 and dynamic W8A8 programs for XNNPACK CPU."""
import argparse
from collections import Counter
import gc
from importlib.metadata import version
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from . import model as K, quant
from .assets import REVISION, sha256
from .frontend import EnglishFrontend, token_ids

ET_VERSION = "1.5.0"
TORCH_VERSION = "2.14.0"
TRACE_TEXT = "The capital of France is Paris, a city of art and light."
CHECK_TEXTS = ["Hello! Your local assistant is ready.",
               "Your meeting starts at three thirty in room twenty four."]


def prepare_input(km, voice, frontend, text):
    phonemes = frontend(text)
    ids = torch.from_numpy(token_ids(phonemes, km.vocab))
    ref = voice[min(len(phonemes) - 1, len(voice) - 1)].reshape(1, 256).contiguous()
    return ids, ref, torch.tensor([1.0])


def vocoder_input(km, predict_inputs, seed=42):
    with torch.no_grad():
        d, t_en, durations = K.Predict(km).eval()(*predict_inputs)
    aln = K.alignment(durations)
    return (d, t_en, aln, predict_inputs[1], *noise(aln.shape[-1], seed))


def noise(frames, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(1, 9, generator=g), torch.randn(1, 9, frames * K.SAMPLES_PER_FRAME, generator=g)


def maximum_inputs(km, ref, n, frames):
    """Trace qd8 convolutions at the upper bound to reserve correct dynamic workspaces."""
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(1, km.bert.config.vocab_size, (1, n), generator=g)
    ids[0, 0] = ids[0, -1] = 0
    duration = torch.full((n,), frames // n, dtype=torch.int64)
    duration[:frames - int(duration.sum())] += 1
    pred = ids, ref, torch.tensor([1.0])
    voc = (torch.randn(1, n, 640, generator=g) * .5,
           torch.randn(1, 512, n, generator=g) * .5, K.alignment(duration), ref,
           *noise(frames, 42))
    return pred, voc


def validate_program(km, path, voice, frontend, precision, max_phonemes, max_frames):
    from executorch.runtime import Runtime
    program = Runtime.get().load_program(str(path))
    pred, voc = program.load_method("predict"), program.load_method("vocode")
    results = []
    with torch.no_grad():
        for index, text in enumerate(CHECK_TEXTS):
            inputs = prepare_input(km, voice, frontend, text)
            if inputs[0].shape[1] > max_phonemes:
                raise ValueError("Validation text exceeds configured phoneme bound")
            _, _, reference_duration = K.Predict(km).eval()(*inputs)
            d, t_en, duration = pred.execute(list(inputs))
            frames = int(duration.sum())
            if not bool((duration >= 1).all()) or frames > max_frames:
                raise RuntimeError("Exported predictor returned invalid durations")
            aln = K.alignment(duration)
            voc_inputs = [d, t_en, aln, inputs[1], *noise(frames, index + 123)]
            expected = K.Vocode(km).eval()(*voc_inputs).reshape(-1)
            output = voc.execute(voc_inputs)[0].reshape(-1).clone()
            if output.numel() != frames * K.SAMPLES_PER_FRAME or not bool(torch.isfinite(output).all()):
                raise RuntimeError("Exported vocoder returned invalid waveform")
            rms = float(output.square().mean().sqrt())
            if rms < 1e-6 or float(output.abs().max()) > 10:
                raise RuntimeError("Exported waveform is silent or unstable")
            error = float((output - expected).norm() / expected.norm().clamp_min(1e-12))
            equal = bool(torch.equal(duration, reference_duration))
            if precision == "fp32" and (not equal or error > .1):
                raise RuntimeError(f"FP32 conversion parity failed: durations={equal}, relative L2={error}")
            result = {"text": text, "phonemes": inputs[0].shape[1], "frames": frames,
                      "durationsEqualAdaptedEager": equal, "vocoderRelativeL2": error,
                      "rms": rms, "peak": float(output.abs().max()), "samples": output.numel()}
            print(f"validated {precision}: {result}", flush=True)
            results.append(result)
    return {"status": "passed", "cases": results,
            "scope": "FP32: adapted-eager conversion parity. INT8: technical checks and recorded error; human quality is not established."}


def export_variant(assets, output, precision, frontend, max_phonemes, max_frames):
    from torch.export import Dim, export
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import (
        XnnpackPartitioner, XnnpackDynamicallyQuantizedPartitioner)
    from executorch.backends.xnnpack.partition.config import ALL_PARTITIONER_CONFIGS
    from executorch.devtools.backend_debug import get_delegation_info
    from executorch.exir import EdgeCompileConfig, ExecutorchBackendConfig, to_edge_transform_and_lower

    print(f"Exporting {precision}…", flush=True)
    km = K.load(str(assets))
    voice = torch.load(assets / "voices/af_heart.pt", weights_only=True).float()
    info = {"scheme": "FP32" if precision == "fp32" else "W8A8 dynamic per-channel RTN (mixed)",
            "rolledLSTMs": K.roll_lstms(km), "bakedWeightNorms": quant.remove_weight_norm(km),
            "equivalentRewrites": K.fast_ops(km)}
    if precision == "int8":
        info["floatStyleProjections"] = quant.keep_style_float(km)
        info["convolutionsAs2D"] = quant.convs_as_2d(km)
    pred_input = prepare_input(km, voice, frontend, TRACE_TEXT)
    voc_input = vocoder_input(km, pred_input)
    N, F = Dim("phonemes", min=3, max=max_phonemes), Dim("frames", min=2, max=max_frames)
    pred_dyn = ({1: N}, None, None)
    voc_dyn = ({1: N}, {2: N}, {1: N, 2: F}, None, None, {2: K.SAMPLES_PER_FRAME * F})
    with torch.no_grad():
        if precision == "int8":
            pred_max, voc_max = maximum_inputs(km, pred_input[1], max_phonemes, max_frames)
            ep_pred, info["predictInt8WeightTensors"] = quant.qd8(K.Predict(km).eval(), pred_max, pred_dyn)
            ep_voc, info["vocodeInt8WeightTensors"] = quant.qd8(K.Vocode(km).eval(), voc_max, voc_dyn)
        else:
            ep_pred = export(K.Predict(km).eval(), pred_input, dynamic_shapes=pred_dyn, strict=False)
            ep_voc = export(K.Vocode(km).eval(), voc_input, dynamic_shapes=voc_dyn, strict=False)
    no_permute = [c for c in ALL_PARTITIONER_CONFIGS if c.__name__ != "PermuteConfig"]
    dq = [XnnpackDynamicallyQuantizedPartitioner()] if precision == "int8" else []
    edge = to_edge_transform_and_lower(
        {"predict": ep_pred, "vocode": ep_voc},
        partitioner={"predict": dq + [XnnpackPartitioner()],
                     "vocode": dq + [XnnpackPartitioner(configs=no_permute)]},
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
        constant_methods={"get_sample_rate": 24000, "get_samples_per_frame": 600,
                          "get_max_phonemes": max_phonemes, "get_max_frames": max_frames})
    delegation = {}
    for name in ("predict", "vocode"):
        graph = edge.exported_program(name).graph_module
        remaining = [str(node.target) for node in graph.graph.nodes
                     if node.op == "call_function" and "quantized_decomposed" in str(node.target)]
        if remaining:
            raise RuntimeError(f"Quantized operations left outside XNNPACK: {remaining}")
        di = get_delegation_info(graph)
        if di.num_delegated_nodes == 0:
            raise RuntimeError(f"No XNNPACK delegation in {name}")
        fallback = {str(op): row.non_delegated for op, row in di.delegation_by_operator.items() if row.non_delegated}
        delegation[name] = {"delegatedNodes": di.num_delegated_nodes,
                            "portableNodes": di.num_non_delegated_nodes,
                            "subgraphs": di.num_delegated_subgraphs, "portableOps": fallback,
                            "scope": "top-level graph; recurrent scan loop kernels remain FP32 portable"}
        print(f"{name}: {delegation[name]}", flush=True)
    program = edge.to_executorch(ExecutorchBackendConfig(extract_delegate_segments=True))
    folder = output / precision
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "kokoro.pte"
    with path.open("wb") as f:
        program.write_to_file(f)
    info["delegation"] = delegation
    info["remainingQuantizedOpsOutsideXNNPACK"] = []
    info["validation"] = validate_program(km, path, voice, frontend, precision, max_phonemes, max_frames)
    (folder / "metadata.json").write_text(json.dumps(info, indent=2) + "\n")
    return {"path": f"{precision}/kokoro.pte", "sha256": sha256(path), "bytes": path.stat().st_size,
            "quantization": info}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("../artifacts/et-source"))
    parser.add_argument("--output", type=Path, default=Path("../artifacts/VoiceLabET"))
    parser.add_argument("--precision", choices=["fp32", "int8", "both"], default="both")
    parser.add_argument("--max-phonemes", type=int, default=256)
    parser.add_argument("--max-frames", type=int, default=800)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if version("executorch") != ET_VERSION or torch.__version__.split("+")[0] != TORCH_VERSION:
        raise RuntimeError("Use the locked executorch environment and matching Apple runtime")
    if not 96 <= args.max_phonemes <= 512 or not args.max_phonemes <= args.max_frames <= 2400:
        parser.error("Require 96 <= max-phonemes <= 512 and max-phonemes <= max-frames <= 2400")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    source = json.loads((args.assets / "source.json").read_text())
    if source["revision"] != REVISION:
        raise ValueError("Source revision mismatch")
    for name, expected in source["sha256"].items():
        if sha256(args.assets / name) != expected:
            raise ValueError(f"Source SHA256 mismatch: {name}")
    args.output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.assets / "config.json", args.output / "config.json")
    shutil.copyfile(Path(__file__).parents[1] / "THIRD_PARTY/Kokoro-ExecuTorch-LICENSE", args.output / "LICENSE")
    (args.output / "NOTICE.md").write_text(
        "Kokoro-82M weights: hexgrad/Kokoro-82M, Apache-2.0.\n"
        "Export adaptation: lee-futo/Kokoro-82M-executorch, Apache-2.0.\n"
        "See source revisions and SHA256 in manifest.json and the project THIRD_PARTY/NOTICE.md.\n")
    voices = args.output / "voices"
    voices.mkdir(exist_ok=True)
    voice = torch.load(args.assets / "voices/af_heart.pt", weights_only=True).float().numpy()
    voice.astype("<f4").tofile(voices / "af_heart.bin")
    frontend = EnglishFrontend()
    manifest_path = args.output / "manifest.json"
    manifest = {"schemaVersion": 1, "runtime": "ExecuTorch", "runtimeVersion": ET_VERSION,
                "torchVersion": TORCH_VERSION, "backend": "XNNPACK CPU", "source": source,
                "sampleRate": 24000, "samplesPerFrame": 600, "maxPhonemes": args.max_phonemes,
                "maxFrames": args.max_frames, "styleDim": 256, "styleRows": 510,
                "voice": "af_heart", "variants": {},
                "files": {name: sha256(args.output / name) for name in ("config.json", "voices/af_heart.bin")}}
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        for key in ("source", "maxPhonemes", "maxFrames", "runtimeVersion"):
            if old[key] != manifest[key]:
                raise ValueError("Output contains incompatible artifacts; choose a new directory")
        manifest["variants"] = old["variants"]
    for precision in (["fp32", "int8"] if args.precision == "both" else [args.precision]):
        manifest["variants"].pop(precision, None)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        manifest["variants"][precision] = export_variant(args.assets, args.output, precision, frontend,
                                                       args.max_phonemes, args.max_frames)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        gc.collect()
    print(f"Verified bundle: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
