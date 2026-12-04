import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("mlx_report", Path(__file__).parents[1] / "scripts/summarize_mlx.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def sample_report(tmp_path, measurements):
    report = {"schemaVersion": 1, "sessionID": "s1", "platform": "macOS", "hardware": "arm64",
              "buildConfiguration": "Release", "measurements": measurements}
    file = tmp_path / "results.json"
    file.write_text(json.dumps(report))
    return file


def row(identifier, **extra):
    return {"id": identifier, "synthesisSeconds": 1.0, "audioSeconds": 4.0,
            "warmup": False, "firstSynthesisAfterLoad": False, "peakMLXActiveBytes": 1048576,
            "model": {"repository": "mlx-community/Kokoro-82M-bf16", "revision": "abc"}, **extra}


def test_mlx_report_excludes_warmup_first_and_duplicate_exports(tmp_path):
    file = sample_report(tmp_path, [row("warm", warmup=True), row("first", firstSynthesisAfterLoad=True), row("measured")])
    groups, cold = module.summarize([file, file])
    assert sum(map(len, groups.values())) == 1
    assert len(cold) == 1
    assert "0.250" in module.build_report([file])


def test_mlx_report_rejects_broken_audio_duration(tmp_path):
    file = sample_report(tmp_path, [row("broken", audioSeconds=0)])
    with pytest.raises(ValueError, match="duration"):
        module.summarize([file])


def test_custom_prompt_does_not_distort_fixed_batch_statistics(tmp_path):
    file = sample_report(tmp_path, [row("batch", promptID="short"),
                                   row("custom", promptID="custom", synthesisSeconds=100)])
    groups, _ = module.summarize([file])
    assert sum(map(len, groups.values())) == 1
    groups, _ = module.summarize([file], include_custom=True)
    assert sum(map(len, groups.values())) == 2


def test_prompt_comparison_handles_unequal_repeats_and_rejects_changed_text():
    settings = dict(promptID="short", text="Hello!", voice="af_heart", speed=1, seed=42)
    reference = [row("a", synthesisSeconds=1, **settings), row("b", synthesisSeconds=3, **settings)]
    candidate = [row("c", synthesisSeconds=1, **settings)]
    comparison = module.compare_prompts(reference, candidate)[0]
    assert comparison["referenceN"] == 2
    assert comparison["candidateN"] == 1
    assert comparison["referenceSeconds"] == 2
    assert comparison["candidateSeconds"] == 1
    candidate[0]["text"] = "Different input"
    with pytest.raises(ValueError, match="identical prompts"):
        module.compare_prompts(reference, candidate)


def test_schema2_separates_executorch_precisions_without_mlx_memory(tmp_path):
    rows = [row("fp32", peakMLXActiveBytes=None), row("int8", peakMLXActiveBytes=None)]
    for precision, item in zip(["FP32", "INT8"], rows):
        item["model"] = {"repository": "hexgrad/Kokoro-82M", "revision": "abc",
                         "runtime": "ExecuTorch", "backend": "XNNPACK CPU", "checkpointLabel": precision}
    file = sample_report(tmp_path, rows)
    report = json.loads(file.read_text()); report["schemaVersion"] = 2
    file.write_text(json.dumps(report))
    groups, _ = module.summarize([file])
    assert len(groups) == 2
    text = module.build_report([file])
    assert "FP32" in text and "INT8" in text and "—" in text


def test_different_exported_programs_are_not_merged(tmp_path):
    rows = [row("a"), row("b")]
    for digest, item in zip(["a" * 64, "b" * 64], rows):
        item["model"]["artifactSHA256"] = digest
    file = sample_report(tmp_path, rows)
    groups, _ = module.summarize([file])
    assert len(groups) == 2
