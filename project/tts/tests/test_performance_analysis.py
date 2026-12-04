import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("perf_analysis", ROOT / "scripts/analyze_performance.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def sample(identifier, latency=1, audio=4):
    return {"promptID": identifier, "text": "Test phrase " + identifier, "voice": "af_heart",
            "speed": 1, "seed": 42, "synthesisSeconds": latency, "audioSeconds": audio}


def test_linear_percentile_is_not_maximum_or_mean():
    assert module.percentile(list(range(1, 101)), .99) == pytest.approx(99.01)
    assert module.percentile([1, 2, 3, 100], .5) == 2.5


def test_paired_speedup_normalizes_audio_and_keeps_prompts_paired():
    reference = [sample("a"), sample("a"), sample("b")]
    candidate = [sample("a", audio=8), sample("b", audio=8), sample("b", audio=8)]
    result = module.paired(reference, candidate)
    assert result["medianSpeedup"] == 2
    assert result["corpusBootstrap95"] == [2, 2]
    candidate[0]["text"] = "Different input"
    with pytest.raises(ValueError, match="same text"):
        module.paired(reference, candidate)


def test_performance_corpus_has_equal_unique_length_groups():
    corpus = json.loads((ROOT / "data/performance_prompts.json").read_text())
    assert len(corpus) == len({p["id"] for p in corpus}) == len({p["text"] for p in corpus}) == 90
    assert all(len(p["text"]) <= 500 for p in corpus)
    for group in ["short", "medium", "long"]:
        assert len([p for p in corpus if p["bucket"] == group]) == 30
