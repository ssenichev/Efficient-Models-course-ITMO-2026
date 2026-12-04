import pytest

from efficient_tts.metrics import paired_speedup, percentile, summarize


def test_rtf_is_weighted_by_audio_duration_in_aggregate():
    rows = [{"wall_s": 1, "audio_s": 1, "ttfa_s": 1},
            {"wall_s": 1, "audio_s": 9, "ttfa_s": 1}]
    assert summarize(rows)["rtf_aggregate"] == pytest.approx(0.2)
    assert summarize(rows)["rtf_p50"] == pytest.approx(5 / 9)


def test_bootstrap_resamples_utterances_and_requires_pairs():
    baseline = [{"utterance_id": "a", "wall_s": 4}, {"utterance_id": "a", "wall_s": 4},
                {"utterance_id": "b", "wall_s": 8}]
    candidate = [{"utterance_id": "a", "wall_s": 2}, {"utterance_id": "b", "wall_s": 4}]
    result = paired_speedup(baseline, candidate, samples=100)
    assert result["n_utterances"] == 2
    assert result["mean_utterance_speedup"] == result["ci95_low"] == result["ci95_high"] == 2
    with pytest.raises(ValueError, match="identical"):
        paired_speedup(baseline, candidate[:1])


def test_invalid_measurements_are_rejected():
    with pytest.raises(ValueError):
        summarize([{"wall_s": 1, "audio_s": 0, "ttfa_s": 1}])
    with pytest.raises(ValueError):
        percentile([float("nan")], 0.5)
