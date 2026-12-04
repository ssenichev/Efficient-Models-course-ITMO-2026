import json
from pathlib import Path

from efficient_tts.cli import read_corpus


def test_calibration_is_disjoint_from_evaluation():
    path = Path(__file__).parents[1] / "data/prompts.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len({row["id"] for row in rows}) == len(rows) == 52
    assert len(read_corpus(path, "smoke")) == 4
    calibration = {row["text"] for row in read_corpus(path, "calibration")}
    evaluation = {row["text"] for row in read_corpus(path, "evaluation")}
    assert len(calibration) == len(evaluation) == 24
    assert calibration.isdisjoint(evaluation)
