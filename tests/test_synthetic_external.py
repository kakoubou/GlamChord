"""Run with: uv run pytest -m external tests/test_synthetic_external.py  (needs GPU, MuseScore, and envs)."""
import pytest

from synthetic import CASES, run_case

pytestmark = pytest.mark.external
NOTE_F1_MIN = 0.9
BAR_LINE_TOLERANCE = 0.05


@pytest.mark.parametrize("name", list(CASES))
def test_case(name):
    result = run_case(name)
    assert result["note_f1"]["f1"] >= NOTE_F1_MIN, result
    assert result["worst_bar_line_error"] <= BAR_LINE_TOLERANCE, result
    assert result["meters"][:result["true_bars"]] == result["true_meters"], result
    assert dict(result["key_changes"]) == CASES[name]["key_changes"], result
