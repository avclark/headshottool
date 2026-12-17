"""Score selection is frozen: the same picks as the tag baseline-v1."""

import json

import pytest
from score_picks import COUNTS, SAVED, score_picks


@pytest.mark.parametrize("count", COUNTS)
def test_same_picks_as_baseline_v1(count):
    expected = json.loads(SAVED.read_text())[str(count)]
    picks = score_picks(count)
    assert len(expected) == count
    assert [p["t"] for p in picks] == [p["t"] for p in expected]
    for pick, before in zip(picks, expected, strict=True):
        assert pick["final"] == pytest.approx(before["final"], abs=1e-12)
        assert pick["parts"] == pytest.approx(before["parts"], abs=1e-12)
