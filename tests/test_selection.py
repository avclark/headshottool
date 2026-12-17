import numpy as np
import pytest

from headshots.selection import diversify, pick_final


@pytest.fixture
def variety(cfg):
    cfg.variety.clusters, cfg.variety.always_top, cfg.variety.max_group_share = 3, 2, 0.5
    return cfg.variety


@pytest.fixture
def moments():
    """30 moments 10 s apart: 20 grins that all beat 5 frowns, which beat 5 blanks."""
    shapes = np.repeat(np.eye(3), [20, 5, 5], axis=0)
    return np.arange(30) * 10.0, np.linspace(1, 0.1, 30), shapes


def test_candidates_are_the_best_few_then_one_group_after_another(moments, variety):
    chosen = diversify(*moments, 8, 5.0, variety)
    assert chosen[:2] == [0, 1]
    assert chosen[2:] == [20, 25, 21, 26, 2, 22]


def test_final_picks_are_in_score_order_with_a_cap_per_group(moments, variety):
    assert pick_final(*moments, 8, 5.0, variety) == [0, 1, 2, 3, 20, 21, 22, 23]


def test_cap_never_costs_places(moments, variety):
    t, scores, shapes = moments
    picks = pick_final(t[:22], scores[:22], shapes[:22], 10, 5.0, variety)
    assert len(picks) == 10
    assert {20, 21} <= set(picks)


@pytest.mark.parametrize("select", [diversify, pick_final])
def test_time_gap_holds_and_fewer_are_returned_when_it_must(moments, variety, select):
    _, scores, shapes = moments
    t = np.arange(30) * 2.0  # 58 seconds in all
    chosen = select(t, scores, shapes, 15, 5.0, variety)
    assert np.diff(np.sort(t[chosen])).min() >= 5
    assert 0 < len(chosen) < 15


def test_one_moment_or_identical_faces(variety):
    assert pick_final(np.zeros(1), np.ones(1), np.ones((1, 4)), 15, 5.0, variety) == [0]
    t = np.arange(4) * 10.0
    assert len(diversify(t, np.ones(4), np.ones((4, 4)), 3, 5.0, variety)) == 3
