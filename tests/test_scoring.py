import numpy as np
import pytest

from headshots.scoring import feature, score, speech_penalty
from headshots.selection import find_peaks, smooth, usable_curve


@pytest.fixture
def resting(clean):
    """A person at rest: smile wavers around 0.3, everything else is still."""
    clean.blendshapes[:] = 0.1
    smile = 0.3 + 0.1 * np.sin(np.arange(len(clean)))
    for side in ("Left", "Right"):
        clean.shape(f"mouthSmile{side}")[:] = smile
    return clean


def everything(track):
    return np.ones(len(track), bool)


def test_baseline_is_the_median_of_kept_records(track, cfg):
    keep = np.arange(len(track)) % 2 == 0
    scores = score(track, keep, cfg.scoring)
    assert scores.baseline == pytest.approx(np.median(track.blendshapes[keep], axis=0))


def test_rejected_records_do_not_move_the_baseline(resting, cfg):
    keep = everything(resting)
    keep[:50] = False
    before = score(resting, keep, cfg.scoring).baseline
    resting.blendshapes[:50] = 1.0
    assert (score(resting, keep, cfg.scoring).baseline == before).all()


def test_spread_is_floored(resting, cfg):
    scores = score(resting, everything(resting), cfg.scoring)
    assert scores.spread.min() == cfg.scoring.min_spread
    smile = resting.blendshape_names.index("mouthSmileLeft")
    q1, q3 = np.percentile(resting.shape("mouthSmileLeft"), [25, 75])
    assert scores.spread[smile] == pytest.approx(q3 - q1)


def test_departure_from_neutral_scores_higher_and_less_than_neutral_scores_zero(resting, cfg):
    resting.shape("mouthSmileLeft")[10] = resting.shape("mouthSmileRight")[10] = 0.9
    resting.shape("mouthSmileLeft")[20] = resting.shape("mouthSmileRight")[20] = 0.0
    scores = score(resting, everything(resting), cfg.scoring)
    assert scores.expressiveness.argmax() == 10
    assert scores.expressiveness[20] == 0


def test_score_is_relative_to_the_persons_own_neutral(resting, cfg):
    """Someone who always looks like they smile gains nothing from it."""
    before = score(resting, everything(resting), cfg.scoring).expressiveness
    for side in ("Left", "Right"):
        resting.shape(f"mouthSmile{side}")[:] += 0.4
    after = score(resting, everything(resting), cfg.scoring).expressiveness
    assert after == pytest.approx(before)


def test_blink_and_gaze_do_not_count(resting, cfg):
    before = score(resting, everything(resting), cfg.scoring).expressiveness
    for name in resting.blendshape_names:
        if name.startswith(("eyeBlink", "eyeLook")):
            resting.shape(name)[:] = np.linspace(0, 1, len(resting))
    assert score(resting, everything(resting), cfg.scoring).expressiveness == pytest.approx(before)


def test_dead_channel_is_excluded_per_track(resting, cfg):
    keep, limit = everything(resting), cfg.scoring.min_live_range
    wave = np.linspace(-0.5, 0.5, len(resting))
    resting.shape("eyeWideLeft")[:] = 0.1 + wave * limit  # 5th to 95th: 0.9 of the limit
    resting.shape("eyeWideRight")[:] = 0.1 + wave * limit * 2
    scores = score(resting, keep, cfg.scoring)
    assert "eyeWideLeft" in scores.excluded
    assert "eyeWideRight" not in scores.excluded
    assert (scores.contributions[:, resting.blendshape_names.index("eyeWideLeft")] == 0).all()


def test_cheek_squint_is_dead_in_real_records(track, cfg):
    excluded = score(track, everything(track), cfg.scoring).excluded
    assert {"cheekSquintLeft", "cheekSquintRight", "eyeWideLeft"} <= set(excluded)
    assert "mouthSmileLeft" not in excluded


def test_left_and_right_share_one_weight():
    assert feature("mouthSmileLeft") == feature("mouthSmileRight") == "mouthSmile"
    assert feature("jawLeft") == "jawLeft"  # a direction, not a side
    assert feature("browInnerUp") == "browInnerUp"


def test_speech_penalty(resting, cfg):
    s = cfg.scoring
    resting.shape("mouthFunnel")[:] = resting.shape("mouthPucker")[:] = 0
    resting.shape("mouthPucker")[5] = s.shape_full
    resting.shape("jawOpen")[:] = 0
    resting.shape("jawOpen")[50] = 1  # opens and shuts
    resting.shape("jawOpen")[100:] = 1  # opens and stays open
    penalty = speech_penalty(resting, s)
    assert penalty[5] == pytest.approx(s.shape_penalty)
    assert penalty[50] == pytest.approx(s.jaw_penalty)
    assert penalty[50] > 0 and penalty[110] == 0


def test_final_score_is_nan_only_for_rejected_records(track, cfg):
    keep = np.arange(len(track)) % 3 > 0
    final = score(track, keep, cfg.scoring).final
    assert (np.isnan(final) == ~keep).all()
    assert final[keep].min() >= 0 and final[keep].max() <= 1


def test_smoothing_counts_rejected_neighbours():
    t = np.arange(5) / 3
    keep = np.array([1, 0, 1, 0, 1], bool)
    curve = usable_curve(t, np.array([0, 0, 9.0, 0, 0]), keep, 1.0)
    assert curve[2] == pytest.approx(3)
    assert (np.isnan(curve) == ~keep).all()


def test_smoothing_window_is_in_seconds_not_samples():
    t = np.array([0, 1 / 3, 2 / 3, 5.0])
    assert smooth(t, np.array([0, 3.0, 6, 9]), 1.0) == pytest.approx([1.5, 3, 4.5, 9])


def test_peaks_keep_their_distance():
    t = np.arange(60) / 3
    curve = np.zeros(60)
    curve[[10, 20, 40]] = 5, 4, 3  # 3.3 s and 6.7 s apart
    peaks = [i for i in find_peaks(t, curve, 5.0) if curve[i] > 0]
    assert peaks == [10, 40]
