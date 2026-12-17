import numpy as np
import pytest

from headshots.quality import find_blink_limit, reject, reject_with_relaxation


def failing(track, cfg, yaw=None):
    result = reject(track, cfg.rejection, yaw or cfg.rejection.max_yaw)
    return {name: list(np.flatnonzero(mask)) for name, mask in result.reasons.items() if mask.any()}


def test_clean_track_is_kept_whole(clean, cfg):
    assert failing(clean, cfg) == {}
    assert reject(clean, cfg.rejection, 30).keep.all()


@pytest.mark.parametrize("side", ["Left", "Right"])
def test_blink_in_either_eye(clean, cfg, side):
    limit = 0.2 + cfg.rejection.blink_margin  # at rest the eyes read 0.2
    clean.shape(f"eyeBlink{side}")[[3, 4]] = limit + 0.01, limit - 0.01
    assert failing(clean, cfg) == {"blink": [3]}


def test_blink_limit_follows_the_resting_level_up_to_the_ceiling(clean, cfg):
    cfg.rejection.blink_margin, cfg.rejection.blink_ceiling = 0.1, 0.4
    for resting, limit in ((0.1, 0.2), (0.25, 0.35), (0.35, 0.4)):
        for side in ("Left", "Right"):
            clean.shape(f"eyeBlink{side}")[:] = resting
        clean.shape("eyeBlinkLeft")[:20] = 0.9  # blinks do not move it
        assert find_blink_limit(clean, cfg.rejection) == pytest.approx(limit)


def test_head_turned_either_way(clean, cfg):
    clean.yaw[[1, 2, 3]] = 31, -31, 30
    clean.pitch[[5, 6, 7]] = 21, -21, 20
    assert failing(clean, cfg, yaw=30) == {"yaw": [1, 2], "pitch": [5, 6]}


def test_face_too_small(clean, cfg):
    clean.box[2] = (800, 300, 1000, 300 + cfg.rejection.min_face_px - 1)
    assert failing(clean, cfg) == {"too small": [2]}


@pytest.mark.parametrize("box", [(0, 300, 300, 700), (800, -5, 1100, 400),
                                 (1700, 300, 1920, 700), (800, 700, 1100, 1090)])  # fmt: skip
def test_cut_off_at_each_edge(clean, cfg, box):
    clean.box[4] = box
    assert failing(clean, cfg) == {"cut off": [4]}


def test_blur_is_relative_to_the_track(clean, cfg):
    ratio = cfg.rejection.min_sharpness_ratio
    clean.sharpness[[5, 6]] = 100 * ratio - 1, 100 * ratio + 1
    assert failing(clean, cfg) == {"blur": [5]}
    clean.sharpness *= 1000  # a sharper camera changes nothing
    assert failing(clean, cfg) == {"blur": [5]}


def test_evenly_sharp_track_loses_nothing_to_blur(clean, cfg):
    clean.sharpness[:] = np.linspace(90, 110, len(clean))
    assert failing(clean, cfg) == {}


def test_only_counts_records_no_other_rule_rejects(clean, cfg):
    clean.yaw[[1, 2]] = 80
    clean.pitch[[2, 3]] = 80
    result = reject(clean, cfg.rejection, 30)
    assert (result.only("yaw"), result.only("pitch")) == (1, 1)
    assert (~result.keep).sum() == 3


def test_kept_records_are_within_the_thresholds(track, cfg):
    result = reject(track, cfg.rejection, cfg.rejection.max_yaw)
    assert 0 < result.keep.sum() < len(track)
    assert track.blink[result.keep].max() <= result.blink_limit
    assert np.abs(track.yaw[result.keep]).max() <= cfg.rejection.max_yaw
    assert np.abs(track.pitch[result.keep]).max() <= cfg.rejection.max_pitch


# Relaxation. count 15 and relax_below 4 need 60 survivors.


def turned(track, usable, yaw):
    """usable frames at 0 degrees, the rest at yaw."""
    track.yaw[:] = yaw
    track.yaw[:usable] = 0
    return track


def test_no_relaxation_when_enough_survive(clean, cfg):
    result = reject_with_relaxation(turned(clean, 60, 33), cfg.rejection, 15)
    assert result.yaw_limit == 30
    assert result.keep.sum() == 60


def test_relaxes_only_as_far_as_needed(clean, cfg):
    result = reject_with_relaxation(turned(clean, 59, -38), cfg.rejection, 15)
    assert result.yaw_limit == 40
    assert result.keep.all()


def test_relaxation_stops_at_the_cap(clean, cfg):
    result = reject_with_relaxation(turned(clean, 10, 50), cfg.rejection, 15)
    assert result.yaw_limit == 45
    assert result.keep.sum() == 10


def test_relaxation_leaves_other_rules_alone(clean, cfg):
    clean.pitch[:] = 25
    result = reject_with_relaxation(clean, cfg.rejection, 15)
    assert result.yaw_limit == 45
    assert not result.keep.any()


# Choosing the person in an isolated file.


def test_detections_without_landmarks_are_ignored(frames, build):
    unmeasured = sum(f.landmarks is None for frame in frames for f in frame.faces)
    with_face = sum(any(f.landmarks for f in frame.faces) for frame in frames)
    assert unmeasured > 0  # the excerpt has some
    track = build(frames)
    assert len(track) == with_face
    assert not track.covered.any()


def test_extra_face_loses_to_the_usual_position_and_size(frames, build):
    before = build(frames)
    target = next(f for f in frames if len(f.faces) == 1 and f.faces[0].landmarks)
    real = target.faces[0]
    stray = type(real)(real.t, (10, 10, 110, 160), 0.99, 999.0, real.landmarks)
    target.faces.insert(0, stray)
    after = build(frames)
    assert (after.box == before.box).all()
    assert not after.covered.any()


def test_overlapping_measured_face_marks_the_record_covered(frames, build, cfg):
    target = next(f for f in frames if len(f.faces) == 1 and f.faces[0].landmarks)
    real = target.faces[0]
    _, y0, x1, _ = real.box
    target.faces.append(type(real)(real.t, (x1 - 20, y0, x1 + 200, y0 + 150), 0.9, 1.0, real.landmarks))
    track = build(frames)
    assert list(track.t[track.covered]) == [real.t]
    assert reject(track, cfg.rejection, 30).reasons["covered"].sum() == 1
