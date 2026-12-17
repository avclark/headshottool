"""Refinement on made-up windows: the frames around one moment, 24 per second."""

import json

import numpy as np
import pytest

from headshots.landmarks import Landmarks
from headshots.output import _remove_earlier, head_and_shoulders
from headshots.quality import reject
from headshots.refine import best_frame, sharp_enough
from headshots.scoring import score
from headshots.tracks import FaceRecord, FrameRecord, WindowCache

PEAK, BOX = 40.0, (800.0, 300.0, 1150.0, 780.0)


@pytest.fixture
def refine(track, cfg):
    rejection = reject(track, cfg.rejection, cfg.rejection.max_yaw)
    scores = score(track, rejection.keep, cfg.scoring)
    return lambda frames: best_frame(PEAK, BOX, frames, track, rejection, scores, cfg)


@pytest.fixture
def window(track):
    """Resting face throughout; change one frame to make it stand out."""
    names = track.blendshape_names

    def shapes(**values):
        bs = np.median(track.blendshapes, axis=0)
        for name, v in values.items():
            for n in (name, f"{name}Left", f"{name}Right"):
                if n in names:
                    bs[names.index(n)] = v
        return [float(x) for x in bs]

    def build(changes):
        frames = []
        for k in range(-14, 15):
            special = dict(changes.get(k, {}))
            sharp = special.pop("sharp", 100.0)
            yaw = special.pop("yaw", 0.0)
            t = PEAK + k / 24
            frames.append(FrameRecord(t, [FaceRecord(t, BOX, 0.9, sharp, Landmarks(yaw, 0, 0, shapes(**special)))]))
        return frames

    return build


SMILE = {"mouthSmile": 0.9, "mouthUpperUp": 0.6}


def test_finds_the_best_expression(refine, window):
    assert refine(window({5: SMILE})).t == pytest.approx(PEAK + 5 / 24)


def test_prefers_the_sharper_of_two_equal_frames(refine, window):
    found = refine(window({3: SMILE, 6: SMILE | {"sharp": 140.0}}))
    assert found.t == pytest.approx(PEAK + 6 / 24)


def test_motion_blurred_frame_loses(refine, window):
    found = refine(window({3: SMILE | {"mouthSmile": 0.8}, 6: SMILE | {"sharp": 30.0}}))
    assert found.t == pytest.approx(PEAK + 3 / 24)


def test_frames_next_to_a_blink_are_out_even_with_eyes_open(refine, window):
    """The smile at frame 5 passes on its own, but the eyes are shut at frame 7."""
    frames = {5: SMILE, 7: {"eyeBlink": 0.7}, -6: SMILE | {"mouthSmile": 0.8}}
    assert refine(window(frames)).t == pytest.approx(PEAK - 6 / 24)


def test_blink_just_outside_the_window_still_counts(refine, window):
    frames = {12: SMILE, 14: {"eyeBlink": 0.7}, 0: SMILE | {"mouthSmile": 0.8}}
    assert refine(window(frames)).t == pytest.approx(PEAK)


def test_frames_beyond_the_window_are_not_picked(refine, window):
    found = refine(window({14: SMILE}))
    assert abs(found.t - PEAK) <= 0.5 + 1e-3


def test_other_rules_apply_at_full_rate(refine, window):
    found = refine(window({5: SMILE | {"yaw": 60.0}, -5: SMILE | {"mouthSmile": 0.8}}))
    assert found.t == pytest.approx(PEAK - 5 / 24)


def test_no_usable_frame(refine, window):
    assert refine(window({k: {"eyeBlink": 0.8} for k in range(-14, 15, 3)})) is None
    assert refine([FrameRecord(PEAK, [])]) is None


def test_soft_candidate_is_dropped(refine, window, cfg):
    soft, *sharp = [refine(window({0: SMILE})) for _ in range(5)]
    soft.frame.sharpness[:] = 100 * cfg.rejection.min_sharpness_ratio - 1
    assert sharp_enough([soft, *sharp], cfg.rejection.min_sharpness_ratio) == sharp


def test_window_cache_survives_a_killed_run(tmp_path, window):
    path = tmp_path / "windows.jsonl"
    frames = window({5: SMILE})
    WindowCache(path).put(PEAK, frames)
    with path.open("ab") as f:
        f.write(b'{"moment": 50.0, "fra')
    cache = WindowCache(path)
    assert [f.t for f in cache.get(PEAK)] == pytest.approx([f.t for f in frames], abs=1e-6)
    assert cache.get(50.0) is None
    cache.put(50.0, frames)
    assert WindowCache(path).get(50.0) is not None


def test_crop_is_padded_and_clamped():
    frame = np.zeros((1000, 1000, 3), np.uint8)
    assert head_and_shoulders(frame, (400, 400, 500, 600), 0.6).shape == (440, 220, 3)
    assert head_and_shoulders(frame, (0, 900, 100, 1000), 0.6).shape == (160, 160, 3)


def test_only_files_from_the_last_run_are_removed(tmp_path):
    for name in ("01_a.png", "01_a_crop.png", "mine.png"):
        (tmp_path / name).touch()
    files = {"frame": "01_a.png", "crop": "01_a_crop.png"}
    (tmp_path / "picks.json").write_text(json.dumps({"picks": [{"files": files}]}))
    _remove_earlier(tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ["mine.png"]
