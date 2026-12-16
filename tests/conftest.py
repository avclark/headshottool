"""Tests run on tests/data/records.jsonl: 80 seconds of made-up analysis records
written by make_records.py. No video is read."""

import copy
import json
from pathlib import Path

import pytest

from headshots.config import load_config
from headshots.grouping import isolated_track
from headshots.tracks import FrameRecord

DATA = Path(__file__).parent / "data"
META = json.loads((DATA / "meta.json").read_text())


@pytest.fixture(scope="session")
def _frames():
    return [FrameRecord.from_line(line) for line in (DATA / "records.jsonl").open()]


@pytest.fixture
def frames(_frames):
    return copy.deepcopy(_frames)


@pytest.fixture
def build():
    return lambda frames: isolated_track(frames, META["blendshape_names"], tuple(META["frame_size"]))


@pytest.fixture
def track(frames, build):
    return build(frames)


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def clean(track, cfg):
    """The same track with every rule satisfied, so a test can break one at a time."""
    r = cfg.rejection
    for side in ("Left", "Right"):
        track.shape(f"eyeBlink{side}")[:] = r.max_blink / 2
    track.yaw[:] = 0
    track.pitch[:] = 0
    track.sharpness[:] = 100
    track.box[:] = (800, 300, 1100, 300 + 2 * r.min_face_px)
    track.covered[:] = False
    return track
