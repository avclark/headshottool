"""Everything score selection does between the analysis records and the images, on a
made-up 20-minute video, so its picks can be compared between two versions of the code.

tests/data/score_picks.json holds the picks of the tag baseline-v1. It was written by
running this file against a checkout of that tag:

    git worktree add /tmp/baseline baseline-v1
    PYTHONPATH=/tmp/baseline python tests/score_picks.py

Never write it from newer code: the comparison would prove nothing.
"""

import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from make_records import NAMES

from headshots import cli
from headshots.config import load_config
from headshots.landmarks import Landmarks
from headshots.tracks import FaceRecord, FrameRecord

SAVED = Path(__file__).parent / "data" / "score_picks.json"
COUNTS = (15, 24)
SECONDS = 20 * 60


def record(t: float) -> FrameRecord:
    """The face at any moment, so that the sampled pass and the full-rate windows see
    the same video. Sums of slow waves, with a blink every few seconds."""
    shapes = {}
    for k, name in enumerate(NAMES):
        period = 7 + (k * 37 % 41)
        shapes[name] = max(0.0, 0.5 * np.sin(2 * np.pi * t / period + k) * np.sin(t / (90 + k)) - 0.1)
    talking = (t % 45) < 25
    shapes["jawOpen"] = 0.25 + 0.25 * np.sin(9 * t) if talking else 0.02
    for side in ("Left", "Right"):
        shapes[f"eyeBlink{side}"] = 0.7 if t % 4.3 < 0.25 else 0.2 + 0.03 * np.sin(t)
        # Enough grins to fill every place, so the limit per group has work to do.
        grin = t % 40 < 5
        shapes[f"mouthSmile{side}"] = 0.95 if grin else min(1.0, shapes[f"mouthSmile{side}"] + 0.1)
        shapes[f"mouthUpperUp{side}"] = 0.5 + 0.05 * np.sin(t) if grin else 0.01
    yaw, pitch = 22 * np.sin(t / 31) + 12 * np.sin(t / 7), 12 * np.sin(t / 53)
    sharp = 200 + 60 * np.sin(t * 3.1) + 70 * np.sin(t / 17)
    x, y = 800 + 40 * np.sin(t / 23), 300 + 20 * np.cos(t / 29)
    size = 1 + 0.1 * np.sin(t / 200)
    measured = Landmarks(yaw, pitch, 5 * np.sin(t / 11), [round(float(shapes[n]), 4) for n in NAMES])
    return FrameRecord(t, [FaceRecord(t, (x, y, x + 350 * size, y + 480 * size), 0.9, sharp, measured)])


def score_picks(count: int) -> list[dict]:
    cfg = load_config()
    cfg.run.count, cfg.run.candidates = count, max(48, count)
    cfg.run.selection = "score"  # a field the baseline does not have, and ignores
    analysis = SimpleNamespace(
        frames=lambda: (record(k / 3) for k in range(SECONDS * 3)),
        meta=SimpleNamespace(blendshape_names=NAMES),
    )
    info = SimpleNamespace(width=1920, height=1080)
    written = []

    def windows(moments, *_):
        for t, box in moments:
            yield t, box, [record(t + k / 24) for k in range(-14, 15)]

    with (
        patch("headshots.refine.measure_windows", windows),
        patch("headshots.output.write_picks", lambda *args: written.extend(args[4])),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        cli.pick_headshots(Path("made_up.mp4"), info, "", cfg, analysis, None, False, True, None)
    return [{"t": p.t, "final": p.final, "parts": p.parts} for p in written]


if __name__ == "__main__":
    print(f"headshots from {Path(cli.__file__).parent}")
    SAVED.write_text(json.dumps({str(n): score_picks(n) for n in COUNTS}, indent=1) + "\n")
