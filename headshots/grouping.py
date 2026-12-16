"""Assigning faces to people. Only the isolated case so far: one person per file.
Tracklets, embeddings, and clustering for shared-frame files come in step 4."""

from collections.abc import Iterable

import numpy as np

from .landmarks import iou
from .tracks import FaceRecord, FaceTrack, FrameRecord


def isolated_track(
    frames: Iterable[FrameRecord], blendshape_names: list[str], frame_size: tuple[int, int]
) -> FaceTrack:
    """The one person in an isolated file. Detections without landmarks (mostly
    raised hands) are ignored. Where a frame has several measured faces, keep the
    one closest to the track's usual position and size."""
    per_frame = [faces for f in frames if (faces := [r for r in f.faces if r.landmarks])]
    alone = [faces[0] for faces in per_frame if len(faces) == 1]
    reference = alone or [r for faces in per_frame for r in faces]
    usual = np.median([_place(r) for r in reference], axis=0) if reference else None

    records, covered = [], []
    for faces in per_frame:
        best = min(faces, key=lambda r: _distance(r, usual)) if len(faces) > 1 else faces[0]
        records.append(best)
        covered.append(any(iou(best.box, r.box) > 0 for r in faces if r is not best))
    return FaceTrack.build(records, covered, blendshape_names, frame_size)


def _place(r: FaceRecord) -> tuple[float, float, float]:
    x0, y0, x1, y1 = r.box
    return (x0 + x1) / 2, (y0 + y1) / 2, y1 - y0


def _distance(r: FaceRecord, usual: np.ndarray) -> float:
    """In face heights: how far the center moved plus how much the size differs."""
    x, y, h = _place(r)
    ux, uy, uh = usual
    return float((np.hypot(x - ux, y - uy) + abs(h - uh)) / uh)
