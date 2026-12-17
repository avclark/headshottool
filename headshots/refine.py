"""Stage 7: around each candidate moment, look at every frame at full resolution and
keep the best one. The sampled pass sees three frames a second, which is enough to
find the moment but not to see a blink begin or end."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np

from .config import Config
from .decode import stream_window
from .grouping import closest_face
from .landmarks import Box, FaceAnalyzer, iou
from .looks import Looks
from .probe import VideoInfo
from .quality import Rejection, reject, sharpness
from .scoring import Scores, combine, frontality, talking_penalty, within
from .tracks import FaceRecord, FaceTrack, FrameRecord, WindowCache


@dataclass
class Candidate:
    """The best frame of one moment. Parts are the inputs of the final score."""

    peak_t: float
    frame: FaceTrack  # of length 1
    contributions: np.ndarray
    expressiveness: float
    frontality: float
    parts: dict[str, float]
    final: float = 0.0
    look: Looks | None = None

    @property
    def t(self) -> float:
        return float(self.frame.t[0])


def measure_windows(
    moments: Iterable[tuple[float, Box]],
    info: VideoInfo,
    cfg: Config,
    decoder: str,
    analyzer: FaceAnalyzer,
    cache: WindowCache,
) -> Iterator[tuple[float, Box, list[FrameRecord]]]:
    """Every frame around each moment, from the cache where it is there."""
    # The guard is decoded too, so a blink just outside the window is seen.
    reach = cfg.refine.window_s + cfg.refine.blink_guard_s
    for t, box in moments:
        frames = cache.get(t)
        if frames is None:
            window = stream_window(info, cfg.decode, decoder, max(0.0, t - reach), t + reach)
            frames = [_measure(when, rgb, box, cfg, analyzer) for when, rgb in window]
            cache.put(t, frames)
        yield t, box, frames


def _measure(t: float, rgb: np.ndarray, box: Box, cfg: Config, analyzer: FaceAnalyzer) -> FrameRecord:
    """Faces in the region around the person, in full-frame pixels."""
    x0, y0, x1, y1 = box
    margin = cfg.refine.region_margin
    dx, dy = (x1 - x0) * margin, (y1 - y0) * margin
    left, top = max(0, int(x0 - dx)), max(0, int(y0 - dy))
    region = np.ascontiguousarray(rgb[top : int(y1 + dy), left : int(x1 + dx)])
    faces = []
    for f in analyzer.faces(region):
        a, b, c, d = f.box
        place = (a + left, b + top, c + left, d + top)
        faces.append(FaceRecord(t, place, f.score, sharpness(region, f.box), f.landmarks))
    return FrameRecord(t, faces)


def usable_frames(
    peak_t: float,
    box: Box,
    frames: list[FrameRecord],
    track: FaceTrack,
    rejection: Rejection,
    cfg: Config,
) -> tuple[FaceTrack, np.ndarray] | None:
    """The person's face in every frame around a moment, and which of them pass the
    rejection rules. None if not one does."""
    records, covered = [], []
    for frame in frames:
        if faces := [f for f in frame.faces if f.landmarks]:
            mine = closest_face(faces, box)
            records.append(mine)
            covered.append(any(iou(mine.box, f.box) > 0 for f in faces if f is not mine))
    if not records:
        return None
    window = FaceTrack.build(records, covered, track.blendshape_names, track.frame_size)
    # Blur is judged against the window itself: sharpness at full resolution is on
    # another scale than in the sampled pass, and what is left to catch is motion.
    usable = reject(window, cfg.rejection, rejection.yaw_limit, rejection.blink_limit).keep
    usable &= ~near_blink(window, rejection.blink_limit, cfg.refine.blink_guard_s)
    usable &= np.abs(window.t - peak_t) <= cfg.refine.window_s + 1e-3
    return (window, usable) if usable.any() else None


def best_frame(
    peak_t: float,
    box: Box,
    frames: list[FrameRecord],
    track: FaceTrack,
    rejection: Rejection,
    scores: Scores,
    cfg: Config,
) -> Candidate | None:
    """The frame with the best mix of expression and sharpness, or None if every
    one fails a rejection rule."""
    found = usable_frames(peak_t, box, frames, track, rejection, cfg)
    if found is None:
        return None
    window, usable = found
    contributions = scores.neutral.contributions(window.blendshapes)
    motion = np.interp(window.t, track.t, scores.motion)
    penalty = talking_penalty(scores.neutral, window.blendshapes, motion, cfg.scoring)
    expressiveness = contributions.sum(axis=1) - penalty
    frontal = frontality(window, cfg.scoring)
    keep = rejection.keep
    total = combine(
        cfg.scoring,
        within(expressiveness, np.append(scores.expressiveness[keep], expressiveness[usable])),
        window.sharpness / window.sharpness[usable].max(),
        within(frontal, frontality(track, cfg.scoring)[keep]),
        window.height / track.height[keep].max(),
    )
    i = int(np.argmax(np.where(usable, total, -np.inf)))
    return Candidate(
        peak_t, window.only(i), contributions[i], float(expressiveness[i]), float(frontal[i]), {}
    )


def near_blink(window: FaceTrack, limit: float, guard_s: float) -> np.ndarray:
    """Frames within guard_s of one where the eyes are past the limit. The lids are
    already moving there, even where a frame alone passes."""
    shut = window.t[window.blink > limit]
    if not len(shut):
        return np.zeros(len(window), bool)
    return np.abs(window.t[:, None] - shut).min(axis=1) <= guard_s + 1e-3


def sharp_enough(candidates: list[Candidate], ratio: float) -> list[Candidate]:
    """The blur rule at full resolution, where the typical candidate stands in for
    the typical frame."""
    sharp = np.array([c.frame.sharpness[0] for c in candidates])
    return [c for c, ok in zip(candidates, sharp >= ratio * np.median(sharp), strict=True) if ok]


def rank(
    candidates: list[Candidate], track: FaceTrack, rejection: Rejection, scores: Scores, cfg: Config
) -> None:
    """Fill in the local final score. Expression, pose, and size are scaled over the
    track as in the sampled pass. Sharpness is at full resolution here, so it can
    only be compared among the candidates. A typical one counts as fully sharp:
    beyond that the number follows skin and light more than focus."""
    keep = rejection.keep
    expressiveness = np.array([c.expressiveness for c in candidates])
    sharp = np.array([c.frame.sharpness[0] for c in candidates])
    frontal = np.array([c.frontality for c in candidates])
    height = np.array([c.frame.height[0] for c in candidates])
    parts = {
        "expressiveness": within(
            expressiveness, np.append(scores.expressiveness[keep], expressiveness)
        ),
        "sharpness": np.minimum(sharp / np.median(sharp), 1),
        "frontality": within(frontal, np.append(frontality(track, cfg.scoring)[keep], frontal)),
        "face_size": height / max(track.height[keep].max(), height.max()),
    }
    final = combine(
        cfg.scoring, parts["expressiveness"], parts["sharpness"], parts["frontality"], parts["face_size"]
    )
    for i, c in enumerate(candidates):
        c.parts = {name: float(values[i]) for name, values in parts.items()}
        c.final = float(final[i])
