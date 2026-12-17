"""Stage 5: each person's neutral face, and how far every frame departs from it."""

from dataclasses import dataclass

import numpy as np

from .config import ScoringConfig
from .selection import smooth
from .tracks import FaceTrack


@dataclass
class Neutral:
    """One person's resting face in one video. Built from the sampled track, then
    used on any of their frames, sampled or read later at full frame rate."""

    names: list[str]
    baseline: np.ndarray  # per blendshape
    spread: np.ndarray
    live: np.ndarray  # False where the blendshape carries no signal in this track
    weights: np.ndarray

    @property
    def excluded(self) -> list[str]:
        return [n for n, alive in zip(self.names, self.live, strict=True) if not alive]

    def contributions(self, shapes: np.ndarray) -> np.ndarray:
        """(n, 52) weighted deviations. An open jaw counts only as far as the person
        also smiles or raises the brows, and a lifted upper lip only as far as they
        smile. On their own both are just speech."""
        parts = self.weights * np.maximum(shapes - self.baseline, 0) / self.spread
        smile = self.raised(shapes, "mouthSmile")
        brow = np.maximum(self.raised(shapes, "browInnerUp"), self.raised(shapes, "browOuterUp"))
        parts[:, self._columns("jawOpen")] *= np.maximum(smile, brow)[:, None]
        parts[:, self._columns("mouthUpperUp")] *= smile[:, None]
        return parts

    def raised(self, shapes: np.ndarray, name: str) -> np.ndarray:
        """How far a feature is above neutral: 0 at neutral or below, 1 at its
        maximum. Average of both sides."""
        columns = self._columns(name)
        base = self.baseline[columns]
        above = (shapes[:, columns] - base) / np.maximum(1 - base, 1e-6)
        return np.clip(above, 0, 1).mean(axis=1)

    def level(self, shapes: np.ndarray, name: str) -> np.ndarray:
        return shapes[:, self._columns(name)].mean(axis=1)

    def _columns(self, name: str) -> list[int]:
        return [i for i, n in enumerate(self.names) if feature(n) == name]


@dataclass
class Scores:
    """Per-record arrays cover the whole track. Movement is known for rejected
    records too, and smoothing uses it; only the final score is NaN for them."""

    neutral: Neutral
    contributions: np.ndarray  # (n, 52), weighted deviations
    motion: np.ndarray  # mouth movement, see mouth_motion
    penalty: np.ndarray
    expressiveness: np.ndarray  # sum of contributions minus penalty
    final: np.ndarray  # local final score, 0 to 1


def feature(name: str) -> str:
    """Blendshape name without its side: mouthSmileLeft -> mouthSmile."""
    for side in ("Left", "Right"):
        if name.endswith(side) and name not in ("jawLeft", "jawRight", "mouthLeft", "mouthRight"):
            return name.removesuffix(side)
    return name


def find_neutral(track: FaceTrack, keep: np.ndarray, cfg: ScoringConfig) -> Neutral:
    """Baseline and spread come from the kept records; there must be at least one."""
    shapes = track.blendshapes
    q1, baseline, q3 = np.percentile(shapes[keep], [25, 50, 75], axis=0)
    # Over the whole track, so it does not change when the yaw limit is relaxed.
    p5, p95 = np.percentile(shapes, [5, 95], axis=0)
    live = p95 - p5 >= cfg.min_live_range
    features = [feature(n) for n in track.blendshape_names]
    weights = [cfg.weights.get(f, cfg.weights["other"]) / features.count(f) for f in features]
    spread = np.maximum(q3 - q1, cfg.min_spread)
    return Neutral(track.blendshape_names, baseline, spread, live, np.array(weights) * live)


def score(track: FaceTrack, keep: np.ndarray, cfg: ScoringConfig) -> Scores:
    neutral = find_neutral(track, keep, cfg)
    contributions = neutral.contributions(track.blendshapes)
    motion = mouth_motion(track, cfg)
    penalty = talking_penalty(neutral, track.blendshapes, motion, cfg)
    expressiveness = contributions.sum(axis=1) - penalty

    frontal = frontality(track, cfg)
    final = combine(
        cfg,
        within(expressiveness, expressiveness[keep]),
        within(track.sharpness, track.sharpness[keep]),
        within(frontal, frontal[keep]),
        track.height / track.height[keep].max(),
    )
    final[~keep] = np.nan
    return Scores(neutral, contributions, motion, penalty, expressiveness, final)


def combine(cfg: ScoringConfig, expressiveness, sharpness, frontal, face_size) -> np.ndarray:
    """Local final score from parts that each run from 0 to 1."""
    w = cfg.final
    return (
        w.expressiveness * expressiveness
        + w.sharpness * sharpness
        + w.frontality * frontal
        + w.face_size * face_size
    )


def mouth_motion(track: FaceTrack, cfg: ScoringConfig) -> np.ndarray:
    """How much the mouth is changing around each sample: the change of every mouth
    channel between neighbouring samples, per second, added up, then averaged over
    talk_window_s. Rejected neighbours count: the mouth moved whether or not that
    frame was usable."""
    columns: dict[str, list[np.ndarray]] = {}
    for name in track.blendshape_names:
        if name == "jawOpen" or name.startswith("mouth"):
            columns.setdefault(feature(name), []).append(track.shape(name))
    mouth = np.array([np.mean(sides, axis=0) for sides in columns.values()])
    dt = np.diff(track.t)
    change = np.abs(np.diff(mouth, axis=1)).sum(axis=0) / dt
    change[dt > cfg.talk_max_gap_s] = 0
    both_sides = (np.append(change, 0.0) + np.insert(change, 0, 0.0)) / 2
    return smooth(track.t, both_sides, cfg.talk_window_s)


def talking_penalty(
    neutral: Neutral, shapes: np.ndarray, motion: np.ndarray, cfg: ScoringConfig
) -> np.ndarray:
    """Full when the mouth is moving and open. A closed mouth is not mid-word, and a
    smile that lifts the upper lip is a grin or a laugh, which moves the mouth too.
    Speech can push mouthSmile just as high, but leaves the upper lip down."""
    opened = _ramp(neutral.level(shapes, "jawOpen"), cfg.open_start, cfg.open_full)
    grin = _ramp(neutral.level(shapes, "mouthUpperUp"), cfg.lip_start, cfg.lip_full)
    grin = np.where(neutral.raised(shapes, "mouthSmile") > 0, grin, 0)
    return cfg.talk_penalty * _ramp(motion, cfg.talk_start, cfg.talk_full) * opened * (1 - grin)


def speech(track: FaceTrack, motion: np.ndarray, cfg: ScoringConfig) -> tuple[np.ndarray, np.ndarray]:
    """How far the mouth is moving and how far it is open, each from 0 to 1, with the
    limits of the talking penalty."""
    jaw = track.shape("jawOpen")
    return _ramp(motion, cfg.talk_start, cfg.talk_full), _ramp(jaw, cfg.open_start, cfg.open_full)


def frontality(track: FaceTrack, cfg: ScoringConfig) -> np.ndarray:
    """Average of head pose and gaze, each 1 when straight at the camera."""
    pose = np.cos(np.radians(track.yaw)) * np.cos(np.radians(track.pitch))
    looks = [f"eyeLook{way}{side}" for way in ("Up", "Down", "In", "Out") for side in ("Left", "Right")]
    away = np.max([track.shape(n) for n in looks], axis=0)
    return (pose + 1 - np.clip(away / cfg.gaze_full, 0, 1)) / 2


def _ramp(x: np.ndarray, start: float, full: float) -> np.ndarray:
    return np.clip((x - start) / (full - start), 0, 1)


def within(x: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Scale x so the range of the reference becomes 0 to 1."""
    low, high = reference.min(), reference.max()
    return np.clip((x - low) / (high - low), 0, 1) if high > low else np.zeros(len(x))
