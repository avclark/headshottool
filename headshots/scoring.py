"""Stage 5: each person's neutral face, and how far every frame departs from it."""

from dataclasses import dataclass

import numpy as np

from .config import ScoringConfig
from .tracks import FaceTrack


@dataclass
class Scores:
    """Per-record arrays cover the whole track. Movement is known for rejected
    records too, and smoothing uses it; only the final score is NaN for them."""

    baseline: np.ndarray  # per blendshape
    spread: np.ndarray
    excluded: list[str]  # blendshapes that carry no signal in this track
    contributions: np.ndarray  # (n, 52), weighted deviations
    penalty: np.ndarray
    expressiveness: np.ndarray  # sum of contributions minus penalty
    final: np.ndarray  # local final score, 0 to 1


def feature(name: str) -> str:
    """Blendshape name without its side: mouthSmileLeft -> mouthSmile."""
    for side in ("Left", "Right"):
        if name.endswith(side) and name not in ("jawLeft", "jawRight", "mouthLeft", "mouthRight"):
            return name.removesuffix(side)
    return name


def score(track: FaceTrack, keep: np.ndarray, cfg: ScoringConfig) -> Scores:
    """Baseline and spread come from the kept records; there must be at least one."""
    shapes = track.blendshapes
    kept = shapes[keep]
    q1, baseline, q3 = np.percentile(kept, [25, 50, 75], axis=0)
    spread = np.maximum(q3 - q1, cfg.min_spread)
    # Over the whole track, so it does not change when the yaw limit is relaxed.
    p5, p95 = np.percentile(shapes, [5, 95], axis=0)
    live = p95 - p5 >= cfg.min_live_range

    weights = _weights(track.blendshape_names, cfg.weights) * live
    contributions = weights * np.maximum(shapes - baseline, 0) / spread
    penalty = speech_penalty(track, cfg)
    expressiveness = contributions.sum(axis=1) - penalty

    w = cfg.final
    final = (
        w.expressiveness * _unit(np.where(keep, expressiveness, np.nan))
        + w.sharpness * _unit(np.where(keep, track.sharpness, np.nan))
        + w.frontality * _unit(np.where(keep, frontality(track, cfg), np.nan))
        + w.face_size * np.where(keep, track.height / track.height[keep].max(), np.nan)
    )
    excluded = [n for n, alive in zip(track.blendshape_names, live, strict=True) if not alive]
    return Scores(baseline, spread, excluded, contributions, penalty, expressiveness, final)


def _weights(names: list[str], weights: dict[str, float]) -> np.ndarray:
    features = [feature(n) for n in names]
    return np.array([weights.get(f, weights["other"]) / features.count(f) for f in features])


def speech_penalty(track: FaceTrack, cfg: ScoringConfig) -> np.ndarray:
    """For rounded lips, and for a jaw on the move. Jaw speed is the average of the
    change from the previous sample and to the next, so a jaw that opens and stays
    open costs half as much as one that opens and shuts. Rejected neighbours count:
    the jaw moved whether or not that frame was usable."""
    rounded = np.maximum(track.shape("mouthFunnel"), track.shape("mouthPucker"))
    jaw = track.shape("jawOpen")
    dt = np.diff(track.t)
    speed = np.where(dt <= cfg.jaw_max_gap_s, np.abs(np.diff(jaw)) / dt, 0.0)
    speed = (np.append(speed, 0.0) + np.insert(speed, 0, 0.0)) / 2
    return cfg.shape_penalty * _ramp(rounded, cfg.shape_start, cfg.shape_full) + (
        cfg.jaw_penalty * _ramp(speed, cfg.jaw_start, cfg.jaw_full)
    )


def frontality(track: FaceTrack, cfg: ScoringConfig) -> np.ndarray:
    """Average of head pose and gaze, each 1 when straight at the camera."""
    pose = np.cos(np.radians(track.yaw)) * np.cos(np.radians(track.pitch))
    looks = [f"eyeLook{way}{side}" for way in ("Up", "Down", "In", "Out") for side in ("Left", "Right")]
    away = np.max([track.shape(n) for n in looks], axis=0)
    return (pose + 1 - np.clip(away / cfg.gaze_full, 0, 1)) / 2


def _ramp(x: np.ndarray, start: float, full: float) -> np.ndarray:
    return np.clip((x - start) / (full - start), 0, 1)


def _unit(x: np.ndarray) -> np.ndarray:
    """Scale to 0..1 over the values that are not NaN."""
    low, high = np.nanmin(x), np.nanmax(x)
    return (x - low) / (high - low) if high > low else np.zeros_like(x)
