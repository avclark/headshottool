"""Selection for variety: candidates from every look in the video, then picks that are
good frames and unlike the ones already picked. Nothing here prefers a smile, eyes on
the camera, or a straight head, and nothing counts against a hand on the face."""

from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from .config import Config, QualityWeights
from .decode import DecodeError, read_frame
from .hands import HandFinder
from .landmarks import Box
from .looks import Looks, LookSpace, similarity
from .probe import VideoInfo
from .quality import Rejection
from .refine import Candidate, usable_frames
from .scoring import Scores, frontality, speech, talking_penalty
from .tracks import FaceTrack, FrameRecord, GestureCache


@dataclass
class Pool:
    """Every sampled frame a pick may come from, and what they are judged against."""

    track: FaceTrack
    space: LookSpace
    scores: Scores
    looks: Looks
    usable: np.ndarray
    strengths: dict[str, np.ndarray]  # per expression, sorted, over the usable frames
    parts: dict[str, np.ndarray]
    quality: np.ndarray


def build_pool(track: FaceTrack, rejection: Rejection, scores: Scores, cfg: Config) -> Pool:
    space = LookSpace.build(track, rejection.keep, scores.neutral, rejection.blink_limit, cfg.looks)
    looks = space.describe(track)
    hidden = track.score < cfg.looks.min_face_score
    usable = rejection.keep & ~hidden & ~mid_word(space, looks, track, scores.motion, cfg)
    names = np.array(looks.expression)
    strengths = {n: np.sort(looks.strength[usable & (names == n)]) for n in set(looks.expression)}
    pool = Pool(track, space, scores, looks, usable, strengths, {}, np.zeros(len(track)))
    typical = np.median(track.sharpness[rejection.keep])
    pool.parts = quality_parts(pool, track, looks, scores.motion, track.sharpness / typical, cfg)
    pool.quality = weighed(pool.parts, cfg.looks.quality)
    return pool


def mid_word(space: LookSpace, looks: Looks, track: FaceTrack, motion: np.ndarray, cfg: Config) -> np.ndarray:
    """An open mouth that belongs to no expression, or one that is moving as it does in
    speech without a real smile or high brows to explain it."""
    moving, opened = speech(track, motion, cfg.scoring)
    brow = space.brow(track.blendshapes)
    excuse = np.maximum(_smiling(space, track, cfg), _from(brow, cfg.looks.lively_start, cfg.looks.lively_full))
    talking = np.array([name == "talking" for name in looks.expression])
    return talking | (moving * opened * (1 - excuse) > cfg.looks.max_talking)


def _smiling(space: LookSpace, track: FaceTrack, cfg: Config) -> np.ndarray:
    """0 to 1, how far a smile explains a moving mouth. Speech pushes the corners of the
    mouth up on some people, but only a smile also lifts the upper lip: a little in an
    open smile, a lot in a grin."""
    c, s = cfg.looks, cfg.scoring
    smile = space.neutral.raised(track.blendshapes, "mouthSmile")
    lip = space.neutral.level(track.blendshapes, "mouthUpperUp")
    grin = _from(lip, s.lip_start, s.lip_full) * (smile >= c.smile)
    return np.maximum(grin, _from(smile, c.lively_start, c.lively_full) * (lip >= c.lively_lip))


def _from(x: np.ndarray, start: float, full: float) -> np.ndarray:
    return np.clip((x - start) / (full - start), 0, 1)


def quality_parts(
    pool: Pool, track: FaceTrack, looks: Looks, motion: np.ndarray, sharpness: np.ndarray, cfg: Config
) -> dict[str, np.ndarray]:
    """What makes a frame good whatever its look, each part from 0 to 1. Sharpness is
    given relative to a typical frame; beyond that it adds nothing."""
    clear = np.array([_rank(s, pool.strengths.get(name, np.empty(0)))
                      for name, s in zip(looks.expression, looks.strength, strict=True)])  # fmt: skip
    return {
        "sharpness": np.clip(sharpness, 0, 1),
        "eyes": np.clip(pool.space.openness(track) / cfg.looks.eyes_full, 0, 1),
        "mouth": 1 - speech(track, motion, cfg.scoring)[0] * (1 - _smiling(pool.space, track, cfg)),
        "expression": clear,
        "face_size": np.clip(track.height / pool.track.height[pool.usable].max(), 0, 1)
        if pool.usable.any() else np.zeros(len(track)),
    }  # fmt: skip


def weighed(parts: dict[str, np.ndarray], weights: QualityWeights) -> np.ndarray:
    return sum(getattr(weights, name) * values for name, values in parts.items())


def _rank(value: float, among: np.ndarray) -> float:
    """Share of the same expression's frames that show it less clearly. This is what
    puts the best calm face level with the best laugh."""
    return float(np.searchsorted(among, value, side="right") / len(among)) if len(among) else 0.5


def spread(
    t: np.ndarray, quality: np.ndarray, looks: Looks, count: int, min_gap_s: float,
    strength: float, per_look: int, cfg: Config, chosen: Iterable[int] = (),
) -> list[int]:  # fmt: skip
    """Up to count indices. Each next one has the highest quality minus strength times
    its similarity to the closest one already chosen. Never two closer than min_gap_s,
    never more than per_look with the same look."""
    chosen = list(chosen)
    closest = np.zeros(len(t))
    free = np.ones(len(t), bool)
    keys = [looks.title(i) for i in range(len(t))]

    def take(i: int) -> None:
        nonlocal closest, free
        closest = np.maximum(closest, similarity(looks, looks.only(i), cfg.looks))
        free &= np.abs(t - t[i]) >= min_gap_s
        if sum(keys[j] == keys[i] for j in chosen) >= per_look:
            free &= np.array([k != keys[i] for k in keys])

    for i in chosen:
        take(i)
    while len(chosen) < count and free.any():
        i = int(np.argmax(np.where(free, quality - strength * closest, -np.inf)))
        chosen.append(i)
        take(i)
    return chosen


def candidate_moments(pool: Pool, count: int, min_gap_s: float, cfg: Config) -> list[int]:
    """Indices into the track. First the best frame of every combination of expression
    and gaze in the video, then frames unlike those already in the list."""
    index = np.flatnonzero(pool.usable)
    t, quality, looks = pool.track.t[index], pool.quality[index], pool.looks.only(index)
    kinds: set[tuple[str, str]] = set()
    chosen: list[int] = []
    for i in np.argsort(-quality, kind="stable"):
        kind = looks.expression[i], looks.gaze_name[i]
        if len(chosen) < count and kind not in kinds and all(abs(t[i] - t[j]) >= min_gap_s for j in chosen):
            kinds.add(kind)
            chosen.append(int(i))
    # No limit per look: hands are not known yet, so one look here may be several.
    return [int(index[i]) for i in spread(t, quality, looks, count, min_gap_s, 1.0, count, cfg, chosen)]


def best_like(
    peak: int, box: Box, frames: list[FrameRecord], pool: Pool, rejection: Rejection, cfg: Config
) -> Candidate | None:
    """The best frame around a moment that still has the look it was chosen for."""
    found = usable_frames(float(pool.track.t[peak]), box, frames, pool.track, rejection, cfg)
    if found is None:
        return None
    window, usable = found
    motion = np.interp(window.t, pool.track.t, pool.scores.motion)
    looks = pool.space.describe(window)
    usable = usable & (window.score >= cfg.looks.min_face_score)
    usable &= ~mid_word(pool.space, looks, window, motion, cfg)
    if not usable.any():
        return None
    sharp = window.sharpness / window.sharpness[usable].max()
    quality = weighed(quality_parts(pool, window, looks, motion, sharp, cfg), cfg.looks.quality)
    total = quality + similarity(looks, pool.looks.only(peak), cfg.looks)
    i = int(np.argmax(np.where(usable, total, -np.inf)))
    return describe_frame(float(pool.track.t[peak]), window.only(i), pool.space, pool.scores, motion[i : i + 1], cfg)


def describe_frame(
    peak_t: float, frame: FaceTrack, space: LookSpace, scores: Scores, motion: np.ndarray, cfg: Config
) -> Candidate:
    contributions = scores.neutral.contributions(frame.blendshapes)
    penalty = talking_penalty(scores.neutral, frame.blendshapes, motion, cfg.scoring)
    return Candidate(
        peak_t, frame, contributions[0], float(contributions.sum() - penalty[0]),
        float(frontality(frame, cfg.scoring)[0]), {}, look=space.describe(frame),
    )  # fmt: skip


def rate(candidates: list[Candidate], pool: Pool, cfg: Config) -> None:
    """Fill in the quality at full resolution, with the typical candidate as the
    measure of sharpness."""
    typical = np.median([c.frame.sharpness[0] for c in candidates])
    for c in candidates:
        motion = np.interp(c.frame.t, pool.track.t, pool.scores.motion)
        parts = quality_parts(pool, c.frame, c.look, motion, c.frame.sharpness / typical, cfg)
        c.parts = {name: float(v[0]) for name, v in parts.items()}
        c.final = float(weighed(parts, cfg.looks.quality)[0])


def add_hands(
    candidates: list[Candidate], info: VideoInfo, decoder: str, cfg: Config, cache: GestureCache
) -> None:
    """Look for a hand in the chosen frames, which are read again for it."""
    new = [c for c in candidates if cache.get(c.t) is None]
    finder = HandFinder(cfg)
    with ThreadPoolExecutor(cfg.hands.parallel_reads) as reads:
        # In small batches, so only a few full-resolution frames are in memory.
        for start in range(0, len(new), cfg.hands.parallel_reads):
            batch = new[start : start + cfg.hands.parallel_reads]
            frames = reads.map(lambda c: read_frame(info, cfg.decode, decoder, c.t), batch)
            for c, frame in zip(batch, frames, strict=True):
                if frame is None:
                    raise DecodeError(f"no frame at {c.t:.3f}s")
                cache.put(c.t, finder.place(frame, tuple(c.frame.box[0])))
    finder.close()
    cache.save()
    for c in candidates:
        c.look = c.look.with_hand(cache.get(c.t))


def pick_varied(candidates: list[Candidate], count: int, min_gap_s: float, cfg: Config) -> list[Candidate]:
    """Best frame first, then each next pick by quality minus similarity."""
    order = spread(
        np.array([c.t for c in candidates]), np.array([c.final for c in candidates]),
        Looks.join([c.look for c in candidates]), count, min_gap_s,
        cfg.run.variety_strength, cfg.looks.max_per_look, cfg,
    )  # fmt: skip
    return [candidates[i] for i in order]
