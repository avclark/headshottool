"""Stage 6 and the variety part of stage 8: smoothing, peaks, the flattest
stretches, and spreading a selection over different expressions. Works on
timestamps, not sample counts, because samples are missing wherever a record was
rejected."""

from itertools import zip_longest

import numpy as np

from .config import VarietyConfig


def smooth(t: np.ndarray, values: np.ndarray, window_s: float) -> np.ndarray:
    """Average of the values within half a window of each sample."""
    total = np.insert(np.cumsum(values), 0, 0.0)
    # The margin keeps a sample exactly on the window edge from coming and going
    # with timestamp rounding.
    lo = np.searchsorted(t, t - window_s / 2 - 1e-3)
    hi = np.searchsorted(t, t + window_s / 2 + 1e-3)
    return (total[hi] - total[lo]) / (hi - lo)


def usable_curve(
    t: np.ndarray, expressiveness: np.ndarray, keep: np.ndarray, window_s: float
) -> np.ndarray:
    """Smoothed expressiveness, NaN where the record was rejected. Rejected records
    still count in the average of their neighbours. Without that, a usable sample
    between two rejected ones is never smoothed and a one-sample blip wins."""
    return np.where(keep, smooth(t, expressiveness, window_s), np.nan)


def find_peaks(t: np.ndarray, values: np.ndarray, min_gap_s: float) -> np.ndarray:
    """Indices of local maxima, highest first, no two closer than min_gap_s. A
    sample is compared with its nearest usable neighbours."""
    usable = np.flatnonzero(~np.isnan(values))
    v = values[usable]
    before, after = np.insert(v, 0, -np.inf)[:-1], np.append(v, -np.inf)[1:]
    maxima = usable[(v > before) & (v >= after)]
    peaks: list[int] = []
    for i in maxima[np.argsort(-values[maxima], kind="stable")]:
        if all(abs(t[i] - t[j]) >= min_gap_s for j in peaks):
            peaks.append(int(i))
    return np.array(peaks, dtype=int)


def flattest(
    t: np.ndarray, values: np.ndarray, window_s: float, min_usable: float, count: int
) -> np.ndarray:
    """Middle samples of the count windows with the lowest average value, not
    overlapping, in which at least min_usable of the samples are not NaN."""
    found = []
    for i in np.flatnonzero(~np.isnan(values)):
        window = values[(t >= t[i] - window_s / 2) & (t <= t[i] + window_s / 2)]
        if np.mean(~np.isnan(window)) >= min_usable:
            found.append((np.nanmean(window), i))
    chosen: list[int] = []
    for _, i in sorted(found):
        if len(chosen) < count and all(abs(t[i] - t[j]) >= window_s for j in chosen):
            chosen.append(int(i))
    return np.array(chosen, dtype=int)


def diversify(
    t: np.ndarray,
    scores: np.ndarray,
    shapes: np.ndarray,
    count: int,
    min_gap_s: float,
    cfg: VarietyConfig,
) -> list[int]:
    """Up to count indices: the best few outright, then one from each group of
    similar expressions in turn, best first, never two closer than min_gap_s."""
    best = [int(i) for i in np.argsort(-scores, kind="stable")]
    groups = cluster(shapes, cfg)
    members = [[i for i in best if groups[i] == g] for g in dict.fromkeys(groups[i] for i in best)]
    in_turn = [i for rank in zip_longest(*members) for i in rank if i is not None]
    chosen: list[int] = []

    def take(order: list[int], limit: int) -> None:
        for i in order:
            if len(chosen) >= limit:
                return
            if i not in chosen and all(abs(t[i] - t[j]) >= min_gap_s for j in chosen):
                chosen.append(i)

    take(best, min(count, cfg.always_top))
    take(in_turn, count)
    return chosen


def pick_final(
    t: np.ndarray,
    scores: np.ndarray,
    shapes: np.ndarray,
    count: int,
    min_gap_s: float,
    cfg: VarietyConfig,
) -> list[int]:
    """Up to count indices, best first, never two closer than min_gap_s. A group of
    similar expressions gets at most max_group_share of the places, unless that
    would leave places empty."""
    groups = cluster(shapes, cfg)
    cap = max(1, int(count * cfg.max_group_share))
    best = [int(i) for i in np.argsort(-scores, kind="stable")]
    chosen: list[int] = []
    for limit in (cap, count):
        for i in best:
            if (
                len(chosen) < count
                and i not in chosen
                and sum(groups[j] == groups[i] for j in chosen) < limit
                and all(abs(t[i] - t[j]) >= min_gap_s for j in chosen)
            ):
                chosen.append(i)
    return sorted(chosen, key=lambda i: -scores[i])


def cluster(shapes: np.ndarray, cfg: VarietyConfig) -> np.ndarray:
    """Group number per row."""
    from sklearn.cluster import KMeans  # slow to import

    k = min(cfg.clusters, len(np.unique(shapes, axis=0)))
    return KMeans(k, n_init=10, random_state=cfg.seed).fit_predict(shapes) if k > 1 else np.zeros(len(shapes))
