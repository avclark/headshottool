"""Stage 6: smoothing, peaks, and the flattest stretches. Works on timestamps, not
sample counts, because samples are missing wherever a record was rejected."""

import numpy as np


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
