"""Image quality of a face and the hard rejection rules."""

from dataclasses import dataclass

import cv2
import numpy as np

from .config import RejectionConfig
from .landmarks import Box
from .tracks import FaceTrack


def sharpness(rgb: np.ndarray, box: Box) -> float:
    """Variance of the Laplacian over the face box, clamped to the image."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = box
    crop = rgb[max(0, int(y0)) : min(h, int(y1)), max(0, int(x0)) : min(w, int(x1))]
    if crop.size == 0:
        return 0.0
    return float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())


@dataclass
class Rejection:
    reasons: dict[str, np.ndarray]  # rule -> mask of the records that fail it
    keep: np.ndarray
    yaw_limit: float
    blink_limit: float

    def only(self, rule: str) -> int:
        """Records this rule alone rejects."""
        others = [m for name, m in self.reasons.items() if name != rule]
        return int((self.reasons[rule] & ~np.any(others, axis=0)).sum())


def find_blink_limit(track: FaceTrack, cfg: RejectionConfig) -> float:
    """People's open eyes read differently, so the limit follows the person's own
    resting level, up to a ceiling."""
    return min(float(np.median(track.blink)) + cfg.blink_margin, cfg.blink_ceiling)


def reject(
    track: FaceTrack, cfg: RejectionConfig, yaw_limit: float, blink_limit: float | None = None
) -> Rejection:
    """blink_limit is only given for a part of a track, whose own resting level
    would mean nothing."""
    width, height = track.frame_size
    x0, y0, x1, y1 = track.box.T
    typical_sharpness = np.median(track.sharpness)
    if blink_limit is None:
        blink_limit = find_blink_limit(track, cfg)
    reasons = {
        "blink": track.blink > blink_limit,
        "yaw": np.abs(track.yaw) > yaw_limit,
        "pitch": np.abs(track.pitch) > cfg.max_pitch,
        "too small": track.height < cfg.min_face_px,
        "blur": track.sharpness < cfg.min_sharpness_ratio * typical_sharpness,
        "cut off": (x0 <= 0) | (y0 <= 0) | (x1 >= width) | (y1 >= height),
        "covered": track.covered,
    }
    return Rejection(reasons, ~np.any(list(reasons.values()), axis=0), yaw_limit, blink_limit)


def reject_with_relaxation(track: FaceTrack, cfg: RejectionConfig, count: int) -> Rejection:
    """Widen the yaw limit step by step while too few records survive."""
    result = reject(track, cfg, cfg.max_yaw)
    while result.keep.sum() < cfg.relax_below * count and result.yaw_limit < cfg.relax_yaw_max:
        wider = min(result.yaw_limit + cfg.relax_yaw_step, cfg.relax_yaw_max)
        result = reject(track, cfg, wider)
    return result
