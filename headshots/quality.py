"""Image quality of a face. Rejection rules join this module in step 2."""

import cv2
import numpy as np

from .landmarks import Box


def sharpness(rgb: np.ndarray, box: Box) -> float:
    """Variance of the Laplacian over the face box, clamped to the image."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = box
    crop = rgb[max(0, int(y0)) : min(h, int(y1)), max(0, int(x0)) : min(w, int(x1))]
    if crop.size == 0:
        return 0.0
    return float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
