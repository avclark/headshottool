"""Image quality of a face. Rejection rules join this module in step 2."""

import cv2
import numpy as np

from .landmarks import Face


def sharpness(rgb: np.ndarray, face: Face) -> float:
    """Variance of the Laplacian over the face box, clamped to the image."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = face.box
    crop = rgb[max(0, int(y0 * h)) : min(h, int(y1 * h)), max(0, int(x0 * w)) : min(w, int(x1 * w))]
    if crop.size == 0:
        return 0.0
    return float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
