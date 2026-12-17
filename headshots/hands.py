"""Where a hand touches the face. Part of the look, never a reason to reject."""

import cv2  # noqa: F401  (loaded before mediapipe, as in landmarks.py)
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from .config import Config, HandsConfig
from .landmarks import Box, square_crop
from .models import fetch_model

WRIST, MIDDLE_KNUCKLE = 0, 9


class HandFinder:
    """The model is only loaded when the first frame comes in."""

    def __init__(self, cfg: Config):
        self._cfg = cfg
        self._model = None

    def place(self, rgb: np.ndarray, face: Box) -> str:
        """Name of the gesture in a full frame, or "" without a hand near the face."""
        h = self._cfg.hands
        if self._model is None:
            path = fetch_model(h.model_url, h.model_sha256, self._cfg.models_dir)
            self._model = vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(path)),
                    num_hands=2,
                    min_hand_detection_confidence=h.min_confidence,
                )
            )
        # Square, as MediaPipe asks for.
        region, left, top = square_crop(rgb, face, h.region_margin)
        found = self._model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=region))
        hands = [np.array([(p.x, p.y) for p in points]) * len(region) + (left, top) for points in found.hand_landmarks]
        return gesture(hands, face, h)

    def close(self) -> None:
        if self._model is not None:
            self._model.close()


def gesture(hands: list[np.ndarray], face: Box, cfg: HandsConfig) -> str:
    """The gesture of the hand that touches the face most. Hands are 21 points each,
    in the same pixels as the face box."""
    x0, y0, x1, y1 = face
    best, most = "", -1
    for points in hands:
        if np.linalg.norm(points[MIDDLE_KNUCKLE] - points[WRIST]) < cfg.min_palm * (y1 - y0):
            continue  # the model sometimes sees a tiny hand in the mouth and nose
        at = (points - (x0, y0)) / (x1 - x0, y1 - y0)  # 0 to 1 across the face box
        outside = np.maximum(np.maximum(-at, at - 1), 0).max(axis=1)
        touching = at[outside <= cfg.touch]
        if len(touching) > most and outside.min() <= cfg.near:
            best, most = _where(touching, cfg), len(touching)
    return best


def _where(touching: np.ndarray, cfg: HandsConfig) -> str:
    if not len(touching):
        return "hand raised"
    u, v = touching[touching[:, 1].argmin()]  # the highest point of contact
    central = cfg.side < u < 1 - cfg.side
    if v < cfg.temple_above:
        return "hand on forehead" if central else "hand at temple"
    if touching[:, 1].mean() > cfg.chin_below and v > cfg.mouth_above:
        return "hand on chin"
    return "hand over mouth" if central else "hand on cheek"
