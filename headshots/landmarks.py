"""Finding and measuring faces. One path for every file: YuNet finds the faces,
each one is cropped, and the MediaPipe Face Landmarker measures the crop. The
landmarker's own detector misses faces under about a fifth of the image height,
so it never sees the whole frame."""

import math
import os
from dataclasses import dataclass
from typing import Self

os.environ.setdefault("GLOG_minloglevel", "2")

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from .config import Config
from .models import fetch_model

Box = tuple[float, float, float, float]  # x0, y0, x1, y1


@dataclass
class Landmarks:
    """Angles are degrees: positive yaw is toward the right of the image, positive
    pitch is up. They are measured in the face's own crop, so they are relative to
    the line from the camera to the face, wherever it sits in the frame."""

    yaw: float
    pitch: float
    roll: float
    blendshapes: list[float]


@dataclass
class Face:
    """Box is in pixels of the image passed in and can run past its edges. It spans
    the landmarks, or is the detector's box when the landmarker found nothing."""

    box: Box
    score: float  # detector confidence
    landmarks: Landmarks | None


class FaceAnalyzer:
    """Each image is handled on its own (no tracking between frames), so results
    do not depend on where a resumed run started."""

    def __init__(self, cfg: Config):
        self._det, self._lm = cfg.detector, cfg.landmarker
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
        self._detector = cv2.FaceDetectorYN.create(
            str(fetch_model(self._det.model_url, self._det.model_sha256, cfg.models_dir)),
            "",
            (self._det.input_px, self._det.input_px),
            self._det.min_score,
            self._det.nms_overlap,
        )
        model = fetch_model(self._lm.model_url, self._lm.model_sha256, cfg.models_dir)
        self._landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model)),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=self._lm.faces_per_crop,
                min_face_detection_confidence=self._lm.min_detection_confidence,
                min_face_presence_confidence=self._lm.min_presence_confidence,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
        )
        self.blendshape_names: list[str] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self._landmarker.close()

    def faces(self, rgb: np.ndarray) -> list[Face]:
        return [self._measure(rgb, box, score) for box, score in self._detect(rgb)]

    def _detect(self, rgb: np.ndarray) -> list[tuple[Box, float]]:
        h, w = rgb.shape[:2]
        shrink = min(1.0, self._det.input_px / max(w, h))
        size = (max(1, round(w * shrink)), max(1, round(h * shrink)))
        small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        self._detector.setInputSize(size)
        _, found = self._detector.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
        if found is None:
            return []
        sx, sy = w / size[0], h / size[1]
        best = sorted(found.tolist(), key=lambda f: -f[14])[: self._det.max_faces]
        return [((x * sx, y * sy, (x + bw) * sx, (y + bh) * sy), f[14])
                for f in best for x, y, bw, bh in [f[:4]]]  # fmt: skip

    def _measure(self, rgb: np.ndarray, box: Box, score: float) -> Face:
        crop, left, top = _square_crop(rgb, box, self._lm.crop_margin)
        side = crop.shape[0]
        result = self._landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
        best = Face(box, score, None)
        best_overlap = self._lm.min_overlap
        for points, shapes, matrix in zip(
            result.face_landmarks,
            result.face_blendshapes,
            result.facial_transformation_matrixes,
            strict=True,
        ):
            xs = [p.x * side + left for p in points]
            ys = [p.y * side + top for p in points]
            found = (min(xs), min(ys), max(xs), max(ys))
            if (overlap := _iou(found, box)) < best_overlap:
                continue
            if not self.blendshape_names:
                self.blendshape_names = [s.category_name for s in shapes]
            best_overlap = overlap
            best = Face(
                found, score, Landmarks(*_angles(np.asarray(matrix)), [s.score for s in shapes])
            )
        return best


def _square_crop(rgb: np.ndarray, box: Box, margin: float) -> tuple[np.ndarray, int, int]:
    """Square around the box, black where it leaves the image. Returns the crop
    and the position of its top-left corner in the image."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = box
    side = max(2, round(max(x1 - x0, y1 - y0) * (1 + 2 * margin)))
    left, top = round((x0 + x1 - side) / 2), round((y0 + y1 - side) / 2)
    crop = np.zeros((side, side, 3), np.uint8)
    cx0, cy0, cx1, cy1 = max(0, left), max(0, top), min(w, left + side), min(h, top + side)
    if cx1 > cx0 and cy1 > cy0:
        crop[cy0 - top : cy1 - top, cx0 - left : cx1 - left] = rgb[cy0:cy1, cx0:cx1]
    return crop, left, top


def _iou(a: Box, b: Box) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return w * h / (area - w * h)


def _angles(matrix: np.ndarray) -> tuple[float, float, float]:
    """Yaw, pitch, roll from the face-to-camera matrix (x right, y up, z toward
    the camera). The third column is the direction the face points."""
    r = matrix[:3, :3]
    r = r / np.linalg.norm(r, axis=0)
    x, y, z = r[:, 2]
    yaw = math.degrees(math.atan2(x, z))
    pitch = math.degrees(math.asin(np.clip(y, -1, 1)))
    roll = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    return yaw, pitch, roll
