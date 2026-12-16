"""MediaPipe Face Landmarker wrapper: image in, one Face per face out."""

import hashlib
import math
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Self

os.environ.setdefault("GLOG_minloglevel", "2")

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from .config import Config


class ModelError(Exception):
    pass


@dataclass
class Face:
    """One detected face. Box is x0, y0, x1, y1 as fractions of the image and can
    run past 0..1 when the face is cut off. Angles are degrees: positive yaw is
    toward the right of the image, positive pitch is up."""

    box: tuple[float, float, float, float]
    yaw: float
    pitch: float
    roll: float
    blendshapes: list[float]


def model_path(cfg: Config) -> Path:
    """Path to the landmarker model, downloading it on first use."""
    lm = cfg.landmarker
    path = cfg.models_dir / lm.model_url.rsplit("/", 1)[-1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {path.name} to {path.parent}")
        tmp = path.with_suffix(".part")
        try:
            urllib.request.urlretrieve(lm.model_url, tmp)
        except OSError as e:
            raise ModelError(f"could not download {lm.model_url}: {e}") from None
        digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
        if digest != lm.model_sha256:
            tmp.unlink()
            raise ModelError(f"{path.name} does not match model_sha256 in config.toml ({digest})")
        tmp.rename(path)
    return path


class FaceLandmarker:
    """Each image is handled on its own (no tracking between frames), so results
    do not depend on where a resumed run started."""

    def __init__(self, cfg: Config):
        lm = cfg.landmarker
        self._landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path(cfg))),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=lm.max_faces,
                min_face_detection_confidence=lm.min_detection_confidence,
                min_face_presence_confidence=lm.min_presence_confidence,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
        )
        self.blendshape_names: list[str] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self._landmarker.close()

    def detect(self, rgb: np.ndarray) -> list[Face]:
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self._landmarker.detect(image)
        faces = []
        for points, shapes, matrix in zip(
            result.face_landmarks,
            result.face_blendshapes,
            result.facial_transformation_matrixes,
            strict=True,
        ):
            if not self.blendshape_names:
                self.blendshape_names = [s.category_name for s in shapes]
            xs = [p.x for p in points]
            ys = [p.y for p in points]
            yaw, pitch, roll = _angles(np.asarray(matrix))
            faces.append(
                Face(
                    box=(min(xs), min(ys), max(xs), max(ys)),
                    yaw=yaw,
                    pitch=pitch,
                    roll=roll,
                    blendshapes=[s.score for s in shapes],
                )
            )
        return faces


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
