"""Writes tests/data: 80 seconds of made-up analysis records, in the format the
analysis pass stores. Every number comes from the formulas and the seeded random
generator below; nothing was measured on a real person.

    python tests/make_records.py
"""

import json
from pathlib import Path

import numpy as np

from headshots.landmarks import Landmarks
from headshots.tracks import FaceRecord, FrameRecord

DATA = Path(__file__).parent / "data"
FRAMES, FPS = 240, 3
NAMES = """_neutral browDownLeft browDownRight browInnerUp browOuterUpLeft browOuterUpRight cheekPuff
cheekSquintLeft cheekSquintRight eyeBlinkLeft eyeBlinkRight eyeLookDownLeft eyeLookDownRight
eyeLookInLeft eyeLookInRight eyeLookOutLeft eyeLookOutRight eyeLookUpLeft eyeLookUpRight eyeSquintLeft
eyeSquintRight eyeWideLeft eyeWideRight jawForward jawLeft jawOpen jawRight mouthClose mouthDimpleLeft
mouthDimpleRight mouthFrownLeft mouthFrownRight mouthFunnel mouthLeft mouthLowerDownLeft
mouthLowerDownRight mouthPressLeft mouthPressRight mouthPucker mouthRight mouthRollLower mouthRollUpper
mouthShrugLower mouthShrugUpper mouthSmileLeft mouthSmileRight mouthStretchLeft mouthStretchRight
mouthUpperUpLeft mouthUpperUpRight noseSneerLeft noseSneerRight""".split()
DEAD = {"_neutral", "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "eyeWideLeft", "eyeWideRight",
        "noseSneerLeft", "noseSneerRight"}  # fmt: skip


def make() -> list[FrameRecord]:
    rng = np.random.default_rng(1)
    t = np.arange(FRAMES) / FPS
    shapes = {n: rng.uniform(0, 0.005 if n in DEAD else 0.15, FRAMES) for n in NAMES}

    def both(name: str, values: np.ndarray) -> None:
        for side in ("Left", "Right"):
            shapes[name + side] = np.clip(values + rng.normal(0, 0.01, FRAMES), 0, 1)

    talking = (t % 20) < 12
    shapes["jawOpen"] = np.where(talking, rng.uniform(0, 0.5, FRAMES), 0.01)
    both("mouthSmile", 0.3 + np.where(talking, rng.uniform(-0.2, 0.3, FRAMES), 0))
    both("eyeBlink", np.where(rng.random(FRAMES) < 0.12, 0.6, 0.2))
    grin = (t > 35) & (t < 38)
    both("mouthSmile", np.where(grin, 0.9, shapes["mouthSmileLeft"]))
    both("mouthUpperUp", np.where(grin, 0.5, 0.02))

    yaw = 12 * np.sin(t / 5) + rng.normal(0, 2, FRAMES)
    yaw[200:215] += 35
    pitch = -8 + rng.normal(0, 2, FRAMES)
    sharp = rng.normal(200, 15, FRAMES)
    sharp[100:106] = 90
    frames = []
    for i in range(FRAMES):
        x, y = 800 + 20 * np.sin(t[i] / 3), 300 + 10 * np.cos(t[i] / 4)
        pose = [round(float(v), 2) for v in (yaw[i], pitch[i], 0)]
        measured = Landmarks(*pose, [round(float(shapes[n][i]), 4) for n in NAMES])
        faces = [FaceRecord(t[i], (x, y, x + 350, y + 480), 0.9, float(sharp[i]), measured)]
        if i % 60 == 30:  # a raised hand the detector took for a face
            faces.append(FaceRecord(t[i], (300, 500, 420, 640), 0.72, 80.0, None))
        frames.append(FrameRecord(float(t[i]), faces))
    frames[150].faces = []
    return frames


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    (DATA / "records.jsonl").write_text("".join(f.to_line() for f in make()))
    meta = {"frame_size": [1920, 1080], "blendshape_names": NAMES}
    (DATA / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
