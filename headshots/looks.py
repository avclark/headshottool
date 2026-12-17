"""What a frame looks like, apart from how good it is. A look has four parts:
expression, gaze direction, head angle, and a hand near the face. Each part has a
measure, to tell how far two frames are apart, and a plain name, to count and label
looks. The names describe what the face does, not what the person feels."""

from dataclasses import dataclass, field, replace

import numpy as np

from .config import LooksConfig
from .scoring import Neutral, feature
from .tracks import FaceTrack

GAZES = ("to camera", "down", "up", "to the side")


@dataclass
class Looks:
    """Parallel arrays, one entry per frame."""

    shape: np.ndarray  # (n, 52) weighted deviation from the neutral face
    gaze: np.ndarray  # (n, 2) degrees right and up from the camera
    head: np.ndarray  # (n, 3) yaw, pitch, roll in degrees from the usual position
    strength: np.ndarray  # how pronounced the expression is, comparable within one name
    expression: list[str]
    gaze_name: list[str]
    head_name: list[str]
    hand: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.shape)

    def only(self, i) -> "Looks":
        """The frames with these indices."""
        i = np.atleast_1d(i)
        arrays = {n: getattr(self, n)[i] for n in ("shape", "gaze", "head", "strength")}
        names = {n: [getattr(self, n)[j] for j in i] for n in ("expression", "gaze_name", "head_name", "hand")}
        return replace(self, **arrays, **names)

    def with_hand(self, hand: str) -> "Looks":
        return replace(self, hand=[hand] * len(self))

    @classmethod
    def join(cls, parts: list["Looks"]) -> "Looks":
        arrays = {n: np.concatenate([getattr(p, n) for p in parts]) for n in ("shape", "gaze", "head", "strength")}
        names = {n: [v for p in parts for v in getattr(p, n)]
                 for n in ("expression", "gaze_name", "head_name", "hand")}  # fmt: skip
        return cls(**arrays, **names)

    def name(self, i: int) -> str:
        """Everything but the gaze, leaving out what is ordinary: "thoughtful, hand on
        chin". With the eyes to the side, a turned head goes without saying."""
        expression, hand, head = self.expression[i], self.hand[i], self.head_name[i]
        gaze = self.gaze_name[i]
        if expression in ("calm", "serious") and (gaze in ("up", "to the side") or hand not in ("", "hand raised")):
            expression = "thoughtful"
        if gaze == "to the side" and head == "head turned":
            head = ""
        return ", ".join(p for p in (expression, hand, head) if p)

    def title(self, i: int) -> str:
        """The whole look in words. Frames with the same title have the same look."""
        gaze = self.gaze_name[i]
        return self.name(i) + {"to camera": "", "to the side": ", looking aside"}.get(gaze, f", eyes {gaze}")


@dataclass
class LookSpace:
    """What is usual for one person in one video, and so what counts as different."""

    neutral: Neutral
    cfg: LooksConfig
    resting_blink: float
    blink_limit: float
    camera: tuple[float, float]  # gaze angles when the person looks at the camera
    usual_head: np.ndarray
    brow_pull: float = 0.0  # change of the vertical eye reading when the brows are fully up

    @classmethod
    def build(
        cls, track: FaceTrack, keep: np.ndarray, neutral: Neutral, blink_limit: float, cfg: LooksConfig
    ) -> "LookSpace":
        space = cls(neutral, cfg, float(np.median(track.blink)), blink_limit, (0.0, 0.0), np.zeros(3))
        space.brow_pull = space._find_brow_pull(track, keep)
        x, y = space._gaze_angles(track)[keep].T
        # Nobody looks above the lens for long, but many look at a screen below it.
        space.camera = float(np.median(x)), float(np.percentile(y, cfg.camera_percentile))
        space.usual_head = np.median(_head(track)[keep], axis=0)
        return space

    def describe(self, track: FaceTrack) -> Looks:
        """Looks without hands; those are only known for candidates."""
        gaze = self._gaze_angles(track) - self.camera
        head = _head(track) - self.usual_head
        names, strength = self._expressions(track)
        return Looks(self._shape(track), gaze, head, strength, names,
                     [self._gaze_name(x, y) for x, y in gaze],
                     [self._head_name(*angles) for angles in head], [""] * len(track))  # fmt: skip

    def openness(self, track: FaceTrack) -> np.ndarray:
        """1 at the person's resting eyes or wider, 0 at the blink limit."""
        span = max(self.blink_limit - self.resting_blink, 1e-6)
        return np.clip((self.blink_limit - track.blink) / span, 0, 1)

    def brow(self, shapes: np.ndarray) -> np.ndarray:
        """How far the brows are above neutral, 0 to 1."""
        n = self.neutral
        return np.maximum(n.raised(shapes, "browInnerUp"), n.raised(shapes, "browOuterUp"))

    def _shape(self, track: FaceTrack) -> np.ndarray:
        names = [feature(n) for n in track.blendshape_names]
        weights = np.array([self.cfg.weights.get(n, self.cfg.weights["other"]) for n in names])
        shape = (track.blendshapes - self.neutral.baseline) * weights * self.neutral.live
        # A lowered brow over narrowed eyes is a squint or the start of a blink.
        down = [i for i, n in enumerate(names) if n == "browDown"]
        rising = np.maximum(shape[:, down], 0)
        shape[:, down] += rising * (self.openness(track)[:, None] - 1)
        return shape

    def _gaze_angles(self, track: FaceTrack) -> np.ndarray:
        """Head angle plus eye angle, so eyes held on the camera while the head turns
        still count as looking at the camera."""
        look = track.shape
        right = (look("eyeLookOutLeft") + look("eyeLookInRight") - look("eyeLookInLeft") - look("eyeLookOutRight")) / 2
        up = _eyes_up(track) - self.brow_pull * self.brow(track.blendshapes)
        reach = self.cfg.eye_degrees
        return np.stack([track.yaw + reach * right, track.pitch + reach * up], axis=1)

    def _find_brow_pull(self, track: FaceTrack, keep: np.ndarray) -> float:
        """On some people raised brows make eyes that stay on the camera read as looking
        down. A straight-line fit over the person's own frames shows by how much, with
        head pitch in it because the eyes counter that too."""
        causes = np.stack([self.brow(track.blendshapes), track.pitch, np.ones(len(track))], axis=1)
        slope = np.linalg.lstsq(causes[keep], _eyes_up(track)[keep], rcond=None)[0][0]
        return float(np.clip(slope, -1, 0))

    def _gaze_name(self, right: float, up: float) -> str:
        c = self.cfg
        if abs(right) > c.gaze_side:
            return "to the side"
        return "up" if up > c.gaze_up else "down" if up < -c.gaze_down else "to camera"

    def _head_name(self, yaw: float, pitch: float, roll: float) -> str:
        c = self.cfg
        turns = {"head turned": abs(yaw) / c.head_turned, "head tilted": abs(roll) / c.head_tilted,
                 "chin up": pitch / c.chin_up, "chin down": -pitch / c.chin_down}  # fmt: skip
        most = max(turns, key=turns.get)
        return most if turns[most] > 1 else ""

    def _expressions(self, track: FaceTrack) -> tuple[list[str], np.ndarray]:
        """The first expression in this list whose conditions hold, and how strong it
        is. "Raised" is above the person's own neutral face, from 0 to 1."""
        c, shapes, n = self.cfg, track.blendshapes, self.neutral
        smile = n.raised(shapes, "mouthSmile")
        brow = self.brow(shapes)
        frown = n.raised(shapes, "browDown") * self.openness(track)
        press = np.max([n.raised(shapes, f) for f in ("mouthPress", "mouthRollLower", "mouthShrugLower")], axis=0)
        uneven = np.abs((track.shape("browOuterUpLeft") - track.shape("browOuterUpRight"))
                        - np.subtract(*self._brow_baseline()))  # fmt: skip
        teeth, jaw = n.level(shapes, "mouthUpperUp"), n.level(shapes, "jawOpen")
        grin = (smile >= c.smile) & (teeth >= c.teeth)
        opened = jaw >= c.mouth_open
        # On a turned head the far brow is a guess.
        straight = np.abs(track.yaw - self.usual_head[0]) <= c.head_turned
        tests = [
            ("laughing", grin & (jaw >= c.laugh_open), smile + teeth + jaw),
            ("big smile", grin, smile + teeth),
            ("surprised", (brow >= c.brow_up) & (jaw >= c.laugh_open) & (smile < c.smile), brow + jaw),
            ("skeptical", (uneven >= c.brow_uneven) & (smile < c.smile) & straight & ~opened, uneven),
            ("raised brows", brow >= c.brow_up, brow),
            ("open smile", (smile >= c.smile) & opened, smile + jaw),
            ("calm smile", smile >= c.smile, smile),
            ("pressed lips", press >= c.lips_pressed, press),
            ("stern", frown >= c.brow_down, frown),
            ("talking", opened, -jaw),
            ("serious", (n.level(shapes, "mouthSmile") <= c.no_smile) & (np.maximum(frown, press) >= c.stern),
             np.maximum(frown, press)),
        ]
        picked = np.select([t for _, t, _ in tests], range(len(tests)), default=len(tests))
        names = [*[name for name, _, _ in tests], "calm"]
        strengths = np.array([*[s for _, _, s in tests], -np.abs(self._shape(track)).sum(axis=1)])
        return [names[i] for i in picked], strengths[picked, np.arange(len(track))]

    def _brow_baseline(self) -> tuple[float, float]:
        n = self.neutral
        return tuple(n.baseline[n.names.index(f"browOuterUp{side}")] for side in ("Left", "Right"))


def _eyes_up(track: FaceTrack) -> np.ndarray:
    look = track.shape
    return (look("eyeLookUpLeft") + look("eyeLookUpRight") - look("eyeLookDownLeft") - look("eyeLookDownRight")) / 2


def _head(track: FaceTrack) -> np.ndarray:
    return np.stack([track.yaw, track.pitch, track.roll], axis=1)


def similarity(looks: Looks, to: Looks, cfg: LooksConfig) -> np.ndarray:
    """(len(looks),) how alike each one is to the single look given: 1 is the same, 0 is
    clearly different in one part or somewhat different in several."""
    parts = [
        np.linalg.norm(looks.shape - to.shape[0], axis=1) / cfg.expression_scale,
        np.linalg.norm(looks.gaze - to.gaze[0], axis=1) / cfg.gaze_scale,
        np.linalg.norm(looks.head - to.head[0], axis=1) / cfg.head_scale,
        np.array([h != to.hand[0] for h in looks.hand]) * cfg.hand_difference,
    ]
    return np.maximum(0, 1 - np.linalg.norm(parts, axis=0))
