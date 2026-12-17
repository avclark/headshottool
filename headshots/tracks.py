"""Face records and the on-disk cache.

Cache layout, one folder per source file (keyed on path, size, modified time):

    probe-<hash>.json      stage 1 result
    analysis-<hash>.json   settings, blendshape names, timing, complete flag
    analysis-<hash>.jsonl  one line per analyzed frame, appended as it is made
    windows-<hash>.jsonl   one line per moment measured at full resolution
    hands-<hash>.json      hand gesture per candidate frame

<hash> covers the settings that change the stored result, so editing a later
threshold never invalidates it and changing --fps does not mix two samplings.
"""

import hashlib
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from .landmarks import Box, Landmarks


@dataclass
class FaceRecord:
    """One face in one frame. Box is in source pixels and can run past the frame
    edge. Landmarks are None when a face was detected but could not be measured;
    it is still stored, because grouping needs to know the person was there."""

    t: float
    box: Box
    score: float
    sharpness: float
    landmarks: Landmarks | None  # blendshape order: AnalysisMeta.blendshape_names


@dataclass
class FrameRecord:
    """Every analyzed frame gets one, including frames with no face."""

    t: float
    faces: list[FaceRecord]

    def to_dict(self) -> dict:
        faces = [
            {
                "box": [round(v, 1) for v in f.box],
                "score": round(f.score, 3),
                "sharp": round(f.sharpness, 2),
                "pose": [round(v, 2) for v in (lm.yaw, lm.pitch, lm.roll)] if lm else None,
                "bs": [round(v, 4) for v in lm.blendshapes] if lm else None,
            }
            for f in self.faces
            for lm in [f.landmarks]
        ]
        return {"t": round(self.t, 6), "faces": faces}

    def to_line(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":")) + "\n"

    @classmethod
    def from_line(cls, line: str | bytes) -> "FrameRecord":
        return cls.from_dict(json.loads(line))

    @classmethod
    def from_dict(cls, d: dict) -> "FrameRecord":
        t = d["t"]
        faces = []
        for f in d["faces"]:
            lm = Landmarks(*f["pose"], f["bs"]) if f["pose"] else None
            faces.append(FaceRecord(t, tuple(f["box"]), f["score"], f["sharp"], lm))
        return cls(t, faces)


@dataclass
class FaceTrack:
    """One person's measured faces across one video, as parallel arrays in time
    order. Every stage after grouping works on this."""

    blendshape_names: list[str]
    frame_size: tuple[int, int]  # source width and height
    t: np.ndarray
    box: np.ndarray  # (n, 4), source pixels
    sharpness: np.ndarray
    yaw: np.ndarray
    pitch: np.ndarray
    roll: np.ndarray
    blendshapes: np.ndarray  # (n, 52)
    covered: np.ndarray  # overlaps another measured face in the same frame
    score: np.ndarray  # detector confidence; drops when something hides part of the face

    @classmethod
    def build(
        cls,
        records: list[FaceRecord],
        covered: list[bool],
        blendshape_names: list[str],
        frame_size: tuple[int, int],
    ) -> "FaceTrack":
        """Every record must have landmarks."""
        return cls(
            blendshape_names=blendshape_names,
            frame_size=frame_size,
            t=np.array([r.t for r in records]),
            box=np.array([r.box for r in records]).reshape(-1, 4),
            sharpness=np.array([r.sharpness for r in records]),
            yaw=np.array([r.landmarks.yaw for r in records]),
            pitch=np.array([r.landmarks.pitch for r in records]),
            roll=np.array([r.landmarks.roll for r in records]),
            blendshapes=np.array([r.landmarks.blendshapes for r in records]).reshape(
                -1, len(blendshape_names)
            ),
            covered=np.array(covered, dtype=bool),
            score=np.array([r.score for r in records]),
        )

    def __len__(self) -> int:
        return len(self.t)

    def only(self, i: int) -> "FaceTrack":
        """Just record i."""
        arrays = {name: getattr(self, name)[i : i + 1] for name in
                  ("t", "box", "sharpness", "yaw", "pitch", "roll", "blendshapes", "covered", "score")}  # fmt: skip
        return replace(self, **arrays)

    @property
    def height(self) -> np.ndarray:
        return self.box[:, 3] - self.box[:, 1]

    def shape(self, name: str) -> np.ndarray:
        """One blendshape over time."""
        return self.blendshapes[:, self.blendshape_names.index(name)]

    @property
    def blink(self) -> np.ndarray:
        """The more closed eye."""
        return np.maximum(self.shape("eyeBlinkLeft"), self.shape("eyeBlinkRight"))


@dataclass
class AnalysisMeta:
    settings: dict
    blendshape_names: list[str] = field(default_factory=list)
    complete: bool = False
    decoder: str = ""  # used by the most recent session
    # Totals over every session that contributed, for the speed report.
    video_s: float = 0.0
    elapsed_s: float = 0.0
    decode_wait_s: float = 0.0
    faces_s: float = 0.0


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:12]


def _write_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=1))
    tmp.replace(path)


class SourceCache:
    """Everything cached for one source file."""

    def __init__(self, cache_dir: Path, source: Path):
        source = source.resolve()
        st = source.stat()
        key = _digest([str(source), st.st_size, st.st_mtime_ns])
        self.dir = cache_dir / f"{source.stem}-{key}"
        self.dir.mkdir(parents=True, exist_ok=True)

    def load_probe(self, settings: dict) -> dict | None:
        path = self.dir / f"probe-{_digest(settings)}.json"
        return json.loads(path.read_text()) if path.exists() else None

    def save_probe(self, settings: dict, value: dict) -> None:
        _write_json(self.dir / f"probe-{_digest(settings)}.json", value)

    def windows(self, settings: dict) -> "WindowCache":
        return WindowCache(self.dir / f"windows-{_digest(settings)}.jsonl")

    def gestures(self, settings: dict) -> "GestureCache":
        return GestureCache(self.dir / f"hands-{_digest(settings)}.json")

    def analysis(self, settings: dict) -> "AnalysisCache":
        return AnalysisCache(self.dir / f"analysis-{_digest(settings)}", settings)


class AnalysisCache:
    def __init__(self, base: Path, settings: dict):
        self._meta_path = base.with_suffix(".json")
        self._records_path = base.with_suffix(".jsonl")
        if self._meta_path.exists():
            self.meta = AnalysisMeta(**json.loads(self._meta_path.read_text()))
        else:
            self.meta = AnalysisMeta(settings)

    def save_meta(self) -> None:
        _write_json(self._meta_path, asdict(self.meta))

    def frames(self) -> Iterator[FrameRecord]:
        if self._records_path.exists():
            with self._records_path.open("rb") as f:
                for line in f:
                    yield FrameRecord.from_line(line)

    def trim(self) -> float | None:
        """Drop a line left half-written by a killed run. Returns the timestamp
        of the last good record, or None if there are no records."""
        if not self._records_path.exists():
            return None
        good_end, last_t = 0, None
        with self._records_path.open("r+b") as f:
            for line in f:
                if not line.endswith(b"\n"):
                    break
                last_t = json.loads(line)["t"]
                good_end += len(line)
            f.truncate(good_end)
        return last_t

    def open_for_append(self):
        return self._records_path.open("ab")


class WindowCache:
    """Full-rate measurements around single moments, so a run with other thresholds
    does not decode the same second again."""

    def __init__(self, path: Path):
        self._path = path
        self._lines: dict[float, bytes] = {}
        if path.exists():
            for line in path.read_bytes().splitlines(keepends=True):
                if line.endswith(b"\n"):  # otherwise cut short by a killed run
                    self._lines[json.loads(line)["moment"]] = line

    def get(self, t: float) -> list[FrameRecord] | None:
        line = self._lines.get(round(t, 6))
        return [FrameRecord.from_dict(d) for d in json.loads(line)["frames"]] if line else None

    def put(self, t: float, frames: list[FrameRecord]) -> None:
        value = {"moment": round(t, 6), "frames": [f.to_dict() for f in frames]}
        line = (json.dumps(value, separators=(",", ":")) + "\n").encode()
        self._lines[value["moment"]] = line
        # Rewriting drops a half-written last line; the file is a few megabytes.
        tmp = self._path.with_suffix(".tmp")
        tmp.write_bytes(b"".join(self._lines.values()))
        tmp.replace(self._path)


class GestureCache:
    """Hand gesture per frame that was looked at, by timestamp."""

    def __init__(self, path: Path):
        self._path = path
        self._found: dict[str, str] = json.loads(path.read_text()) if path.exists() else {}

    def get(self, t: float) -> str | None:
        return self._found.get(f"{t:.6f}")

    def put(self, t: float, gesture: str) -> None:
        self._found[f"{t:.6f}"] = gesture

    def save(self) -> None:
        _write_json(self._path, self._found)
