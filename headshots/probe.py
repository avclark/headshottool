"""Stage 1: file metadata, a quick face check, the analysis scale, and which
decoder is faster for this file."""

import json
import re
import subprocess
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from statistics import median

from .config import Config
from .decode import DecodeError, read_frame, time_decoders
from .landmarks import FaceAnalyzer


class ProbeError(Exception):
    pass


@dataclass
class VideoInfo:
    """Width and height are as displayed, after rotation."""

    path: str
    duration: float
    width: int
    height: int
    fps: float
    codec: str
    profile: str | None
    pix_fmt: str
    bit_depth: int
    rotation: int
    color_space: str | None
    color_transfer: str | None


@dataclass
class ProbeResult:
    frames_sampled: int
    frames_with_face: int
    people: int
    face_px: float  # median face height at source resolution
    scale: float
    width: int  # analysis size
    height: int
    decode_test: dict[str, float]  # seconds per decoder, see time_decoders


def read_info(path: str) -> VideoInfo:
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams",
           "-show_format", "-of", "json", path]  # fmt: skip
    out = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if out.returncode != 0:
        raise ProbeError(f"ffprobe could not read the file: {out.stderr.strip()[-400:]}")
    data = json.loads(out.stdout)
    if not data.get("streams"):
        raise ProbeError("no video stream")
    s = data["streams"][0]
    duration = float(data["format"].get("duration") or s.get("duration") or 0)
    if duration <= 0:
        raise ProbeError("the file does not state its duration")

    width, height = s["width"], s["height"]
    sar = s.get("sample_aspect_ratio", "1:1").split(":")
    if sar[0] not in ("0", sar[1]):  # non-square pixels
        width = round(width * int(sar[0]) / int(sar[1]))
    rotation = next((int(d["rotation"]) for d in s.get("side_data_list", []) if "rotation" in d), 0)
    if rotation % 180:
        width, height = height, width

    depth = re.search(r"p0?(9|10|12|14|16)(le|be)?$", s.get("pix_fmt", ""))
    rate = s.get("avg_frame_rate", "0/0")
    return VideoInfo(
        path=path,
        duration=duration,
        width=width,
        height=height,
        fps=0.0 if rate.endswith("/0") else float(Fraction(rate)),
        codec=s["codec_name"],
        profile=s.get("profile"),
        pix_fmt=s.get("pix_fmt", "unknown"),
        bit_depth=int(depth.group(1)) if depth else 8,
        rotation=rotation,
        color_space=s.get("color_space"),
        color_transfer=s.get("color_transfer"),
    )


def count_people(faces_per_frame: Iterable[int], min_presence: float) -> int:
    """Largest N such that N or more faces appear together in at least
    min_presence of the frames that have any face. An estimate until grouping."""
    counts = [n for n in faces_per_frame if n > 0]
    people = 0
    while counts and sum(n > people for n in counts) >= min_presence * len(counts):
        people += 1
    return people


def probe_faces(info: VideoInfo, cfg: Config, analyzer: FaceAnalyzer) -> ProbeResult:
    n = cfg.probe.sample_frames
    times = [info.duration * (i + 0.5) / n for i in range(n)]
    counts: list[int] = []
    heights: list[float] = []

    def read(t: float):
        try:
            return read_frame(info, cfg.decode, "software", t)
        except DecodeError:
            return None

    # One batch at a time, so only parallel_reads full-size frames are in memory.
    step = cfg.probe.parallel_reads
    with ThreadPoolExecutor(step) as pool:
        for i in range(0, n, step):
            for frame in pool.map(read, times[i : i + step]):
                if frame is None:
                    continue
                faces = analyzer.faces(frame)
                counts.append(len(faces))
                heights += [f.box[3] - f.box[1] for f in faces]
    if not counts:
        raise ProbeError("none of the sample frames could be decoded")
    if not heights:
        raise ProbeError(f"no face found in {len(counts)} sample frames")

    face_px = median(heights)
    scale = min(1.0, cfg.probe.target_face_px / face_px)
    width, height = _even(info.width * scale), _even(info.height * scale)
    return ProbeResult(
        frames_sampled=len(counts),
        frames_with_face=sum(c > 0 for c in counts),
        people=count_people(counts, cfg.probe.min_presence),
        face_px=face_px,
        scale=scale,
        width=width,
        height=height,
        decode_test=time_decoders(info, cfg.decode, cfg.run.fps, width, height),
    )


def _even(x: float) -> int:
    return max(2, round(x / 2) * 2)
