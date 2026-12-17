"""All video decoding. Every read is an ffmpeg pipe, and every frame is
identified by its timestamp in seconds from the start of the file."""

import queue
import re
import shutil
import subprocess
import threading
import time
from collections import deque
from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np

from .config import DecodeConfig

if TYPE_CHECKING:
    from .probe import VideoInfo

HDR_TRANSFERS = {"smpte2084", "arib-std-b67"}

# Tolerance, as a fraction of one sampling interval, for a frame that sits
# exactly on an interval boundary but whose timestamp was rounded down.
_BOUNDARY_EPS = 0.001

# Shorter than any frame, longer than any rounding.
_SEEK_MARGIN_S = 0.002

DECODERS = ("software", "videotoolbox")

_SHOWINFO_PTS = re.compile(r"Parsed_showinfo.*\bpts:\s*(-?\d+)")


class DecodeError(Exception):
    pass


def missing_tools() -> list[str]:
    return [t for t in ("ffmpeg", "ffprobe") if shutil.which(t) is None]


def _input_args(info: "VideoInfo", decoder: str, seek: float) -> list[str]:
    args = ["ffmpeg", "-hide_banner", "-nostdin", "-nostats"]
    if decoder == "videotoolbox":
        args += ["-hwaccel", "videotoolbox"]
    if seek > 0:
        args += ["-ss", f"{seek:.6f}"]
    return args + ["-i", info.path, "-map", "0:v:0", "-an", "-sn", "-dn"]


def _to_rgb(info: "VideoInfo", cfg: DecodeConfig, width: int, height: int) -> str:
    """Filters that scale to width x height and convert to 8-bit RGB."""
    if info.color_transfer in HDR_TRANSFERS:
        return (
            f"zscale=w={width}:h={height}:t=linear:npl={cfg.hdr_peak_nits},format=gbrpf32le,"
            "zscale=p=bt709,tonemap=hable:desat=0,"
            "zscale=t=bt709:m=gbr:r=full,format=gbrp,format=rgb24"
        )
    # Untagged video would otherwise be read as BT.601, which shifts HD colors.
    matrix = ""
    if info.color_space in (None, "unknown"):
        matrix = ":in_color_matrix=" + ("bt709" if info.height >= 720 else "bt601")
    return f"scale={width}:{height}:flags=area{matrix},format=rgb24"


def read_frame(
    info: "VideoInfo", cfg: DecodeConfig, decoder: str, t: float, width: int = 0, height: int = 0
) -> np.ndarray | None:
    """The RGB frame at t, or the next one if none starts there. None if there is
    none. Full resolution unless a size is given."""
    width, height = width or info.width, height or info.height
    # Timestamps are rounded to a microsecond, so aim slightly early. Otherwise
    # ffmpeg would skip a frame whose timestamp was rounded up.
    cmd = _input_args(info, decoder, max(0.0, t - _SEEK_MARGIN_S)) + [
        "-loglevel", "error",
        "-vf", _to_rgb(info, cfg, width, height),
        "-frames:v", "1", "-f", "rawvideo", "pipe:1",
    ]  # fmt: skip
    out = subprocess.run(cmd, check=False, capture_output=True)
    size = width * height * 3
    if len(out.stdout) < size:
        if out.returncode != 0:
            raise DecodeError(out.stderr.decode(errors="replace").strip()[-800:])
        return None
    return np.frombuffer(out.stdout, np.uint8, size).reshape(height, width, 3)


def time_decoders(
    info: "VideoInfo", cfg: DecodeConfig, fps: float, width: int, height: int
) -> dict[str, float]:
    """Seconds each decoder needs for a stretch from the middle of the file, with
    the same sampling and scaling as the analysis pass. A decoder that fails is
    left out."""
    length = min(cfg.test_seconds, info.duration / 2)
    select = f"select='isnan(prev_selected_t)+gt(floor(t*{fps}),floor(prev_selected_t*{fps}))'"
    best: dict[str, float] = {}
    # Alternating rounds, so neither decoder alone profits from the file having
    # just been read from disk by the other.
    for _ in range(cfg.test_rounds):
        for decoder in DECODERS:
            cmd = _input_args(info, decoder, info.duration / 2)
            cmd[cmd.index("-i"):cmd.index("-i")] = ["-t", f"{length:.3f}"]
            cmd += ["-loglevel", "error", "-vf", f"{select},{_to_rgb(info, cfg, width, height)}",
                    "-fps_mode", "passthrough", "-f", "null", "-"]  # fmt: skip
            started = time.perf_counter()
            if subprocess.run(cmd, check=False, capture_output=True).returncode == 0:
                elapsed = time.perf_counter() - started
                best[decoder] = min(elapsed, best.get(decoder, elapsed))
    return best


def choose_decoder(cfg: DecodeConfig, times: dict[str, float]) -> str:
    if cfg.decoder != "auto":
        return cfg.decoder
    software = times.get("software", float("inf"))
    hardware = times.get("videotoolbox", float("inf"))
    return "videotoolbox" if hardware < software * (1 - cfg.hwaccel_min_gain) else "software"


def next_interval(t: float, fps: float) -> int:
    """Index of the first sampling interval after the one that contains t."""
    return int(np.floor(t * fps + _BOUNDARY_EPS)) + 1


def stream_frames(
    info: "VideoInfo",
    cfg: DecodeConfig,
    decoder: str,
    fps: float,
    width: int,
    height: int,
    first_interval: int = 0,
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (timestamp, RGB frame) for the first frame in each 1/fps interval.

    Intervals are counted from the start of the file, so a stream that starts
    at first_interval picks the same frames as one that ran from the beginning.
    Variable frame rates need no special handling: an interval with no frame in
    it is skipped, and the reported timestamp is always the frame's own.
    """
    # Seek to a whole second before the first wanted interval. A whole number
    # keeps the offset exact when it is added back to the timestamps.
    seek = max(0, int(first_interval / fps) - 1)
    pos = f"((t+{seek})*{fps}+{_BOUNDARY_EPS})"
    prev = f"((prev_selected_t+{seek})*{fps}+{_BOUNDARY_EPS})"
    select = f"gte({pos},{first_interval})*(isnan(prev_selected_t)+gt(floor({pos}),floor({prev})))"
    filters = ",".join([
        "settb=1/1000000",
        f"select='{select}'",
        _to_rgb(info, cfg, width, height),
        "showinfo=checksum=0",
    ])  # fmt: skip
    cmd = _input_args(info, decoder, seek) + [
        "-loglevel", "info", "-vf", filters,
        "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1",
    ]  # fmt: skip
    yield from _timed_frames(cmd, width, height, seek)


def stream_window(
    info: "VideoInfo", cfg: DecodeConfig, decoder: str, start: float, end: float
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (timestamp, RGB frame) for every frame from start to end, at full
    resolution."""
    seek = max(0, int(start))  # whole, for the same reason as above
    low, high = start - seek - _SEEK_MARGIN_S, end - seek + _SEEK_MARGIN_S
    filters = ",".join([
        "settb=1/1000000",
        f"select='between(t,{low:.6f},{high:.6f})'",
        _to_rgb(info, cfg, info.width, info.height),
        "showinfo=checksum=0",
    ])  # fmt: skip
    cmd = _input_args(info, decoder, seek)
    at = cmd.index("-i")
    cmd[at:at] = ["-t", f"{high + 0.1:.3f}"]  # stop reading soon after the last frame
    cmd += ["-loglevel", "info", "-vf", filters,
            "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"]  # fmt: skip
    yield from _timed_frames(cmd, info.width, info.height, seek)


def _timed_frames(
    cmd: list[str], width: int, height: int, seek: int
) -> Iterator[tuple[float, np.ndarray]]:
    """Run ffmpeg and pair each raw frame on stdout with its timestamp, which the
    showinfo filter prints to stderr."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    timestamps: queue.Queue[float | None] = queue.Queue()
    log: deque[str] = deque(maxlen=12)

    def read_log() -> None:
        for raw in proc.stderr:
            line = raw.decode(errors="replace").rstrip()
            if m := _SHOWINFO_PTS.search(line):
                timestamps.put(round(int(m.group(1)) / 1e6 + seek, 6))
            elif "Parsed_showinfo" not in line:
                log.append(line)
        timestamps.put(None)

    reader = threading.Thread(target=read_log, daemon=True)
    reader.start()
    size = width * height * 3
    try:
        while len(buf := proc.stdout.read(size)) == size:
            t = timestamps.get()
            if t is None:
                raise DecodeError("ffmpeg delivered a frame without a timestamp")
            yield t, np.frombuffer(buf, np.uint8).reshape(height, width, 3)
        if proc.wait() != 0:
            reader.join()
            raise DecodeError("ffmpeg failed:\n" + "\n".join(log))
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        reader.join()
        proc.stdout.close()
        proc.stderr.close()
