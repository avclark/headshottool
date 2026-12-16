"""Stage 2: the single sequential pass that fills the analysis cache."""

import time
from collections.abc import Callable

from .config import Config
from .decode import next_interval, stream_frames
from .landmarks import FaceAnalyzer
from .probe import ProbeResult, VideoInfo
from .quality import sharpness
from .tracks import AnalysisCache, FaceRecord, FrameRecord


def analyze(
    info: VideoInfo,
    probe: ProbeResult,
    cfg: Config,
    analyzer: FaceAnalyzer,
    decoder: str,
    cache: AnalysisCache,
    last_t: float | None,
    progress: Callable[[float], None],
) -> None:
    """Analyze everything after last_t, the last record in the cache. Records reach the disk as
    they are made, so an interruption at any point loses at most a few frames."""
    fps = cfg.run.fps
    start_t = last_t or 0.0
    first = 0 if last_t is None else next_interval(last_t, fps)
    t = start_t
    decode_wait = face_time = 0.0
    started = mark = time.perf_counter()
    frames = stream_frames(info, cfg.decode, decoder, fps, probe.width, probe.height, first)
    meta = cache.meta
    meta.decoder = decoder
    out = cache.open_for_append()
    try:
        for i, (frame_t, rgb) in enumerate(frames, 1):
            got = time.perf_counter()
            decode_wait += got - mark
            record = _record(frame_t, rgb, info, analyzer)
            face_time += time.perf_counter() - got
            out.write(record.to_line().encode())
            if i % cfg.analysis.flush_every_frames == 0:
                out.flush()
            t = frame_t
            progress(t)
            mark = time.perf_counter()
        t = max(t, info.duration) if info.duration - t < cfg.analysis.short_read_warning_s else t
        meta.complete = True
    finally:
        frames.close()
        out.close()
        meta.blendshape_names = analyzer.blendshape_names or meta.blendshape_names
        meta.video_s += t - start_t
        meta.elapsed_s += time.perf_counter() - started
        meta.decode_wait_s += decode_wait
        meta.faces_s += face_time
        cache.save_meta()


def _record(t: float, rgb, info: VideoInfo, analyzer: FaceAnalyzer) -> FrameRecord:
    sx, sy = info.width / rgb.shape[1], info.height / rgb.shape[0]
    faces = []
    for f in analyzer.faces(rgb):
        x0, y0, x1, y1 = f.box
        box = (x0 * sx, y0 * sy, x1 * sx, y1 * sy)
        faces.append(FaceRecord(t, box, f.score, sharpness(rgb, f.box), f.landmarks))
    return FrameRecord(t, faces)
