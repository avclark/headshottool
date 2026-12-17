"""Command line: arguments, the per-file loop, progress, and the summary."""

import argparse
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import median

from tqdm import tqdm

from .config import Config, ConfigError, load_config
from .decode import DecodeError, choose_decoder, missing_tools


def parse_args(cfg: Config, argv: list[str] | None) -> argparse.Namespace:
    run = cfg.run
    p = argparse.ArgumentParser(
        prog="headshots",
        description="Pick the best headshot frames of each person in one or more videos.",
        epilog="Build step 3: picks are written for files with one person and ranked by local "
        "scores. Files with several people (step 4) and vision-model ranking (step 5) come later.",
    )
    p.add_argument("videos", nargs="+", type=Path, metavar="video")
    p.add_argument("--out", default=run.out, help=f"output folder (default {run.out})")
    p.add_argument("--count", type=_positive_int, default=run.count,
                   help=f"headshots per person (default {run.count})")  # fmt: skip
    p.add_argument("--people", type=_positive_int, default=run.people or None,
                   help="people in the file (default: work it out)")  # fmt: skip
    p.add_argument("--fps", type=_positive_float, default=run.fps,
                   help=f"frames analyzed per second of video (default {run.fps:g})")  # fmt: skip
    p.add_argument("--selection", choices=("variety", "score"), default=run.selection,
                   help="variety: as many different looks as possible; score: the most "
                   f"expressive moments (default {run.selection})")  # fmt: skip
    p.add_argument("--variety-strength", type=_share, default=run.variety_strength, metavar="0-1",
                   help="how strongly variety avoids looks already chosen "
                   f"(default {run.variety_strength:g})")  # fmt: skip
    p.add_argument("--no-vlm", action="store_true", help="rank with local scores only (the only ranking so far)")
    p.add_argument("--candidates", type=_positive_int,
                   help="moments per person refined at full resolution "
                   f"(default {cfg.looks.candidates} for variety, {run.candidates} for score)")  # fmt: skip
    p.add_argument("--format", choices=("png", "jpg"), default=run.format,
                   help=f"image format (default {run.format})")  # fmt: skip
    p.add_argument("--debug", action="store_true", 
                   help="write the expressiveness curve, peak frames, candidates, and rejection counts")
    return p.parse_args(argv)


def _positive_int(s: str) -> int:
    if (v := int(s)) <= 0:
        raise argparse.ArgumentTypeError("must be above 0")
    return v


def _positive_float(s: str) -> float:
    if not 0 < (v := float(s)) < float("inf"):
        raise argparse.ArgumentTypeError("must be above 0")
    return v


def _share(s: str) -> float:
    if not 0 <= (v := float(s)) <= 1:
        raise argparse.ArgumentTypeError("must be from 0 to 1")
    return v


def main(argv: list[str] | None = None) -> int:
    try:
        cfg = load_config()
    except ConfigError as e:
        return _fail(str(e))
    args = parse_args(cfg, argv)
    cfg.run.fps, cfg.run.count, cfg.run.out = args.fps, args.count, args.out
    cfg.run.selection, cfg.run.variety_strength = args.selection, args.variety_strength
    usual = cfg.looks.candidates if args.selection == "variety" else cfg.run.candidates
    cfg.run.candidates, cfg.run.format = max(args.candidates or usual, args.count), args.format
    if missing := missing_tools():
        return _fail(f"{' and '.join(missing)} not found. Install with: brew install ffmpeg")

    # Imported here so --help and argument errors do not wait for MediaPipe.
    from .landmarks import FaceAnalyzer
    from .models import ModelError
    from .probe import ProbeError

    failed = 0
    try:
        with FaceAnalyzer(cfg) as analyzer:
            for video in args.videos:
                try:
                    process(video, cfg, args.people, args.debug, args.no_vlm, analyzer)
                except (OSError, ProbeError, DecodeError) as e:
                    _fail(f"{video}: {e}")
                    failed += 1
    except ModelError as e:
        return _fail(str(e))
    except KeyboardInterrupt:
        print("\nInterrupted. Run the same command again to resume.", file=sys.stderr)
        return 130
    return 1 if failed else 0


def _fail(message: str) -> int:
    print(f"headshots: {message}", file=sys.stderr)
    return 1


def process(
    video: Path, cfg: Config, people: int | None, debug: bool, no_vlm: bool, analyzer
) -> None:
    from .analyze import analyze
    from .probe import ProbeResult, VideoInfo, count_people, probe_faces, read_info
    from .tracks import SourceCache

    started = time.perf_counter()
    cache = SourceCache(cfg.cache_dir, video)

    faces = {"detector": asdict(cfg.detector), "landmarker": asdict(cfg.landmarker)}
    probe_settings = {
        "sample_frames": cfg.probe.sample_frames,
        "target_face_px": cfg.probe.target_face_px,
        "min_presence": cfg.probe.min_presence,
        "faces": faces,
    }
    if saved := cache.load_probe(probe_settings):
        info, probe = VideoInfo(**saved["info"]), ProbeResult(**saved["probe"])
    else:
        print(f"{video.name}: probing")
        info = read_info(str(video.resolve()))
        probe = probe_faces(info, cfg, analyzer)
        cache.save_probe(probe_settings, {"info": asdict(info), "probe": asdict(probe)})

    decoder = choose_decoder(cfg.decode, probe.decode_test)
    analysis = cache.analysis(
        {"fps": cfg.run.fps, "width": probe.width, "height": probe.height, "faces": faces}
    )
    cached = analysis.meta.complete
    if not cached:
        last_t = analysis.trim()
        resumed_at = last_t or 0.0
        if resumed_at:
            print(f"{video.name}: resuming at {_clock(resumed_at)}")
        with tqdm(
            total=info.duration,
            initial=resumed_at,
            desc=video.name,
            bar_format="{desc} {percentage:3.0f}%|{bar}| {postfix} [{elapsed} elapsed, {remaining} left]",
        ) as bar:
            begin = time.perf_counter()

            def progress(t: float) -> None:
                speed = (t - resumed_at) / (time.perf_counter() - begin)
                bar.set_postfix_str(f"{speed:.1f}x real time", refresh=False)
                bar.update(t - bar.n)

            analyze(info, probe, cfg, analyzer, decoder, analysis, last_t, progress)

    # Streamed, so a long file does not load every blendshape to print totals.
    per_frame: Counter[int] = Counter()
    heights: list[float] = []
    measured = 0
    last_t = 0.0
    for frame in analysis.frames():
        per_frame[len(frame.faces)] += 1
        heights += [f.box[3] - f.box[1] for f in frame.faces]
        measured += sum(f.landmarks is not None for f in frame.faces)
        last_t = frame.t
    seen = count_people(per_frame.elements(), cfg.probe.min_presence)

    frames = per_frame.total()
    meta = analysis.meta
    other = max(0.0, meta.elapsed_s - meta.decode_wait_s - meta.faces_s)
    bottleneck = "decoding" if meta.decode_wait_s > meta.faces_s else "finding and measuring faces"
    rows = [
        ("Source", (f"{info.width}x{info.height} {info.codec} ({info.profile}), {info.bit_depth}-bit, "
                   f"{info.fps:.2f} fps, {_clock(info.duration)}")),
        ("Typical face", (f"{probe.face_px:.0f} px tall at source "
                         f"(face in {probe.frames_with_face} of {probe.frames_sampled} probe frames)")),
        ("Analysis scale", f"{probe.scale:.3f} -> {probe.width}x{probe.height}"),
        ("People found", f"{seen}" + (f" (--people {people})" if people else "")),
        ("Frames analyzed", f"{frames} at {cfg.run.fps:g} per second"),
        ("Faces per frame", ", ".join(f"{n}: {c}" for n, c in sorted(per_frame.items()))),
        ("Median face", f"{median(heights):.0f} px tall at source" if heights else "none"),
        ("Landmarks", f"{measured} of {len(heights)} faces measured"),
        ("Decoder", f"{meta.decoder} ({_why(cfg, probe.decode_test)})"),
        ("Speed", (f"{meta.video_s / meta.elapsed_s:.1f}x real time; limited by {bottleneck} "
                  f"(waiting on decode {meta.decode_wait_s:.0f}s, faces {meta.faces_s:.0f}s, "
                  f"other {other:.0f}s)")),
    ]  # fmt: skip
    print(f"\n{video.name}")
    for label, value in rows:
        print(f"  {label:<16} {value}")
    if info.duration - last_t > cfg.analysis.short_read_warning_s:
        print(f"  WARNING: decoding stopped at {_clock(last_t)}, before the end of the file")
    if people and people != seen:
        print(f"  WARNING: --people {people} was given, but {seen} seen together")
    if (people or seen) == 1:
        windows = cache.windows({"faces": faces, "refine": asdict(cfg.refine)})
        gestures = cache.gestures({"faces": faces, "refine": asdict(cfg.refine), "hands": asdict(cfg.hands)})
        pick_headshots(video, info, decoder, cfg, analysis, windows, debug, no_vlm, analyzer, gestures)
    else:
        print("  No picks: files with several people need grouping (build step 4)")
    print(f"  Elapsed          {time.perf_counter() - started:.1f}s"
          + (" (analysis read from cache)" if cached else "") + "\n")  # fmt: skip


def pick_headshots(
    video: Path, info, decoder: str, cfg: Config, analysis, windows, debug: bool, no_vlm: bool, analyzer,
    gestures=None,
) -> None:  # fmt: skip
    """Stages 4 to 8 for a file with one person."""
    import numpy as np

    from .debug import rejection_lines, write_debug
    from .grouping import isolated_track
    from .output import look_lines, write_candidates, write_picks
    from .quality import reject_with_relaxation
    from .refine import best_frame, measure_windows, rank, sharp_enough
    from .scoring import score
    from .selection import diversify, find_peaks, flattest, pick_final, usable_curve
    from .variety import add_hands, best_like, build_pool, candidate_moments, pick_varied, rate

    folder = Path(cfg.run.out) / video.stem
    track = isolated_track(
        analysis.frames(), analysis.meta.blendshape_names, (info.width, info.height)
    )
    if not len(track):
        print("  No picks: no face could be measured")
        return
    if (typical := np.median(track.height)) < cfg.output.soft_face_px:
        print(f"  WARNING: the typical face is {typical:.0f} px tall, so headshots will look soft enlarged")
    rejection = reject_with_relaxation(track, cfg.rejection, cfg.run.count)
    print(f"\n  Rejection, {len(track)} measured faces, yaw limit {rejection.yaw_limit:g} degrees, "
          f"blink limit {rejection.blink_limit:.3f}")  # fmt: skip
    for line in rejection_lines(track, rejection):
        print(f"    {line}")
    if not rejection.keep.any():
        print("  No picks: every frame was rejected")
        return
    scores = score(track, rejection.keep, cfg.scoring)
    curve = usable_curve(track.t, scores.expressiveness, rejection.keep, cfg.peaks.smooth_s)
    peaks = find_peaks(track.t, curve, cfg.peaks.min_gap_s)
    pool = build_pool(track, rejection, scores, cfg)
    varied = cfg.run.selection == "variety"
    if varied:
        print(f"  Usable frames    {pool.usable.sum()}, after leaving out "
              f"{rejection.keep.sum() - pool.usable.sum()} with a mid-word mouth or something in front of the face")  # fmt: skip
        if not pool.usable.any():
            print("  No picks: every frame left was mid-word or hidden")
            return
        starts = sorted(candidate_moments(pool, cfg.run.candidates, cfg.peaks.min_gap_s, cfg))
    else:
        print(f"  Peaks            {len(peaks)}, at least {cfg.peaks.min_gap_s:g}s apart")
        # Group by the channels that count, not by where the person looks.
        counted = scores.neutral.weights > 0
        chosen = diversify(track.t[peaks], curve[peaks], track.blendshapes[peaks][:, counted],
                           cfg.run.candidates, cfg.peaks.min_gap_s, cfg.variety)  # fmt: skip
        starts = sorted(peaks[chosen])
    moments = [(float(track.t[i]), tuple(track.box[i])) for i in starts]
    measured = tqdm(
        measure_windows(moments, info, cfg, decoder, analyzer, windows),
        total=len(moments), desc="  refining", leave=False,
    )  # fmt: skip
    if varied:
        found = [best_like(i, box, frames, pool, rejection, cfg)
                 for i, (_, box, frames) in zip(starts, measured, strict=True)]  # fmt: skip
    else:
        found = [best_frame(*window, track, rejection, scores, cfg) for window in measured]
    with_frame = [c for c in found if c]
    lost = len(found) - len(with_frame)
    candidates = sharp_enough(with_frame, cfg.rejection.min_sharpness_ratio) if with_frame else []
    blurred = len(with_frame) - len(candidates)
    print(f"  Candidates       {len(candidates)} refined at full resolution"
          + (f"; {lost} more had no usable frame, mostly blinks" if lost else "")
          + (f"; {blurred} more were blurred" if blurred else ""))  # fmt: skip
    if not candidates:
        print("  No picks: no candidate had a usable frame at full resolution")
        return
    if varied:
        rate(candidates, pool, cfg)
        if gestures is not None:
            add_hands(candidates, info, decoder, cfg, gestures)
        picks = pick_varied(candidates, cfg.run.count, cfg.peaks.min_gap_s, cfg)
    else:
        rank(candidates, track, rejection, scores, cfg)
        final = np.array([c.final for c in candidates])
        shapes = np.array([c.frame.blendshapes[0, counted] for c in candidates])
        picked = pick_final(np.array([c.t for c in candidates]), final, shapes,
                            cfg.run.count, cfg.peaks.min_gap_s, cfg.variety)  # fmt: skip
        picks = [candidates[i] for i in picked]
        for pick in picks:  # only to name them
            pick.look = pool.space.describe(pick.frame)
        if gestures is not None:
            add_hands(picks, info, decoder, cfg, gestures)
    write_picks(folder, info, decoder, cfg, picks)
    print(f"  Picks            {len(picks)}, selected for {cfg.run.selection}, in {folder}")
    if len(picks) < cfg.run.count:
        limit = f", with no more than {cfg.looks.max_per_look} of one look" if varied else ""
        print(f"  WARNING: {cfg.run.count} were asked for, but only {len(picks)} usable moments are "
              f"at least {cfg.peaks.min_gap_s:g}s apart{limit}")  # fmt: skip
    for line in look_lines(picks):
        print(f"  {line}")
    if not no_vlm:
        print("  Note: vision-model ranking is not built yet (step 5), same result as --no-vlm")
    print(f"  Contact sheet    {folder / 'contact_sheet.jpg'}")
    if debug:
        d = cfg.debug
        neutral = flattest(track.t, curve, d.neutral_window_s, d.neutral_min_usable, d.neutral)
        write_debug(
            folder / "debug", info, decoder, cfg, track, rejection, scores, curve, peaks, neutral
        )
        write_candidates(folder / "debug" / "candidates.jpg", info, decoder, cfg, candidates, picks)
        print(f"  Debug files      {folder / 'debug'}")


def _why(cfg: Config, times: dict[str, float]) -> str:
    test = ", ".join(f"{name} {s:.1f}s" for name, s in times.items())
    chosen = "picked by timing" if cfg.decode.decoder == "auto" else "set in config.toml"
    return f"{chosen}; probe test: {test}"


def _clock(s: float) -> str:
    s = int(s)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"
