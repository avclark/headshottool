"""Images and numbers for tuning, written with --debug."""

from itertools import pairwise
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import Config
from .decode import read_frame
from .probe import VideoInfo
from .quality import Rejection
from .scoring import Scores
from .tracks import FaceTrack

PERCENTILES = (1, 5, 25, 50, 75, 95, 99)


def clock(s: float) -> str:
    s = int(s)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"


def write_debug(
    folder: Path,
    info: VideoInfo,
    decoder: str,
    cfg: Config,
    track: FaceTrack,
    rejection: Rejection,
    scores: Scores,
    curve: np.ndarray,
    peaks: np.ndarray,
    neutral: np.ndarray,
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    shown = peaks[: cfg.debug.peaks]
    _curve(folder / "curve.png", info, track, curve, peaks, shown, neutral)
    _pose(folder / "pose.png", track, rejection, cfg)
    _peaks(folder / "peaks.jpg", info, decoder, cfg, track, scores, curve, shown, neutral)
    _blink(folder / "blink.jpg", info, decoder, cfg, track, rejection)
    text = report(track, rejection, scores, peaks, curve, cfg)
    (folder / "report.txt").write_text(text + "\n")


def rejection_lines(track: FaceTrack, rejection: Rejection) -> list[str]:
    n = len(track)
    lines = [f"{'rule':<10} {'fails':>6} {'share':>6} {'only this rule':>15}"]
    for name, mask in rejection.reasons.items():
        lines.append(f"{name:<10} {mask.sum():>6} {mask.mean():>6.1%} {rejection.only(name):>15}")
    kept = int(rejection.keep.sum())
    lines.append(f"{'rejected':<10} {n - kept:>6} {1 - kept / n:>6.1%}")
    lines.append(f"{'kept':<10} {kept:>6} {kept / n:>6.1%}")
    return lines


def report(
    track: FaceTrack,
    rejection: Rejection,
    scores: Scores,
    peaks: np.ndarray,
    curve: np.ndarray,
    cfg: Config,
) -> str:
    lines = ["REJECTION (a frame can fail several rules)"]
    lines += rejection_lines(track, rejection)
    lines += ["", f"final yaw limit: {rejection.yaw_limit:g} degrees",
              f"blink limit: {rejection.blink_limit:.3f} (resting level {np.median(track.blink):.3f})", "", "DISTRIBUTION, all measured faces"]
    lines.append(f"{'percentile':<12}" + "".join(f"{p:>8}" for p in PERCENTILES))
    rows = {"yaw": track.yaw, "pitch": track.pitch, "blink": track.blink,
            "sharpness": track.sharpness, "face px": track.height}  # fmt: skip
    for name, values in rows.items():
        lines.append(f"{name:<12}" + "".join(f"{v:>8.2f}" for v in np.percentile(values, PERCENTILES)))
    lines += ["", f"EXCLUDED BLENDSHAPES (5th to 95th percentile range under {cfg.scoring.min_live_range:g})"]
    lines.append(", ".join(scores.neutral.excluded) or "none")
    lines += ["", f"PEAKS ({len(peaks)}, highest first): smoothed score, local final score, main movements"]
    for i in peaks:
        lines.append(f"{clock(track.t[i])} {curve[i]:6.2f} {scores.final[i]:5.2f}  {_drivers(track, scores, i)}")
    return "\n".join(lines)


def _drivers(track: FaceTrack, scores: Scores, i: int, count: int = 3) -> str:
    top = np.argsort(-scores.contributions[i])[:count]
    return ", ".join(f"{track.blendshape_names[j]} {scores.contributions[i, j]:.1f}" for j in top)


def _curve(path, info, track, curve, peaks, shown, neutral) -> None:
    t = track.t / 60
    fig, ax = plt.subplots(figsize=(22, 6), dpi=110)
    for start, end in _rejected_stretches(track.t, np.isnan(curve)):
        ax.axvspan(start / 60, end / 60, color="#d9d9d9", lw=0)
    ax.plot(t, curve, color="#1f5fa8", lw=0.9)
    ax.plot(t[peaks], curve[peaks], "o", color="#e08a1e", ms=4, label="peak")
    ax.plot(t[shown], curve[shown], "o", color="#c62828", ms=7, label="peak shown in peaks.jpg")
    ax.plot(t[neutral], curve[neutral], "s", color="#2e7d32", ms=7, label="neutral shown in peaks.jpg")
    for i in shown:
        ax.annotate(clock(track.t[i])[2:], (t[i], curve[i]), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=8)  # fmt: skip
    ax.axvspan(np.nan, np.nan, color="#d9d9d9", label="rejected or no face")
    ax.set(xlim=(0, info.duration / 60), xlabel="minutes", ylabel="expressiveness, smoothed",
           title=Path(info.path).name)  # fmt: skip
    ax.xaxis.set_major_locator(plt.MultipleLocator(max(1, round(info.duration / 60 / 15))))
    ax.margins(y=0.12)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _rejected_stretches(t: np.ndarray, rejected: np.ndarray) -> list[tuple[float, float]]:
    """Runs of rejected samples, reaching halfway to their neighbours. A hole in
    the samples (no face) counts as rejected too."""
    step = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
    runs: list[tuple[float, float]] = []
    for when, bad in zip(t, rejected, strict=True):
        if bad:
            runs.append((when - step / 2, when + step / 2))
    for a, b in pairwise(t):
        if b - a > 1.5 * step:
            runs.append((a + step / 2, b - step / 2))
    merged: list[tuple[float, float]] = []
    for start, end in sorted(runs):
        if merged and start <= merged[-1][1] + step / 10:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _pose(path, track, rejection, cfg) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), dpi=110)
    limits = (rejection.yaw_limit, cfg.rejection.max_pitch)
    for ax, name, values, limit in zip(axes, ("yaw", "pitch"), (track.yaw, track.pitch), limits, strict=True):
        ax.hist(values, bins=np.arange(-90, 91, 2), color="#1f5fa8")
        for x in (-limit, limit):
            ax.axvline(x, color="#c62828", ls="--")
        low, high = min(values.min(), -limit) - 5, max(values.max(), limit) + 5
        ax.set(xlabel=f"{name}, degrees (dashed: limit)", ylabel="samples", xlim=(low, high))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _peaks(path, info, decoder, cfg, track, scores, curve, shown, neutral) -> None:
    width = cfg.debug.tile_px
    height = round(width * info.height / info.width / 2) * 2
    tiles = []
    for rank, i in enumerate(shown, 1):
        image = read_frame(info, cfg.decode, decoder, track.t[i], width, height)
        title = f"#{rank}  {clock(track.t[i])}  score {curve[i]:.2f}"
        tiles.append((image, title, _drivers(track, scores, i)))
    for i in neutral:
        image = read_frame(info, cfg.decode, decoder, track.t[i], width, height)
        tiles.append((image, f"NEUTRAL  {clock(track.t[i])}  score {curve[i]:.2f}", ""))
    _grid(path, tiles, (width, height), columns=4)


def _blink(path, info, decoder, cfg, track, rejection) -> None:
    """Faces that pass every other rule, so only the eyes differ. One per target
    value, spread evenly over the range."""
    d = cfg.debug
    others = [m for name, m in rejection.reasons.items() if name != "blink"]
    usable = np.flatnonzero(~np.any(others, axis=0))
    chosen: list[int] = []
    for target in np.linspace(d.blink_from, d.blink_to, d.blink_crops):
        left = [i for i in usable if i not in chosen]
        if left:
            chosen.append(min(left, key=lambda i: abs(track.blink[i] - target)))
    tiles, colors = [], []
    for i in sorted(chosen, key=lambda i: track.blink[i]):
        frame = read_frame(info, cfg.decode, decoder, track.t[i])
        crop = None
        if frame is not None:
            x0, y0, x1, y1 = track.box[i]
            half = max(x1 - x0, y1 - y0) * 0.55
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            box = (int(cx - half), int(cy - half), int(cx + half), int(cy + half))
            crop = np.asarray(Image.fromarray(frame).crop(box).resize((d.crop_px, d.crop_px)))
        kept = track.blink[i] <= rejection.blink_limit
        tiles.append((crop, f"blink {track.blink[i]:.2f}  {'kept' if kept else 'REJECTED'}", clock(track.t[i])))
        colors.append("#2e7d32" if kept else "#c62828")
    heading = (f"Cutoff {rejection.blink_limit:.3f} (resting level {np.median(track.blink):.3f}). "
               "Green is kept, red is rejected.")  # fmt: skip
    _grid(path, tiles, (d.crop_px, d.crop_px), 4, heading, colors)


def _grid(path, tiles, size, columns, heading="", colors=()) -> None:
    """Images in rows, each with a title and a smaller second line underneath, and
    optionally a heading over all of them and a colored frame around each."""
    if not tiles:
        return
    w, h = size
    bar, top = 46, 40 if heading else 0
    rows = -(-len(tiles) // columns)
    sheet = Image.new("RGB", (columns * (w + 8) + 8, top + rows * (h + bar + 8) + 8), "white")
    draw = ImageDraw.Draw(sheet)
    big, small = ImageFont.load_default(20), ImageFont.load_default(13)
    draw.text((10, 10), heading, "black", big)
    for n, (image, title, detail) in enumerate(tiles):
        x, y = 8 + n % columns * (w + 8), top + 8 + n // columns * (h + bar + 8)
        if image is not None:
            sheet.paste(Image.fromarray(image), (x, y))
        if colors:
            draw.rectangle((x - 3, y - 3, x + w + 2, y + h + 2), outline=colors[n], width=6)
        draw.text((x + 2, y + h + 2), title, "black", big)
        draw.text((x + 2, y + h + 27), detail, "#555555", small)
    sheet.save(path, quality=92)
