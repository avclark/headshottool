"""Stage 8: full frames, crops, contact sheet, and picks.json."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import Config, OutputConfig
from .decode import DecodeError, read_frame
from .landmarks import Box
from .probe import VideoInfo
from .refine import Candidate
from .tracks import FaceTrack


def write_picks(
    folder: Path, info: VideoInfo, decoder: str, cfg: Config, picks: list[Candidate]
) -> None:
    """Picks are in rank order. Files from an earlier run into the folder are
    replaced, not added to."""
    folder.mkdir(parents=True, exist_ok=True)
    _remove_earlier(folder)
    entries, tiles = [], []
    for n, pick in enumerate(picks, 1):
        frame = _read(info, decoder, cfg, pick.t)
        crop = head_and_shoulders(frame, tuple(pick.frame.box[0]), cfg.output.crop_padding)
        name = f"{n:02d}_{timestamp(pick.t).replace(':', '-')}"
        files = {"frame": f"{name}.{cfg.run.format}", "crop": f"{name}_crop.{cfg.run.format}"}
        _save(folder / files["frame"], frame, cfg.output)
        _save(folder / files["crop"], crop, cfg.output)
        entries.append(_entry(n, pick, files, cfg.output.top_blendshapes))
        tiles.append((crop, f"#{n}  {timestamp(pick.t)}"))
    _save(folder / "contact_sheet.jpg", contact_sheet(tiles, cfg.output), cfg.output)
    result = {"source": Path(info.path).name, "ranked_by": "local score", "picks": entries}
    (folder / "picks.json").write_text(json.dumps(result, indent=1) + "\n")


def write_candidates(
    path: Path, info: VideoInfo, decoder: str, cfg: Config, candidates: list[Candidate], picks: list[Candidate]
) -> None:
    """Contact sheet of every refined candidate, best first, with the picks marked."""
    tiles = []
    for c in sorted(candidates, key=lambda c: -c.final):
        crop = head_and_shoulders(
            _read(info, decoder, cfg, c.t), tuple(c.frame.box[0]), cfg.output.crop_padding
        )
        place = next((f"   pick #{n}" for n, p in enumerate(picks, 1) if p is c), "")
        tiles.append((crop, f"{timestamp(c.t)}  {c.final:.2f}{place}"))
    _save(path, contact_sheet(tiles, cfg.output), cfg.output)


def timestamp(t: float) -> str:
    s = int(t)
    return f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}"


def head_and_shoulders(frame: np.ndarray, box: Box, padding: float) -> np.ndarray:
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) * padding, (y1 - y0) * padding
    return frame[max(0, round(y0 - dy)) : min(h, round(y1 + dy)),
                 max(0, round(x0 - dx)) : min(w, round(x1 + dx))]  # fmt: skip


def contact_sheet(tiles: list[tuple[np.ndarray, str]], cfg: OutputConfig) -> np.ndarray:
    """Images fitted into equal tiles, with a line of text under each."""
    size, gap, bar = cfg.sheet_tile_px, 10, 34
    columns = min(cfg.sheet_columns, len(tiles))
    rows = -(-len(tiles) // columns)
    sheet = Image.new("RGB", (columns * (size + gap) + gap, rows * (size + bar + gap) + gap), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(24)
    for n, (image, label) in enumerate(tiles):
        x, y = gap + n % columns * (size + gap), gap + n // columns * (size + bar + gap)
        scale = size / max(image.shape[:2])
        w, h = round(image.shape[1] * scale), round(image.shape[0] * scale)
        small = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        sheet.paste(Image.fromarray(small), (x + (size - w) // 2, y + size - h))
        draw.text((x + 4, y + size + 3), label, "black", font)
    return np.asarray(sheet)


def top_movements(pick: Candidate, count: int) -> list[int]:
    order = np.argsort(-pick.contributions)[:count]
    return [int(i) for i in order if pick.contributions[i] > 0]


def _entry(rank: int, pick: Candidate, files: dict[str, str], count: int) -> dict:
    f: FaceTrack = pick.frame
    return {
        "rank": rank,
        "timestamp": timestamp(pick.t),
        "seconds": round(pick.t, 6),
        "files": files,
        "face_px": round(float(f.height[0])),
        "yaw": round(float(f.yaw[0]), 1),
        "pitch": round(float(f.pitch[0]), 1),
        "blink": round(float(f.blink[0]), 3),
        "scores": {"final": round(pick.final, 3)} | {k: round(v, 3) for k, v in pick.parts.items()},
        "top_blendshapes": {
            f.blendshape_names[i]: round(float(f.blendshapes[0, i]), 3) for i in top_movements(pick, count)
        },
        "vision_note": None,
    }


def _read(info: VideoInfo, decoder: str, cfg: Config, t: float) -> np.ndarray:
    frame = read_frame(info, cfg.decode, decoder, t)
    if frame is None:
        raise DecodeError(f"no frame at {t:.3f}s")
    return frame


def _save(path: Path, rgb: np.ndarray, cfg: OutputConfig) -> None:
    options = [cv2.IMWRITE_JPEG_QUALITY, cfg.jpg_quality] if path.suffix == ".jpg" else []
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), options):
        raise OSError(f"could not write {path}")


def _remove_earlier(folder: Path) -> None:
    """Delete exactly the images the last picks.json lists, nothing else."""
    listing = folder / "picks.json"
    if not listing.exists():
        return
    for pick in json.loads(listing.read_text())["picks"]:
        for name in pick["files"].values():
            (folder / Path(name).name).unlink(missing_ok=True)
    listing.unlink()
