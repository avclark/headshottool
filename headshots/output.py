"""Stage 8: full frames, crops, contact sheet, and picks.json."""

import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import Config, OutputConfig
from .decode import DecodeError, read_frame
from .landmarks import Box
from .looks import GAZES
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
    entries = []
    groups: dict[str, list] = {}
    for n, pick in enumerate(picks, 1):
        frame = _read(info, decoder, cfg, pick.t)
        crop = head_and_shoulders(frame, tuple(pick.frame.box[0]), cfg.output.crop_padding)
        look, gaze = pick.look.name(0), pick.look.gaze_name[0]
        name = f"{n:02d}_{timestamp(pick.t).replace(':', '-')}_{_slug(look)}_{_slug(gaze)}"
        files = {"frame": f"{name}.{cfg.run.format}", "crop": f"{name}_crop.{cfg.run.format}"}
        _save(folder / files["frame"], frame, cfg.output)
        _save(folder / files["crop"], crop, cfg.output)
        entries.append(_entry(n, pick, files, cfg.output.top_blendshapes))
        tile = (crop, f"#{n}  {timestamp(pick.t)}  {gaze}")
        groups.setdefault(pick.look.title(0), []).append(tile)
    sheet = grouped_sheet(sorted(groups.items()), cfg.output)
    _save(folder / "contact_sheet.jpg", sheet, cfg.output)
    chosen_by = {"selection": cfg.run.selection}
    if cfg.run.selection == "variety":
        chosen_by["variety_strength"] = cfg.run.variety_strength
    result = {"source": Path(info.path).name, **chosen_by, **count_looks(picks), "picks": entries}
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


def count_looks(picks: list[Candidate]) -> dict:
    gazes = Counter(p.look.gaze_name[0] for p in picks)
    return {
        "distinct_looks": len({p.look.title(0) for p in picks}),
        "distinct_expressions": len({p.look.expression[0] for p in picks}),
        "gaze_counts": {g: gazes[g] for g in GAZES},
    }


def look_lines(picks: list[Candidate]) -> list[str]:
    n = count_looks(picks)
    expressions = Counter(p.look.expression[0] for p in picks).most_common()
    hands = Counter(p.look.hand[0] for p in picks if p.look.hand[0]).most_common()
    lines = [
        f"Distinct looks   {n['distinct_looks']}",
        f"Expressions      {len(expressions)}: " + ", ".join(f"{name} {c}" for name, c in expressions),
        "Gaze             " + ", ".join(f"{name} {c}" for name, c in n["gaze_counts"].items()),
    ]
    if hands:
        lines.append("Hands            " + ", ".join(f"{name} {c}" for name, c in hands))
    return lines


def _slug(text: str) -> str:
    return text.replace(",", "").replace(" ", "-")


def timestamp(t: float) -> str:
    s = int(t)
    return f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}"


def head_and_shoulders(frame: np.ndarray, box: Box, padding: float) -> np.ndarray:
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) * padding, (y1 - y0) * padding
    return frame[max(0, round(y0 - dy)) : min(h, round(y1 + dy)),
                 max(0, round(x0 - dx)) : min(w, round(x1 + dx))]  # fmt: skip


def contact_sheet(tiles: list[tuple[np.ndarray, str]], cfg: OutputConfig, columns: int = 0) -> np.ndarray:
    """Images fitted into equal tiles, with a line of text under each."""
    size, gap, bar = cfg.sheet_tile_px, 10, 34
    columns = columns or min(cfg.sheet_columns, len(tiles))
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


def grouped_sheet(groups: list[tuple[str, list]], cfg: OutputConfig) -> np.ndarray:
    """Like contact_sheet, with each group under its own heading. Groups stand side by
    side where they fit and are only split when wider than the sheet."""
    size, gap, bar, head = cfg.sheet_tile_px, 10, 34, 44
    columns = cfg.sheet_columns
    blocks = [(title if k == 0 else f"{title} (more)", tiles[k : k + columns])
              for title, tiles in groups for k in range(0, len(tiles), columns)]  # fmt: skip
    rows: list[list] = [[]]
    # Widest first fills the rows best; blocks of one width keep their order.
    for block in sorted(blocks, key=lambda b: -len(b[1])):
        fits = next((r for r in rows if sum(len(b[1]) for b in r) + len(block[1]) <= columns), None)
        rows.append([block]) if fits is None else fits.append(block)
    step = head + size + bar + gap
    sheet = Image.new("RGB", (columns * (size + gap) + gap, len(rows) * step + gap), "white")
    draw = ImageDraw.Draw(sheet)
    for r, row in enumerate(rows):
        column = 0
        for title, tiles in row:
            x, y, width = gap + column * (size + gap), gap + r * step, len(tiles) * (size + gap) - gap
            draw.rectangle((x, y, x + width, y + head - 6), fill="#e3e8ef")
            draw.text((x + 8, y + 5), title, "black", _fitting_font(title, width - 16, 26))
            image = contact_sheet(tiles, cfg, len(tiles))[gap : gap + size + bar, gap:-gap]
            sheet.paste(Image.fromarray(image), (x, y + head))
            column += len(tiles)
    return np.asarray(sheet)


def _fitting_font(text: str, width: int, size: int):
    font = ImageFont.load_default(size)
    while size > 10 and font.getlength(text) > width:
        size -= 1
        font = ImageFont.load_default(size)
    return font


def top_movements(pick: Candidate, count: int) -> list[int]:
    order = np.argsort(-pick.contributions)[:count]
    return [int(i) for i in order if pick.contributions[i] > 0]


def _entry(rank: int, pick: Candidate, files: dict[str, str], count: int) -> dict:
    f: FaceTrack = pick.frame
    return {
        "rank": rank,
        "timestamp": timestamp(pick.t),
        "seconds": round(pick.t, 6),
        "look": pick.look.name(0),
        "gaze": pick.look.gaze_name[0],
        "expression": pick.look.expression[0],
        "hand": pick.look.hand[0] or None,
        "head": pick.look.head_name[0] or "straight",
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
