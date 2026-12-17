"""Settings from config.toml. The file is the only place a default lives, so a
missing or misspelled key is an error, not a silent fallback."""

import tomllib
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.toml"


class ConfigError(Exception):
    pass


@dataclass
class RunConfig:
    out: str
    count: int
    people: int
    fps: float
    candidates: int
    format: str
    selection: str
    variety_strength: float


@dataclass
class PathsConfig:
    cache_dir: str
    models_dir: str


@dataclass
class DecodeConfig:
    decoder: str
    test_seconds: float
    test_rounds: int
    hwaccel_min_gain: float
    hdr_peak_nits: float


@dataclass
class ProbeConfig:
    sample_frames: int
    parallel_reads: int
    target_face_px: int
    min_presence: float


@dataclass
class DetectorConfig:
    model_url: str
    model_sha256: str
    input_px: int
    min_score: float
    nms_overlap: float
    max_faces: int


@dataclass
class LandmarkerConfig:
    model_url: str
    model_sha256: str
    crop_margin: float
    faces_per_crop: int
    min_overlap: float
    min_detection_confidence: float
    min_presence_confidence: float


@dataclass
class AnalysisConfig:
    flush_every_frames: int
    short_read_warning_s: float


@dataclass
class RejectionConfig:
    blink_margin: float
    blink_ceiling: float
    max_yaw: float
    max_pitch: float
    min_face_px: float
    min_sharpness_ratio: float
    relax_below: int
    relax_yaw_step: float
    relax_yaw_max: float


@dataclass
class FinalWeights:
    expressiveness: float
    sharpness: float
    frontality: float
    face_size: float


@dataclass
class ScoringConfig:
    min_live_range: float
    min_spread: float
    talk_penalty: float
    talk_start: float
    talk_full: float
    talk_window_s: float
    talk_max_gap_s: float
    open_start: float
    open_full: float
    lip_start: float
    lip_full: float
    gaze_full: float
    weights: dict[str, float]  # by feature name, plus "other"
    final: FinalWeights


@dataclass
class PeaksConfig:
    smooth_s: float
    min_gap_s: float


@dataclass
class RefineConfig:
    window_s: float
    blink_guard_s: float
    region_margin: float


@dataclass
class VarietyConfig:
    clusters: int
    always_top: int
    max_group_share: float
    seed: int


@dataclass
class QualityWeights:
    sharpness: float
    eyes: float
    mouth: float
    expression: float
    face_size: float


@dataclass
class LooksConfig:
    candidates: int
    max_per_look: int
    min_face_score: float
    max_talking: float
    lively_start: float
    lively_full: float
    lively_lip: float
    eyes_full: float
    eye_degrees: float
    camera_percentile: float
    gaze_side: float
    gaze_up: float
    gaze_down: float
    head_turned: float
    head_tilted: float
    chin_up: float
    chin_down: float
    smile: float
    teeth: float
    mouth_open: float
    laugh_open: float
    brow_up: float
    brow_uneven: float
    brow_down: float
    lips_pressed: float
    no_smile: float
    stern: float
    expression_scale: float
    gaze_scale: float
    head_scale: float
    hand_difference: float
    quality: QualityWeights
    weights: dict[str, float]  # by feature name, plus "other"


@dataclass
class HandsConfig:
    model_url: str
    model_sha256: str
    min_confidence: float
    region_margin: float
    parallel_reads: int
    min_palm: float
    touch: float
    near: float
    temple_above: float
    chin_below: float
    mouth_above: float
    side: float


@dataclass
class OutputConfig:
    crop_padding: float
    jpg_quality: int
    sheet_columns: int
    sheet_tile_px: int
    top_blendshapes: int
    soft_face_px: int


@dataclass
class DebugConfig:
    peaks: int
    neutral: int
    neutral_window_s: float
    neutral_min_usable: float
    blink_crops: int
    blink_from: float
    blink_to: float
    tile_px: int
    crop_px: int


@dataclass
class Config:
    run: RunConfig
    paths: PathsConfig
    decode: DecodeConfig
    probe: ProbeConfig
    detector: DetectorConfig
    landmarker: LandmarkerConfig
    analysis: AnalysisConfig
    rejection: RejectionConfig
    scoring: ScoringConfig
    peaks: PeaksConfig
    refine: RefineConfig
    variety: VarietyConfig
    looks: LooksConfig
    hands: HandsConfig
    output: OutputConfig
    debug: DebugConfig
    root: Path

    @property
    def cache_dir(self) -> Path:
        return self.root / self.paths.cache_dir

    @property
    def models_dir(self) -> Path:
        return self.root / self.paths.models_dir


def load_config(path: Path = CONFIG_PATH) -> Config:
    try:
        data = tomllib.loads(path.read_text())
    except FileNotFoundError:
        raise ConfigError(f"config file not found: {path}") from None
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from None

    sections = {f.name: f.type for f in fields(Config) if f.name != "root"}
    _check_keys(path, "section", set(data), set(sections))
    loaded = {name: _load(path, name, cls, data[name]) for name, cls in sections.items()}
    for name in ("scoring", "looks"):
        if "other" not in loaded[name].weights:
            raise ConfigError(f"{path}: missing key in [{name}.weights]: other")
    if loaded["run"].selection not in ("variety", "score"):
        raise ConfigError(f"{path}: selection must be variety or score")
    if not 0 <= loaded["run"].variety_strength <= 1:
        raise ConfigError(f"{path}: variety_strength must be from 0 to 1")
    if loaded["decode"].decoder not in ("auto", "software", "videotoolbox"):
        raise ConfigError(f"{path}: decoder must be auto, software, or videotoolbox")
    return Config(root=path.parent, **loaded)


def _load(path: Path, name: str, cls: type, values: dict):
    _check_keys(path, f"key in [{name}]", set(values), {f.name for f in fields(cls)})
    nested = {
        f.name: _load(path, f"{name}.{f.name}", f.type, values[f.name])
        for f in fields(cls)
        if is_dataclass(f.type)
    }
    return cls(**(values | nested))


def _check_keys(path: Path, what: str, found: set, expected: set) -> None:
    if missing := expected - found:
        raise ConfigError(f"{path}: missing {what}: {', '.join(sorted(missing))}")
    if unknown := found - expected:
        raise ConfigError(f"{path}: unknown {what}: {', '.join(sorted(unknown))}")
