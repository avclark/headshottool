"""Settings from config.toml. The file is the only place a default lives, so a
missing or misspelled key is an error, not a silent fallback."""

import tomllib
from dataclasses import dataclass, fields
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


@dataclass
class PathsConfig:
    cache_dir: str
    models_dir: str


@dataclass
class DecodeConfig:
    hwaccel: str
    hdr_peak_nits: float


@dataclass
class ProbeConfig:
    sample_frames: int
    parallel_reads: int
    target_face_px: int
    min_presence: float


@dataclass
class LandmarkerConfig:
    model_url: str
    model_sha256: str
    max_faces: int
    min_detection_confidence: float
    min_presence_confidence: float


@dataclass
class AnalysisConfig:
    flush_every_frames: int
    short_read_warning_s: float


@dataclass
class Config:
    run: RunConfig
    paths: PathsConfig
    decode: DecodeConfig
    probe: ProbeConfig
    landmarker: LandmarkerConfig
    analysis: AnalysisConfig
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
    loaded = {}
    for name, cls in sections.items():
        _check_keys(path, f"key in [{name}]", set(data[name]), {f.name for f in fields(cls)})
        loaded[name] = cls(**data[name])
    return Config(root=path.parent, **loaded)


def _check_keys(path: Path, what: str, found: set, expected: set) -> None:
    if missing := expected - found:
        raise ConfigError(f"{path}: missing {what}: {', '.join(sorted(missing))}")
    if unknown := found - expected:
        raise ConfigError(f"{path}: unknown {what}: {', '.join(sorted(unknown))}")
