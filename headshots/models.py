"""Model files, downloaded on first use and checked against config.toml."""

import hashlib
import urllib.request
from pathlib import Path


class ModelError(Exception):
    pass


def fetch_model(url: str, sha256: str, folder: Path) -> Path:
    path = folder / url.rsplit("/", 1)[-1]
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {path.name} to {folder}")
        tmp = path.with_suffix(".part")
        try:
            urllib.request.urlretrieve(url, tmp)
        except OSError as e:
            raise ModelError(f"could not download {url}: {e}") from None
        digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
        if digest != sha256:
            tmp.unlink()
            raise ModelError(f"{path.name} does not match model_sha256 in config.toml ({digest})")
        tmp.rename(path)
    return path
