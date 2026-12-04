"""Where each built-in dataset lives, how to download it, and where it is cached.

Downloads happen once. The files are kept in ``~/.cache/smolbrain`` (or in the
folder named by the ``SMOLBRAIN_HOME`` environment variable), and checked: if a
file isn't exactly the expected one, it is thrown away.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from smolbrain.errors import BadDataError, NotFoundError

__all__ = ["RemoteFile", "cache_folder", "fetch"]

#: Files that ship with smolbrain itself.
BUNDLED = Path(__file__).parent / "files"


@dataclass(frozen=True)
class RemoteFile:
    """A file on the internet, and its fingerprint (SHA-256) to check it."""

    name: str
    url: str
    sha256: str
    size: str  # said in words, like "9.9 MB"


def cache_folder() -> Path:
    """Where downloaded files are kept."""
    home = os.environ.get("SMOLBRAIN_HOME")
    return Path(home) if home else Path.home() / ".cache" / "smolbrain"


def fetch(file: RemoteFile, dataset: str) -> Path:
    """The file on disk. Downloads it the first time."""
    path = cache_folder() / file.name
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {dataset}: {file.name} ({file.size}), only the first time...")
    partial = path.with_suffix(path.suffix + ".part")
    try:
        with urllib.request.urlopen(file.url, timeout=60) as response:
            partial.write_bytes(response.read())
    except OSError as error:
        partial.unlink(missing_ok=True)
        raise NotFoundError(
            f"couldn't download {dataset} ({error}).",
            try_this=f"check your internet connection, or download {file.url} "
            f"yourself into {path.parent}",
        ) from error
    if _fingerprint(partial) != file.sha256:
        partial.unlink()
        raise BadDataError(
            f"the downloaded file {file.name} isn't the expected one: it was thrown away.",
            try_this="try again later; if it keeps happening, please open an issue",
        )
    partial.rename(path)
    return path


def _fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
