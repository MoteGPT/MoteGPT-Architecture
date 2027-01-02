"""Small, versioned artifacts. Keep working directories out of source control."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROFILES = json.loads(Path(__file__).with_name("profiles.json").read_text("utf8"))


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path: Path):
    if path.stat().st_size > 8 * 1024**2:
        raise ValueError(f"Oversized metadata: {path.name}")
    return json.loads(path.read_text(encoding="utf8"))


def write(path: Path, obj):
    data = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False, sort_keys=True) + "\n"
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="wb") as f:
        tmp = Path(f.name)
        f.write(data.encode("utf8"))
        f.flush()
        os.fsync(f.fileno())
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def publish(destination: Path):
    """Build in an isolated sibling, never publish a partially written package."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Choose a fresh output directory: {destination}")
    destination.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".build-") as root:
        stage = Path(root) / "product"
        stage.mkdir()
        yield stage
        if destination.exists():
            raise FileExistsError(destination)
        stage.rename(destination)


def seal(directory: Path, metadata: dict):
    files = {f.name: sha(f) for f in directory.iterdir() if f.is_file()}
    write(directory / "manifest.json", {**metadata, "files": files})


def checked(directory: Path, schema: str, expected: set[str]):
    manifest = read(directory / "manifest.json")
    files = manifest["files"]
    if manifest["schema"] != schema or set(files) != expected:
        raise ValueError(f"Wrong artifact type or incomplete file list in {directory}")
    for name in sorted(expected):
        path = directory / name
        if path.is_symlink() or not path.is_file() or sha(path) != files[name]:
            raise ValueError(f"Missing file or checksum mismatch: {name}")
    return manifest
