"""Deterministic batch order and optional optimizer policies for the native trainer."""
from __future__ import annotations

import math
import os
from pathlib import Path
import shutil
import tempfile


def _mix(x):
    mask = (1 << 64) - 1
    x &= mask
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
    return x ^ (x >> 31)


def row_number(cursor: int, rows: int, seed: int) -> int:
    """Permutation of the row range per epoch, independent of rank and process state.

    Cycle-walk a small even-bit domain. Moving from one epoch into the next
    does not discard an incomplete global batch. An epoch boundary can occur
    inside an update, so the no-repeat guarantee applies *within* an epoch.
    """
    epoch, i = divmod(cursor, rows)
    if rows == 1:
        return 0
    bits = ((rows - 1).bit_length() + 1) // 2
    mask = (1 << bits) - 1
    key = _mix(seed + epoch * 0x9E3779B97F4A7C15)
    while True:
        left, right = i >> bits, i & mask
        for r in range(6):
            left, right = right, left ^ (_mix(right ^ key ^ (r * 0x9E3779B97F4A7C15)) & mask)
        i = (left << bits) | right
        if i < rows:
            return i


def learning_rate(a, step):
    """One-based optimizer update with fixed horizon across partial runs."""
    if not a.schedule_steps:
        return a.lr
    if step <= a.warmup:
        return a.lr * step / a.warmup
    first = max(a.warmup, 1)
    progress = (step - first) / (a.schedule_steps - first)
    return a.lr * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)


def retain_previous(path: Path):
    """Keep the old inode before atomic overwrite. Copy for non-linking filesystems."""
    dest = path.with_suffix(".previous.pt")
    if dest.is_symlink() or path.is_symlink():
        raise ValueError("Symlink in checkpoint rotation")
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".rotate-") as tmp:
        snapshot = Path(tmp) / "previous"
        try:
            os.link(path, snapshot)
        except OSError:
            with path.open("rb") as src, snapshot.open("xb") as out:
                shutil.copyfileobj(src, out, length=4 * 1024**2)
                out.flush()
                os.fsync(out.fileno())
        snapshot.replace(dest)
