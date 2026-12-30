"""Verify source snapshots and copy only verified tracked files. No dependencies."""
from pathlib import Path, PurePosixPath, PureWindowsPath
import hashlib
import json
import re
import stat
import sys

ROOT = Path(__file__).resolve().parents[1]
MAX_MANIFEST_BYTES = 8 * 1024 * 1024
MAX_FILE_BYTES = 64 * 1024 * 1024
CHUNK_BYTES = 128 * 1024
HEX = re.compile(r"[a-f0-9]{64}")


def unique_pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def checked_stat(path):
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or (
        getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    ):
        raise ValueError(f"symbolic link or reparse point: {path}")
    return info


def directory(path):
    if not stat.S_ISDIR(checked_stat(path).st_mode):
        raise ValueError(f"not a directory: {path}")


def regular_file(path):
    info = checked_stat(path)
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"not a regular file: {path}")
    if info.st_size > MAX_FILE_BYTES:
        raise ValueError(f"source file exceeds {MAX_FILE_BYTES} bytes: {path}")


def safe_parts(value):
    if not isinstance(value, str) or not value:
        raise ValueError("empty or non-string manifest path")
    path = PurePosixPath(value)
    if path.as_posix() != value or path.is_absolute():
        raise ValueError(f"non-canonical manifest path: {value}")
    for part in path.parts:
        if (part in (".", "..", "__pycache__") or not part or part.endswith((".", " "))
                or any(c in part for c in r'\\:<>|?*"')
                or any(ord(c) < 32 for c in part) or PureWindowsPath(part).is_reserved()):
            raise ValueError(f"unsafe manifest path: {value}")
    if not path.parts:
        raise ValueError(f"empty manifest path: {value}")
    return path.parts


def load_manifest(root=ROOT):
    source = root / "MODULES.json"
    regular_file(source)
    with source.open("rb") as stream:
        raw = stream.read(MAX_MANIFEST_BYTES+1)
    if len(raw) > MAX_MANIFEST_BYTES:
        raise ValueError("manifest is too large")
    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_pairs)
    if (not isinstance(obj, dict) or set(obj) != {"schema", "modules"}
            or type(obj["schema"]) is not int or obj["schema"] != 1
            or not isinstance(obj["modules"], dict) or not obj["modules"]):
        raise ValueError("invalid or unsupported manifest schema")
    modules = obj["modules"]
    if len({name.casefold() for name in modules}) != len(modules):
        raise ValueError("case-colliding module names")
    for name, entry in modules.items():
        if len(safe_parts(name)) != 1 or not isinstance(entry, dict):
            raise ValueError(f"invalid module name: {name}")
        if (set(entry) != {"path", "files"} or entry["path"] != f"modules/{name}"
                or not isinstance(entry["files"], dict) or not entry["files"]):
            raise ValueError(f"invalid module entry: {name}")
        files = entry["files"]
        if len({path.casefold() for path in files}) != len(files):
            raise ValueError(f"case-colliding paths: {name}")
        for path, digest in files.items():
            safe_parts(path)
            if not isinstance(digest, str) or HEX.fullmatch(digest) is None:
                raise ValueError(f"invalid SHA-256: {name}/{path}")
    return modules


def hash_file(path, target=None):
    """Fixed-size reads, optional copy, and a hard source byte ceiling."""
    regular_file(path)
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK_BYTES):
            size += len(chunk)
            if size > MAX_FILE_BYTES:
                raise ValueError(f"source file grew beyond size limit: {path}")
            h.update(chunk)
            if target is not None:
                target.write(chunk)
    return h.hexdigest()


def inventory(base):
    directory(base)
    stack = [base]
    while stack:
        folder = stack.pop()
        for path in folder.iterdir():
            info = checked_stat(path)
            if stat.S_ISDIR(info.st_mode):
                if path.name != "__pycache__":
                    stack.append(path)
            elif stat.S_ISREG(info.st_mode):
                yield path.relative_to(base).as_posix(), path
            else:
                raise ValueError(f"not a regular file or directory: {path}")


def check_module(base, expected):
    actual = {}
    for name, path in inventory(base):
        if name not in expected:
            raise ValueError(f"{base.name}: extra={[name]}")
        actual[name] = hash_file(path)
    if actual != expected:
        missing = sorted(set(expected)-set(actual))
        extra = sorted(set(actual)-set(expected))
        changed = sorted(k for k in set(expected)&set(actual) if expected[k]!=actual[k])
        raise ValueError(f"{base.name}: missing={missing}, extra={extra}, changed={changed}")


def check_all(root, modules):
    parent = root / "modules"
    directory(parent)
    children = list(parent.iterdir())
    actual = {p.name for p in children}
    if actual != set(modules):
        raise ValueError("unexpected or missing module entries: " + ", ".join(sorted(actual ^ set(modules))))
    for path in children:
        directory(path)
    for name, entry in modules.items():
        check_module(parent/name, entry["files"])
    return sum(len(m["files"]) for m in modules.values())


def copy_module(base, dest, expected):
    """Copy the manifest allowlist into a new private directory, verifying bytes."""
    directory(base.parent)
    directory(base)
    dest.mkdir()
    for rel, digest in expected.items():
        parts = safe_parts(rel)
        source = base
        for part in parts[:-1]:
            source /= part
            directory(source)
        source /= parts[-1]
        output = dest.joinpath(*parts)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as target:
            actual = hash_file(source, target)
        if actual != digest:
            raise ValueError(f"source changed during snapshot copy: {base.name}/{rel}")
    # Generated artifacts arrive only after this check. No unchecked files are copied.
    check_module(dest, expected)


def main():
    info = load_manifest()
    total = check_all(ROOT, info)
    for name, entry in info.items():
        print(f"{name}: {len(entry['files'])} files OK")
    print(f"{len(info)} modules, {total} files OK")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, OSError) as exc:
        print(f"Verification failed: {exc}", file=sys.stderr)
        sys.exit(1)
