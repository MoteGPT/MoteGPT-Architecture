"""Verify the complete source snapshots against MODULES.json. No dependencies."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]

def main():
    info = json.loads((ROOT / 'MODULES.json').read_text(encoding='utf-8'))
    if info.get('schema') != 1:
        raise ValueError('unsupported manifest schema')
    total = 0
    for name, entry in info['modules'].items():
        base = ROOT / 'modules' / name
        if entry['path'] != f'modules/{name}' or base.resolve().parent != (ROOT/'modules').resolve():
            raise ValueError(f'invalid module location: {name}')
        if any(f.is_symlink() for f in base.rglob('*')):
            raise ValueError(f'symlink in {name}')
        actual = {f.relative_to(base).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
                  for f in base.rglob('*') if f.is_file() and '__pycache__' not in f.parts}
        expected = entry['files']
        if actual != expected:
            missing = sorted(set(expected)-set(actual))
            extra = sorted(set(actual)-set(expected))
            changed = sorted(k for k in set(expected)&set(actual) if expected[k]!=actual[k])
            raise ValueError(f'{name}: missing={missing}, extra={extra}, changed={changed}')
        print(f'{name}: {len(actual)} files OK')
        total += len(actual)
    print(f'{len(info["modules"])} modules, {total} files OK')
    return 0

if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, KeyError, OSError) as exc:
        print(f'Verification failed: {exc}', file=sys.stderr)
        sys.exit(1)
