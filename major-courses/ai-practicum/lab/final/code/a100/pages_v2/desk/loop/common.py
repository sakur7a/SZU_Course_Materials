"""Paths and immutable JSON artifacts. All new writes stay inside this experiment."""
import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime
from pathlib import Path

EXP = Path(os.environ.get('WORKSHEET_EXPERIMENT_DIR',Path(__file__).resolve().parents[1])).resolve()
STATE = EXP / "state"
RUNS = EXP / "runtime"
def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if immutable:
        if path.exists():
            if read(path) != value:
                raise ValueError(f'Immutable artifact differs: {path}')
            return
        with path.open('x',encoding='utf-8') as f:
            json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
    else:
        tmp = path.with_name(path.name + '.pending')
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),encoding='utf-8')
        os.replace(tmp, path)


def now():
    return datetime.now().astimezone().isoformat()


