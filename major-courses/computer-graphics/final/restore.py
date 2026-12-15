"""Restore the versioned campus resources without overwriting local edits."""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json

root = Path(__file__).resolve().parent
parts = root / 'resources'
assets = (root / 'code/assets').resolve()
manifest = json.loads((parts / 'manifest.json').read_text(encoding='utf8'))
for name, checksum in manifest.items():
    file = parts / name
    if hashlib.sha256(file.read_bytes()).hexdigest() != checksum:
        raise SystemExit(f'Checksum mismatch: {name}')
    with ZipFile(file) as z:
        for entry in z.infolist():
            target = (root / entry.filename).resolve()
            if not target.is_relative_to(assets) or entry.is_dir():
                raise SystemExit(f'Invalid asset: {entry.filename}')
            target.parent.mkdir(parents=True, exist_ok=True)
            data = z.read(entry)
            if target.exists():
                if target.read_bytes() != data:
                    raise SystemExit(f'Local file differs: {target}')
                continue
            with target.open('xb') as out:
                out.write(data)
    print(f'{name} OK')
