"""Offline recovery from a matching-Python environment; copies, never modifies source."""
import importlib.metadata as md
import json
from pathlib import Path
import shutil
import sys
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

source = Path(sys.prefix).resolve()
target = Path(sys.argv[1]).resolve()
site = Path('lib') / f'python{sys.version_info.major}.{sys.version_info.minor}' / 'site-packages'
assert (target / site).is_dir(), 'Python ABI must match'
queue = [Requirement(n) for n in ['torch', 'transformers', 'numpy']]
seen = set()
records = {}
while queue:
    req = queue.pop()
    name = canonicalize_name(req.name)
    key = (name, tuple(sorted(req.extras)))
    if key in seen: continue
    seen.add(key)
    d = md.distribution(req.name)
    if d.version not in req.specifier:
        raise RuntimeError(f'Source dependency mismatch: {req}, installed {d.version}')
    for item in d.requires or []:
        child = Requirement(item)
        if child.marker is None or any(child.marker.evaluate({'extra': e}) for e in ['', *req.extras]):
            queue.append(child)
    records[name] = d
manifest = []
for name, d in sorted(records.items()):
    # Conda already supplied these; do not mix their package records.
    if name in {'pip', 'setuptools', 'packaging', 'wheel'}: continue
    files = 0
    for rel in d.files or []:
        src = Path(d.locate_file(rel)).resolve()
        if not src.is_relative_to(source / site): continue
        dst = target / site / src.relative_to(source / site)
        if src.is_file() and src.suffix != '.pyc':
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            files += 1
    manifest.append({'name': name, 'version': d.version, 'files': files})
    print(name, d.version, files, flush=True)
Path('artifacts/offline-install.json').write_text(json.dumps({'source': str(source), 'target': str(target), 'packages': manifest}, indent=2))
