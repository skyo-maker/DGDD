"""Build the competition overlay; one allowlist shared by packaging and audit."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
BASE = Path('participant/pingpang/participant')
ARCHIVE = ROOT / 'out/pingpang_v3_runtime_overlay.zip'
TEXT = ('__init__.py', 'solution.py', 'ball_detector.py', 'trajectory.py',
        'ballistics.py', 'event_logic.py', 'shot_boundary.py', 'table_detector.py',
        'configs/inference.json')
# Pinned V2 weights: catch a different model or an unmaterialized LFS pointer.
WEIGHTS = {'weights/ball.onnx': 'a5a467f134ae7e2fc5679e395dca9af12b6dfcc65cee51e633c465beb0c61543',
           'weights/table.onnx': '6b960eb37a4d3fbd59e8e6bdc3a7c0e2f3820dd62b9585e83d71e577c3e476e2'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def payloads():
    files = {}
    for name in (*TEXT, *WEIGHTS):
        path = BASE / name
        data = (ROOT / path).read_bytes()
        if name in WEIGHTS and sha(data) != WEIGHTS[name]:
            raise ValueError(f'Unexpected weight: {path}')
        files[path.as_posix()] = data.replace(b'\r\n', b'\n') if name in TEXT else data
    return files


def audit(archive=ARCHIVE):
    expected = payloads()
    with ZipFile(archive) as z:
        if sorted(z.namelist()) != sorted(expected):
            raise ValueError('Unexpected, duplicate or missing overlay files')
        for name, data in expected.items():
            if z.read(name) != data:
                raise ValueError(f'Overlay differs from source: {name}')
    return {'archive': {'name': archive.name, 'bytes': archive.stat().st_size,
                        'sha256': sha(archive.read_bytes())},
            'files': {k: {'bytes': len(v), 'sha256': sha(v)} for k, v in expected.items()}}


def build_package():
    subprocess.run([sys.executable, str(ROOT/'participant/pingpang/integrity.py'), '--verify'], check=True)
    files = payloads()
    ARCHIVE.parent.mkdir(exist_ok=True)
    with ZipFile(ARCHIVE, 'w', ZIP_DEFLATED, compresslevel=6) as z:
        for name, data in sorted(files.items()):
            # Fixed member timestamps make identical inputs reproducible.
            z.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED, compresslevel=6)
    report = audit()
    (ARCHIVE.parent/'pingpang_v3_release.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf8')
    print(f'{ARCHIVE} ({len(files)} files, {ARCHIVE.stat().st_size} bytes)')


if __name__ == '__main__':
    build_package()
