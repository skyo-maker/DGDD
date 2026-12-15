"""Recheck the current overlay and its recorded release manifest."""
import argparse
import json
import sys
from zipfile import ZipFile

from package_runtime import ARCHIVE, ROOT, audit


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-onnx', action='store_true', help='Also run the ONNX structure checker')
    args = parser.parse_args()
    recorded = json.loads((ARCHIVE.parent/'pingpang_v3_release.json').read_text(encoding='utf8'))
    if recorded != audit():
        raise SystemExit('Release digest/manifest mismatch')
    if args.check_onnx:
        sys.path.insert(0, str(ROOT/'out/export_deps'))
        import onnx
        with ZipFile(ARCHIVE) as z:
            for name in z.namelist():
                if name.endswith('.onnx'):
                    onnx.checker.check_model(z.read(name))
                    print(f'ONNX graph OK: {name}')
    print('Overlay matches the release manifest, runtime sources and pinned weights.')
