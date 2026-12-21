"""Build the platform's complete participant.zip from the official tree and V3."""
import json
import subprocess
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED, ZIP_STORED

from package_runtime import ROOT, payloads, sha

DEST = ROOT / 'out' / 'final_objective'
BASELINE = '1966223'


def main():
    files = payloads()
    official = subprocess.check_output(
        ['git', 'ls-tree', '-r', '--name-only', '-z', BASELINE, '--', 'participant/'],
        cwd=ROOT).decode('utf8').strip('\0').split('\0')
    for task in ('pingpang', 'basketball'):
        folder = ROOT / 'participant' / task
        subprocess.run([sys.executable, str(folder / 'integrity.py'), '--verify'], check=True)
        data = folder / 'public_data'
        videos = json.loads((data / 'manifest.json').read_text(encoding='utf8'))['videos']
        for video in videos:
            video_path = data / video['path']
            if video_path.relative_to(ROOT).as_posix() not in official or video_path.stat().st_size < 1024:
                raise ValueError(video_path)
    DEST.mkdir(exist_ok=True, parents=True)
    archive = DEST / 'participant.zip'
    hashes = {}
    with ZipFile(archive, 'w') as z:
        for name in sorted(set(official) | files.keys()):
            if name in files:
                data = files[name]
            else:
                data = subprocess.check_output(['git', 'show', f'{BASELINE}:{name}'], cwd=ROOT)
                if data != (ROOT / name).read_bytes():
                    raise ValueError(f'Unexpected change to official file: {name}')
            info = ZipInfo(name, (2026, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (0o100755 if name.endswith('.sh') else 0o100644) << 16
            z.writestr(info, data, compress_type=ZIP_STORED if name.endswith('.mp4') else ZIP_DEFLATED)
            hashes[name] = sha(data)
    with ZipFile(archive) as z:
        if z.namelist() != list(hashes) or any(sha(z.read(k)) != v for k, v in hashes.items()):
            raise ValueError('Archive verification failed')
    digest = sha(archive.read_bytes())
    (DEST / 'participant.zip.sha256').write_bytes(f'{digest}  participant.zip\n'.encode())
    (DEST / 'files.sha256').write_bytes(''.join(f'{v}  {k}\n' for k, v in hashes.items()).encode())
    print(archive, archive.stat().st_size, len(hashes), digest)


if __name__ == '__main__':
    main()
