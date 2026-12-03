"""Package only approved pingpang participant runtime files for review.

This archive is an overlay for the official project, not a platform submission.
"""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT=Path(__file__).resolve().parents[1]
BASE=Path('participant/pingpang/participant')
FILES=[BASE/'__init__.py',BASE/'ball_detector.py',BASE/'event_logic.py',
       BASE/'table_detector.py',BASE/'solution.py',BASE/'weights'/'ball.onnx',
       BASE/'weights'/'table.onnx',BASE/'configs'/'inference.json']
out=ROOT/'out'/'pingpang_v2_runtime_overlay.zip'
out.parent.mkdir(exist_ok=True)
with ZipFile(out,'w',ZIP_DEFLATED,compresslevel=6) as z:
    for relative in FILES:
        source=ROOT/relative
        if not source.is_file():
            raise FileNotFoundError(source)
        z.write(source,relative.as_posix())
with ZipFile(out) as z:
    actual=sorted(z.namelist())
    expected=sorted(p.as_posix() for p in FILES)
    assert actual==expected,(actual,expected)
    for relative in FILES:
        assert z.read(relative.as_posix())==(ROOT/relative).read_bytes()
print(out)
print(f'{out.stat().st_size} bytes; {len(FILES)} runtime files')
