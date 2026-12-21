"""Versioned local replays. A revision never overwrites its source session."""
import gzip
import json
from pathlib import Path
import re
import uuid
from functools import lru_cache

import numpy as np

from .runtime import PACKAGE
from .watch import WATCH_VERSION, analyze_watch

EXAMPLES = PACKAGE / "examples"
IDENTIFIER = re.compile(r"[A-Za-z0-9_-]{1,80}\Z")


def _native(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value)}")


def as_json(obj):
    return json.dumps(obj, ensure_ascii=False, default=_native, separators=(",", ":"), allow_nan=False)


@lru_cache(maxsize=5)
def _read(path, mtime):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        record = json.load(file)
    replay = record["replay"]
    if "presentation_version" not in replay and replay.get("shots"):
        from .pipeline import upgrade_replay
        upgrade_replay(record["input"], replay)
    if replay.get("watch", {}).get("version", 0) < WATCH_VERSION:
        # Refresh derived data in memory so v1 net records are never re-exported.
        replay["watch"] = analyze_watch(replay)
    return record


class Library:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)

    def find(self, key):
        if not IDENTIFIER.fullmatch(key):
            raise KeyError("无效的回放编号。")
        for directory in (self.directory, EXAMPLES):
            path = directory / (key + ".json.gz")
            if path.is_file():
                return path
        raise KeyError("找不到该回放。")

    def load(self, key):
        path = self.find(key)
        return _read(path, path.stat().st_mtime_ns)

    def sessions(self):
        sessions = {}
        for directory in (EXAMPLES, self.directory):
            for path in directory.glob("*.json.gz"):
                key = path.name[:-8]
                meta = directory / (key + ".meta.json")
                if meta.is_file() and IDENTIFIER.fullmatch(key):
                    sessions[key] = json.loads(meta.read_text("utf-8"))
        return sorted(sessions.values(), key=lambda entry: entry.get("title", ""))

    def save(self, state, replay, key=None, parent=None):
        key = key or uuid.uuid4().hex[:16]
        if not IDENTIFIER.fullmatch(key):
            raise ValueError("无效的回放编号。")
        path = self.directory / (key + ".json.gz")
        meta = self.directory / (key + ".meta.json")
        if path.exists() or meta.exists():
            raise ValueError("此编号已存在，请使用新编号。")
        replay.update(id=key, video_url=f"/api/sessions/{key}/video", parent_id=parent)
        part = path.with_suffix(".tmp-" + uuid.uuid4().hex)
        tmp_meta = part.with_suffix(".meta.tmp-" + uuid.uuid4().hex)
        try:
            with gzip.open(part, "wt", encoding="utf-8", compresslevel=5) as out:
                out.write(as_json({"input": state, "replay": replay}))
            tmp_meta.write_text(as_json(dict(id=key, title=replay["title"], frame_count=replay["frame_count"])), "utf-8")
            part.replace(path)
            tmp_meta.replace(meta)
        finally:
            part.unlink(missing_ok=True)
            tmp_meta.unlink(missing_ok=True)
        return key
