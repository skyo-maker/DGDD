"""Loopback-only replay service with asynchronous analysis and byte-range video."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit
import json
import mimetypes
import re
import uuid

import cv2

from .library import Library, as_json
from .pipeline import apply_edits, extract, solve
from .runtime import PACKAGE
from .video import catalog, check_source, frame_rgb, input_path


class ReplayApp:
    def __init__(self, directory):
        self.library = Library(directory)
        self.videos = catalog()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rally-analysis")
        self.jobs = {}
        self.lock = Lock()

    def listing(self):
        sessions = self.library.sessions()
        keys = {entry["id"] for entry in sessions}
        default = "wtt-houston" if "wtt-houston" in keys else next(iter(sorted(keys)), None)
        return dict(sessions=sessions, videos=[dict(id=k, title=v[1]) for k,v in self.videos.items()], default_id=default)

    def submit(self, data, parent=None):
        if parent:
            self.library.find(parent)
        else:
            if data.get("video_id"):
                path, title = self.videos[data["video_id"]]
            else:
                path = input_path(data.get("path", ""))
                title = path.stem
        job = uuid.uuid4().hex

        def update(**kwargs):
            with self.lock:
                self.jobs[job].update(kwargs)

        def report(progress, message):
            update(progress=progress, message=message)

        def run():
            try:
                update(status="running")
                if parent:
                    original = self.library.load(parent)
                    state = deepcopy(original["input"])
                    name = original["replay"]["title"].removesuffix(" · 已校订") + " · 已校订"
                else:
                    state = extract(path, players=data.get("players", True), report=report)
                    name = title
                apply_edits(state, data.get("corners"), data.get("corner_frame", 0),
                            data.get("edits", []), data.get("contact_edits", []), data.get("auto_corner_frame"))
                replay = solve(state, name, report)
                key = self.library.save(state, replay, parent=parent)
                update(status="done", message="回放已生成", progress=1, session_id=key)
            except Exception as exc:
                update(status="failed", error=str(exc) or type(exc).__name__, message="解析失败")

        with self.lock:
            if sum(v["status"] in ("queued","running") for v in self.jobs.values()) >= 8:
                raise ValueError("本机已有多个任务排队，请稍后再试。")
            self.jobs[job] = dict(status="queued", progress=0., message="等待本机解析")
        self.worker.submit(run)
        return {"job_id": job}


@lru_cache(maxsize=16)
def jpeg(path, mtime, pts, frame):
    rgb = frame_rgb(path, pts, frame)
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("原始帧编码失败。")
    return encoded.tobytes()


class ReplayHandler(BaseHTTPRequestHandler):
    server_version = "Rally3D/1"

    @property
    def app(self):
        return self.server.app

    def log_message(self, fmt, *args):
        # App progress is reported through the jobs endpoint.
        pass

    def data(self, body, kind, status=200):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def json(self, value, status=200):
        self.data(as_json(value).encode(), "application/json; charset=utf-8", status)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        try:
            if not self._local_client():
                return self.json({"error":"仅接受本地工作台访问。"}, 403)
            target = urlsplit(self.path).path
            parts = target.strip("/").split("/")
            if parts == ["api", "sessions"]:
                return self.json(self.app.listing())
            if parts[:2] == ["api", "jobs"] and len(parts) == 3:
                with self.app.lock:
                    status = self.app.jobs[parts[2]].copy()
                return self.json(status)
            if parts[:2] == ["api","sessions"] and len(parts) >= 3:
                record = self.app.library.load(parts[2])
                if len(parts) == 3:
                    return self.json(record["replay"])
                path = check_source(record["input"]["source"])
                if parts[3:] == ["video"]:
                    return self.video(path)
                if len(parts) == 5 and parts[3] == "frame" and re.fullmatch(r"\d+\.jpg", parts[4]):
                    fid = int(parts[4][:-4])
                    row = record["input"]["frames"][fid]
                    return self.data(jpeg(path, path.stat().st_mtime_ns, row["pts"], fid), "image/jpeg")
            web = PACKAGE / "web"
            file = (web / (target.lstrip("/") or "index.html")).resolve()
            if file.is_relative_to(web.resolve()) and file.is_file():
                mime = {".js":"text/javascript", ".css":"text/css",".html":"text/html"}.get(file.suffix)
                return self.data(file.read_bytes(), mime or mimetypes.guess_type(file)[0] or "application/octet-stream")
            self.json({"error":"找不到该资源。"}, 404)
        except (KeyError, IndexError, FileNotFoundError) as exc:
            self.json({"error":str(exc)}, 404)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except (ValueError, OSError) as exc:
            self.json({"error":str(exc)}, 400)

    def _local_client(self):
        host = self.headers.get("Host","")
        allowed = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        origin = self.headers.get("Origin")
        return host in allowed and (origin is None or origin == "http://"+host)

    def do_POST(self):
        try:
            if not self._local_client():
                return self.json({"error":"仅接受本地工作台操作。"},403)
            size = int(self.headers.get("Content-Length",0))
            if not 0 < size < 2_000_000 or self.headers.get_content_type() != "application/json":
                return self.json({"error":"需要 JSON 格式的请求。"},400)
            body = json.loads(self.rfile.read(size))
            if not isinstance(body,dict):
                raise ValueError("参数必须为 JSON 对象。")
            target = urlsplit(self.path).path
            if target == "/api/process":
                return self.json(self.app.submit(body),202)
            match = re.fullmatch(r"/api/sessions/([\w-]+)/refine",target)
            if match:
                return self.json(self.app.submit(body,match[1]),202)
            self.json({"error":"找不到该操作。"},404)
        except (ValueError,TypeError,KeyError,FileNotFoundError) as exc:
            self.json({"error":str(exc)},400)

    def video(self, path):
        size = path.stat().st_size
        spec = self.headers.get("Range")
        start, end = 0, size-1
        if spec:
            m = re.fullmatch(r"bytes=(\d*)-(\d*)",spec)
            if m and any(m.groups()):
                a,b = m.groups()
                start = int(a) if a else max(0,size-int(b))
                end = min(size-1,int(b)) if a and b else size-1
            else:
                start = size
            if start > end or start >= size:
                self.send_response(416)
                self.send_header("Content-Range",f"bytes */{size}")
                self.end_headers()
                return
        self.send_response(206 if spec else 200)
        if spec:
            self.send_header("Content-Range",f"bytes {start}-{end}/{size}")
        self.send_header("Content-Type",mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Accept-Ranges","bytes")
        self.send_header("Content-Length",str(end-start+1))
        self.end_headers()
        if self.command == "HEAD":
            return
        with path.open("rb") as stream:
            stream.seek(start)
            remaining = end-start+1
            while remaining:
                chunk = stream.read(min(256*1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)


def make_server(directory, port):
    app = ReplayApp(directory)
    server = ThreadingHTTPServer(("127.0.0.1", port), ReplayHandler)
    server.app = app
    return server
