"""NB06: Zero-cv2 local HTML5 web annotation tool for 6-class table tennis event review.

Usage:
  python eval_cv/review_web.py --reviewer alice --port 8765
  python eval_cv/review_web.py --reviewer bob --overlap-only --port 8766
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
from collections import Counter, defaultdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval_cv import find_pp_train_data  # noqa: E402

LABELS = [
    ("1", "contact", "真实触台 (Bounce)"),
    ("2", "racket", "球拍击球 (Racket Hit)"),
    ("3", "bounce_hand", "手/拍颠球 (Hand/Paddle Juggle)"),
    ("4", "serve_toss", "发球上抛 (Serve Toss)"),
    ("5", "net_hit", "擦网 (Net Hit)"),
    ("6", "valid_false", "干扰事件 (valid=false: 二跳/桌边)"),
    ("0", "other", "非事件/普通飞行 (Other)"),
]


def cohen_kappa(pairs: list[tuple[str, str]]) -> float | None:
    if len(pairs) < 2:
        return None
    n = len(pairs)
    po = sum(1 for a, b in pairs if a == b) / n
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    keys = set(ca) | set(cb)
    pe = sum((ca[k] / n) * (cb[k] / n) for k in keys)
    if pe >= 1.0 - 1e-12:
        return 1.0 if po >= 1.0 - 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)


HTML_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>DGDD NB06 · 154视频 6类事件快捷键标注台</title>
<style>
  :root { --bg:#0f172a; --panel:#1e293b; --border:#334155; --text:#e2e8f0; --muted:#94a3b8; --accent:#38bdf8; --ok:#22c55e; --warn:#f59e0b; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); display:flex; flex-direction:column; height:100vh; }
  header { padding:8px 14px; background:#020617; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; gap:12px; font-size:13px; }
  .main { flex:1; display:grid; grid-template-columns: 1fr 360px; gap:10px; padding:10px; min-height:0; }
  .stage { background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:8px; display:flex; flex-direction:column; min-height:0; }
  .canvas-wrap { position:relative; flex:1; display:flex; align-items:center; justify-content:center; background:#000; border-radius:6px; overflow:hidden; min-height:0; }
  canvas#view { max-width:100%; max-height:100%; cursor:crosshair; }
  .sidebar { background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:10px; display:flex; flex-direction:column; gap:10px; overflow:auto; font-size:13px; }
  .card { background:#0f172a; border:1px solid var(--border); border-radius:6px; padding:8px; }
  .row { display:flex; gap:6px; flex-wrap:wrap; align-items:center; }
  button { background:#334155; color:var(--text); border:1px solid #475569; border-radius:5px; padding:5px 9px; cursor:pointer; font-size:12px; }
  button:hover { background:#475569; }
  button.primary { background:#0284c7; border-color:#38bdf8; }
  button.active { background:#15803d; border-color:#22c55e; }
  .lbl-btn { width:100%; text-align:left; display:flex; justify-content:space-between; padding:6px 10px; margin-bottom:4px; }
  .kbd { background:#1e293b; border:1px solid #64748b; border-radius:3px; padding:1px 5px; font-family:monospace; font-size:11px; }
  .badge { padding:2px 6px; border-radius:4px; font-size:11px; background:#334155; }
  .badge.done { background:#166534; color:#bbf7d0; }
  .badge.hint { background:#78350f; color:#fde68a; }
  canvas#zoom { width:100%; aspect-ratio:1/1; background:#000; border:1px solid var(--border); border-radius:4px; }
  .meta { color:var(--muted); font-size:12px; line-height:1.5; }
</style>
</head>
<body>
<header>
  <div><b>DGDD NB06 事件标注台</b> · 审阅人: <span id="reviewer"></span> · <span id="progress">加载中...</span></div>
  <div class="row">
    <label><input type="checkbox" id="onlyUndone" checked /> 仅看未标</label>
    <button onclick="prevCand()">上一候选 [W]</button>
    <button onclick="nextCand()">下一候选 [S]</button>
    <button onclick="undoLast()">撤销 [U]</button>
  </div>
</header>
<div class="main">
  <div class="stage">
    <div class="canvas-wrap">
      <video id="vid" preload="auto" style="display:none"></video>
      <canvas id="view"></canvas>
    </div>
    <div class="row" style="margin-top:8px; justify-content:space-between;">
      <div class="row">
        <button onclick="stepFrame(-1)">◀ 上一帧 [A]</button>
        <button id="playBtn" onclick="togglePlay()">播放/暂停 [Space]</button>
        <button onclick="stepFrame(1)">下一帧 [D] ▶</button>
        <button onclick="jumpCandidateFrame()">回候选帧 [R]</button>
      </div>
      <div class="meta" id="frameInfo">Frame: -</div>
    </div>
  </div>
  <div class="sidebar">
    <div class="card">
      <div class="row" style="justify-content:space-between;">
        <b id="candTitle">-</b>
        <span id="candStatus" class="badge">未标</span>
      </div>
      <div class="meta" id="candMeta" style="margin-top:4px;"></div>
    </div>
    <div class="card">
      <div style="margin-bottom:4px; display:flex; justify-content:space-between;">
        <b>2.5× 局部放大镜（球/拍/阴影）</b>
        <span class="meta" id="clickInfo">点击画面可改位置</span>
      </div>
      <canvas id="zoom" width="240" height="240"></canvas>
    </div>
    <div class="card">
      <div style="margin-bottom:6px;"><b>6+1 类事件快捷键</b></div>
      <div id="labelButtons"></div>
      <div class="row" style="margin-top:6px;">
        <button id="btnOcc" onclick="toggleFlag('occluded')">遮挡 [O]</button>
        <button id="btnEdge" onclick="toggleFlag('table_edge')">擦边 [E]</button>
        <button onclick="saveLabel('contact', true)">补标漏检 [M]</button>
      </div>
    </div>
    <div class="card meta" id="statsBox">统计加载中...</div>
  </div>
</div>
<script>
const LABELS = __LABELS_JSON__;
const REVIEWER = __REVIEWER_JSON__;
document.getElementById('reviewer').textContent = REVIEWER;

let queue = [];
let doneMap = {};
let idx = 0;
let curFrame = 0;
let playing = false;
let playTimer = null;
let videoMeta = null;
let curVideoId = null;
let clickOverride = null;
let flags = { occluded: false, table_edge: false };

const video = document.getElementById('vid');
const canvas = document.getElementById('view');
const ctx = canvas.getContext('2d');
const zCanvas = document.getElementById('zoom');
const zCtx = zCanvas.getContext('2d');

function renderLabelButtons() {
  const box = document.getElementById('labelButtons');
  box.innerHTML = '';
  for (const [key, code, name] of LABELS) {
    const b = document.createElement('button');
    b.className = 'lbl-btn';
    b.innerHTML = `<span>${name}</span><span class="kbd">${key}</span>`;
    b.onclick = () => saveLabel(code, false);
    box.appendChild(b);
  }
}

async function init() {
  renderLabelButtons();
  const res = await fetch('/api/queue');
  const data = await res.json();
  queue = data.queue;
  doneMap = data.done || {};
  await refreshStats();
  if (queue.length > 0) {
    const firstUndone = queue.findIndex(q => !doneMap[q.candidate_id]);
    await loadCandidate(firstUndone >= 0 ? firstUndone : 0);
  } else {
    document.getElementById('candTitle').textContent = '队列为空';
  }
}

async function refreshStats() {
  const res = await fetch('/api/stats');
  const s = await res.json();
  document.getElementById('progress').textContent = `已标 ${s.reviewer_done}/${queue.length} (总记录 ${s.total_labels})`;
  let txt = `已标候选: ${Object.keys(doneMap).length}/${queue.length}\n`;
  txt += `各类分布: ${JSON.stringify(s.by_label)}`;
  if (s.dual_kappa !== null) {
    txt += `\n双人重合抽检 (${s.dual_pairs} 条) κ = ${s.dual_kappa.toFixed(4)}`;
  }
  document.getElementById('statsBox').textContent = txt;
}

async function loadCandidate(newIdx) {
  if (!queue.length) return;
  idx = Math.max(0, Math.min(queue.length - 1, newIdx));
  const q = queue[idx];
  clickOverride = null;
  flags = { occluded: false, table_edge: false };
  updateFlagButtons();

  document.getElementById('candTitle').textContent = `${q.candidate_id} (Fold ${q.fold})`;
  const st = document.getElementById('candStatus');
  if (doneMap[q.candidate_id]) {
    st.textContent = `已标: ${doneMap[q.candidate_id]}`;
    st.className = 'badge done';
  } else {
    st.textContent = q.auto_hint;
    st.className = 'badge hint';
  }
  document.getElementById('candMeta').innerHTML =
    `视频: ${q.video_id} (${q.frame_width}x${q.frame_height}, ${q.num_frames}f)<br>` +
    `候选帧: <b>${q.frame_id}</b> · 来源: ${q.source} · jump=${q.jump} · bend=${q.bend}<br>` +
    `台内: ${q.in_table} · 距球员: ${q.min_player_dist_1080 ?? '-'} px`;

  if (curVideoId !== q.video_id) {
    curVideoId = q.video_id;
    const mres = await fetch(`/api/video_meta/${encodeURIComponent(q.video_id)}`);
    videoMeta = await mres.json();
    await new Promise(resolve => {
      video.onloadedmetadata = () => resolve();
      video.src = `/video/${encodeURIComponent(q.video_id)}`;
    });
    canvas.width = video.videoWidth || q.frame_width;
    canvas.height = video.videoHeight || q.frame_height;
  }
  await seekFrame(q.frame_id);
}

function seekFrame(f) {
  if (!videoMeta) return Promise.resolve();
  curFrame = Math.max(0, Math.min(videoMeta.num_frames - 1, f));
  const fps = video.duration ? (videoMeta.num_frames / video.duration) : 25.0;
  const targetTime = Math.min(Math.max(0, (curFrame + 0.35) / fps), Math.max(0, video.duration - 0.005));
  if (Math.abs(video.currentTime - targetTime) < 1e-4 && video.readyState >= 2) {
    drawFrame();
    return Promise.resolve();
  }
  return new Promise(resolve => {
    const onSeeked = () => {
      video.removeEventListener('seeked', onSeeked);
      drawFrame();
      resolve();
    };
    video.addEventListener('seeked', onSeeked);
    video.currentTime = targetTime;
  });
}

function drawFrame() {
  if (!video.videoWidth) return;
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  const fMap = videoMeta.frames_by_id || {};

  // Draw +-4 trajectory polyline
  ctx.save();
  ctx.lineWidth = 2;
  ctx.strokeStyle = '#38bdf8';
  ctx.beginPath();
  let started = false;
  for (let d = -4; d <= 4; d++) {
    const rec = fMap[curFrame + d];
    if (rec && rec.ball) {
      const [bx, by] = rec.ball;
      if (!started) { ctx.moveTo(bx, by); started = true; } else { ctx.lineTo(bx, by); }
    }
  }
  ctx.stroke();

  const cur = fMap[curFrame] || {};
  for (const tb of (cur.tables || [])) {
    ctx.strokeStyle = '#e879f9';
    ctx.lineWidth = 2;
    ctx.strokeRect(tb[0], tb[1], tb[2] - tb[0], tb[3] - tb[1]);
  }
  for (const pb of (cur.players || [])) {
    ctx.strokeStyle = '#fb923c';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(pb[0], pb[1], pb[2] - pb[0], pb[3] - pb[1]);
  }
  let focusX = null, focusY = null;
  if (cur.ball) {
    [focusX, focusY] = cur.ball;
    ctx.strokeStyle = '#facc15';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.arc(focusX, focusY, 12, 0, Math.PI * 2);
    ctx.stroke();
  }
  if (clickOverride) {
    focusX = clickOverride[0]; focusY = clickOverride[1];
    ctx.strokeStyle = '#ef4444';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(focusX - 15, focusY); ctx.lineTo(focusX + 15, focusY);
    ctx.moveTo(focusX, focusY - 15); ctx.lineTo(focusX, focusY + 15);
    ctx.stroke();
  }
  ctx.restore();

  // Magnifier 2.5x
  zCtx.fillStyle = '#000';
  zCtx.fillRect(0, 0, zCanvas.width, zCanvas.height);
  if (focusX !== null && focusY !== null) {
    const cropR = 48;
    const sx = Math.max(0, Math.min(canvas.width - 2 * cropR, focusX - cropR));
    const sy = Math.max(0, Math.min(canvas.height - 2 * cropR, focusY - cropR));
    zCtx.drawImage(video, sx, sy, 2 * cropR, 2 * cropR, 0, 0, zCanvas.width, zCanvas.height);
    zCtx.strokeStyle = 'rgba(250, 204, 21, 0.8)';
    zCtx.beginPath();
    zCtx.arc((focusX - sx) * (zCanvas.width / (2 * cropR)), (focusY - sy) * (zCanvas.height / (2 * cropR)), 10, 0, Math.PI * 2);
    zCtx.stroke();
  }

  const q = queue[idx];
  document.getElementById('frameInfo').textContent =
    `Frame ${curFrame}/${videoMeta.num_frames - 1} (候选 @${q.frame_id}, 队列 ${idx + 1}/${queue.length})`;
  document.getElementById('clickInfo').textContent =
    clickOverride ? `已手动定坐标 (${clickOverride[0].toFixed(1)}, ${clickOverride[1].toFixed(1)})` : '点击画面可改位置';
}

canvas.addEventListener('click', ev => {
  const rect = canvas.getBoundingClientRect();
  const x = (ev.clientX - rect.left) * (canvas.width / rect.width);
  const y = (ev.clientY - rect.top) * (canvas.height / rect.height);
  clickOverride = [x, y];
  drawFrame();
});

function updateFlagButtons() {
  document.getElementById('btnOcc').className = flags.occluded ? 'active' : '';
  document.getElementById('btnEdge').className = flags.table_edge ? 'active' : '';
}
function toggleFlag(name) { flags[name] = !flags[name]; updateFlagButtons(); }
function stepFrame(delta) { playing = false; seekFrame(curFrame + delta); }
function jumpCandidateFrame() { playing = false; if (queue[idx]) seekFrame(queue[idx].frame_id); }
function togglePlay() {
  playing = !playing;
  if (playing) {
    playTimer = setInterval(async () => {
      if (!playing || !videoMeta) { clearInterval(playTimer); return; }
      if (curFrame + 1 >= videoMeta.num_frames) { playing = false; clearInterval(playTimer); return; }
      await seekFrame(curFrame + 1);
    }, 60);
  } else if (playTimer) {
    clearInterval(playTimer);
  }
}

function nextCand() {
  const onlyUndone = document.getElementById('onlyUndone').checked;
  if (onlyUndone) {
    for (let i = idx + 1; i < queue.length; i++) {
      if (!doneMap[queue[i].candidate_id]) return loadCandidate(i);
    }
  }
  return loadCandidate(idx + 1);
}
function prevCand() { return loadCandidate(idx - 1); }

async function saveLabel(label, manual) {
  if (!queue.length) return;
  playing = false;
  const q = queue[idx];
  const fMap = videoMeta.frames_by_id || {};
  const curBall = (fMap[curFrame] || {}).ball || null;
  const xy = clickOverride || curBall || [q.x, q.y];
  const payload = {
    candidate_id: manual ? null : q.candidate_id,
    video_id: q.video_id,
    source_group: q.source_group,
    fold: q.fold,
    overlap_15pct: q.overlap_15pct,
    source: manual ? 'manual_full_video' : q.source,
    frame_id: curFrame,
    x: xy[0],
    y: xy[1],
    frame_width: q.frame_width,
    frame_height: q.frame_height,
    label,
    occluded: flags.occluded,
    table_edge: flags.table_edge,
    reviewer: REVIEWER,
  };
  await fetch('/api/label', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!manual) {
    doneMap[q.candidate_id] = label;
    await refreshStats();
    await nextCand();
  } else {
    await refreshStats();
    alert(`已补标漏检 ${label} @ frame ${curFrame}`);
  }
}

async function undoLast() {
  const res = await fetch('/api/undo', { method: 'POST' });
  const data = await res.json();
  if (data.removed && data.removed.candidate_id) {
    delete doneMap[data.removed.candidate_id];
  }
  await refreshStats();
  await loadCandidate(idx);
}

window.addEventListener('keydown', ev => {
  if (ev.target.tagName === 'INPUT') return;
  const k = ev.key.toLowerCase();
  if (k === 'a' || ev.key === 'ArrowLeft') { ev.preventDefault(); stepFrame(-1); }
  else if (k === 'd' || ev.key === 'ArrowRight') { ev.preventDefault(); stepFrame(1); }
  else if (k === 'w' || ev.key === 'ArrowUp') { ev.preventDefault(); prevCand(); }
  else if (k === 's' || ev.key === 'ArrowDown') { ev.preventDefault(); nextCand(); }
  else if (k === ' ') { ev.preventDefault(); togglePlay(); }
  else if (k === 'r') { jumpCandidateFrame(); }
  else if (k === 'o') { toggleFlag('occluded'); }
  else if (k === 'e') { toggleFlag('table_edge'); }
  else if (k === 'm') { saveLabel('contact', true); }
  else if (k === 'u') { undoLast(); }
  else {
    const found = LABELS.find(([key]) => key === k);
    if (found) saveLabel(found[1], false);
  }
});

init();
</script>
</body>
</html>
"""


class ReviewState:
    def __init__(self, data_dir: Path, queue_path: Path, labels_path: Path,
                 reviewer: str, fold: int | None, overlap_only: bool) -> None:
        self.data_dir = data_dir
        self.queue_path = queue_path
        self.labels_path = labels_path
        self.reviewer = reviewer
        self.lock = threading.Lock()
        self.queue: list[dict] = []
        for line in queue_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if fold is not None and int(item["fold"]) != fold:
                continue
            if overlap_only and not item.get("overlap_15pct"):
                continue
            self.queue.append(item)
        self.video_docs: dict[str, dict] = {}

    def load_video_doc(self, video_id: str) -> dict:
        if video_id not in self.video_docs:
            grp, clip = video_id.split("_", 1)
            path = self.data_dir / "annotations" / grp / f"{clip}.json"
            self.video_docs[video_id] = json.loads(path.read_text(encoding="utf-8"))
        return self.video_docs[video_id]

    def read_labels(self) -> list[dict]:
        if not self.labels_path.exists():
            return []
        return [json.loads(line) for line in self.labels_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def done_map_for_reviewer(self) -> dict[str, str]:
        done: dict[str, str] = {}
        for row in self.read_labels():
            if row.get("reviewer") == self.reviewer and row.get("candidate_id"):
                done[row["candidate_id"]] = row["label"]
        return done


def make_handler(state: ReviewState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_json(self, obj: dict, status: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/":
                html = HTML_PAGE.replace("__LABELS_JSON__", json.dumps(LABELS, ensure_ascii=False))
                html = html.replace("__REVIEWER_JSON__", json.dumps(state.reviewer, ensure_ascii=False))
                raw = html.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/api/queue":
                with state.lock:
                    done = state.done_map_for_reviewer()
                self._send_json({"queue": state.queue, "done": done})
                return

            if path == "/api/stats":
                with state.lock:
                    rows = state.read_labels()
                by_label = Counter(r["label"] for r in rows)
                rev_done = len({r["candidate_id"] for r in rows if r.get("reviewer") == state.reviewer and r.get("candidate_id")})
                # Compute Cohen's kappa across first 2 reviewers sharing candidates.
                by_cand: dict[str, dict[str, str]] = defaultdict(dict)
                reviewers = sorted({r["reviewer"] for r in rows if r.get("reviewer")})
                for r in rows:
                    if r.get("candidate_id"):
                        by_cand[r["candidate_id"]][r["reviewer"]] = r["label"]
                dual_pairs: list[tuple[str, str]] = []
                if len(reviewers) >= 2:
                    r0, r1 = reviewers[0], reviewers[1]
                    for m in by_cand.values():
                        if r0 in m and r1 in m:
                            dual_pairs.append((m[r0], m[r1]))
                kappa = cohen_kappa(dual_pairs)
                self._send_json({
                    "total_labels": len(rows),
                    "reviewer_done": rev_done,
                    "by_label": dict(by_label),
                    "dual_pairs": len(dual_pairs),
                    "dual_kappa": kappa,
                })
                return

            if path.startswith("/api/video_meta/"):
                vid = path.split("/api/video_meta/", 1)[1]
                doc = state.load_video_doc(vid)
                frames_by_id = {}
                for fr in doc["frames"]:
                    fid = int(fr["frame_id"])
                    balls = [b for a in fr["annotations"] if a["label"] == "ball" for b in a["bbox_xyxy"]]
                    ball_xy = [(balls[0][0] + balls[0][2]) / 2.0, (balls[0][1] + balls[0][3]) / 2.0] if len(balls) == 1 else None
                    tables = [b for a in fr["annotations"] if a["label"] == "table" for b in a["bbox_xyxy"]]
                    players = [b for a in fr["annotations"] if a["label"] == "player" for b in a["bbox_xyxy"]]
                    frames_by_id[fid] = {"ball": ball_xy, "tables": tables, "players": players}
                self._send_json({
                    "video_id": vid,
                    "num_frames": int(doc["num_frames"]),
                    "frame_width": int(doc["frame_width"]),
                    "frame_height": int(doc["frame_height"]),
                    "frames_by_id": frames_by_id,
                })
                return

            if path.startswith("/video/"):
                vid = path.split("/video/", 1)[1]
                doc = state.load_video_doc(vid)
                vpath = (state.data_dir / doc["video_path"]).resolve()
                if not vpath.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND, "Video missing")
                    return
                size = vpath.stat().st_size
                range_hdr = self.headers.get("Range")
                start, end = 0, size - 1
                status = 200
                if range_hdr:
                    m = re.match(r"bytes=(\d+)-(\d*)", range_hdr)
                    if m:
                        start = int(m.group(1))
                        if m.group(2):
                            end = min(int(m.group(2)), size - 1)
                        status = 206
                length = end - start + 1
                self.send_response(status)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(length))
                if status == 206:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.end_headers()
                with vpath.open("rb") as fh:
                    fh.seek(start)
                    remaining = length
                    while remaining > 0:
                        chunk = fh.read(min(65536, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b"{}"
            if parsed.path == "/api/label":
                row = json.loads(body.decode("utf-8"))
                with state.lock:
                    state.labels_path.parent.mkdir(parents=True, exist_ok=True)
                    with state.labels_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                self._send_json({"ok": True})
                return
            if parsed.path == "/api/undo":
                removed = None
                with state.lock:
                    rows = state.read_labels()
                    for i in range(len(rows) - 1, -1, -1):
                        if rows[i].get("reviewer") == state.reviewer:
                            removed = rows.pop(i)
                            break
                    if removed is not None:
                        state.labels_path.write_text(
                            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                            encoding="utf-8",
                        )
                self._send_json({"ok": True, "removed": removed})
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="NB06: Local web review tool for 6-class event labeling.")
    ap.add_argument("--reviewer", required=True, help="Reviewer name, e.g. alice or bob")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--fold", type=int, default=None, help="Filter candidates by fold (0..4)")
    ap.add_argument("--overlap-only", action="store_true", help="Only show 15%% dual-review overlap subset")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--queue", default=str(ROOT / "eval_cv" / "event_queue_154.jsonl"))
    ap.add_argument("--labels", default=str(ROOT / "eval_cv" / "event_labels_154.jsonl"))
    args = ap.parse_args()

    data_dir = find_pp_train_data(args.data_dir)
    state = ReviewState(
        data_dir=data_dir,
        queue_path=Path(args.queue),
        labels_path=Path(args.labels),
        reviewer=args.reviewer,
        fold=args.fold,
        overlap_only=args.overlap_only,
    )
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(state))
    print(f"NB06 Review UI running at http://127.0.0.1:{args.port}/ (reviewer={args.reviewer}, queue={len(state.queue)})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Shutting down...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
