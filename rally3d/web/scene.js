// Table-centred metres. X spans the width, Y points to the far end, Z is up.
import { buildTrack, between, playersAt, viewPlayers, valid } from './track.js';
export { valid, has3d } from './track.js';
const HALF_WIDTH = 0.7625, HALF_LENGTH = 1.37, FLOOR = -0.76;
export const BONES = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24], [23, 25], [25, 27], [24, 26], [26, 28], [27, 29], [29, 31], [28, 30], [30, 32]];
const dot = (a, b) => a.reduce((v, n, i) => v + n * b[i], 0);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = a => { const l = Math.hypot(...a); return a.map(v => v / l); };
const xyz = s => [s.x, s.y, s.z];
const ground = (x, y) => [x, y, FLOOR];
const presets = { orbit: [-.42, .41], top: [-Math.PI / 2, Math.PI / 2 - .001], side: [-.001, .11] };
const clamp = (n, min, max) => Math.min(max, Math.max(min, n));
export function fitCanvas(canvas) {
    const { width, height } = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.round(width * dpr), h = Math.round(height * dpr);
    if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, width, height };
}
export class ReplayScene {
    constructor(canvas, onOrbit) {
        this.canvas = canvas;
        this.onOrbit = onOrbit;
        this.layers = { path: true, events: true, players: true, pose: true };
        this.view = 'orbit';
        [this.azimuth, this.elevation] = presets.orbit;
        this.zoom = 1;
        this.current = 0;
        this.data = null;
        this.staticCanvas = document.createElement('canvas');
        this.time = 0;
        this.continuous = true;
        this.framing = [];
        this.dirty = true;
        this.pending = false;
        this.resize = new ResizeObserver(() => this.invalidate());
        this.resize.observe(canvas);
        let drag = null;
        canvas.addEventListener('pointerdown', e => {
            if (e.button !== 0)
                return;
            drag = { x: e.clientX, y: e.clientY };
            canvas.setPointerCapture(e.pointerId);
        });
        canvas.addEventListener('pointermove', e => {
            if (!drag)
                return;
            this.azimuth -= (e.clientX - drag.x) * .009;
            this.elevation = clamp(this.elevation + (e.clientY - drag.y) * .008, .06, 1.565);
            drag = { x: e.clientX, y: e.clientY };
            this.view = 'orbit';
            this.onOrbit();
            this.invalidate();
        });
        for (const name of ['pointerup', 'pointercancel', 'lostpointercapture'])
            canvas.addEventListener(name, () => { drag = null; });
        canvas.addEventListener('wheel', e => {
            e.preventDefault();
            this.zoom = clamp(this.zoom * Math.exp(-e.deltaY * .001), .55, 2.8);
            this.invalidate();
        }, { passive: false });
        canvas.addEventListener('dblclick', () => { this.zoom = 1; this.setView(this.view); });
    }
    setView(view) { this.view = view; [this.azimuth, this.elevation] = presets[view]; this.zoom = 1; this.invalidate(); }
    setData(data, continuous = this.continuous) {
        this.data = data;
        this.continuous = continuous;
        this.track = buildTrack(data.samples, continuous, data.events);
        this.range = undefined;
        this.framing = [];
        for (const x of [-HALF_WIDTH, HALF_WIDTH])
            for (const y of [-HALF_LENGTH, HALF_LENGTH])
                this.framing.push([x, y, 0], [x, y, FLOOR]);
        const stride = Math.max(1, Math.floor(data.samples.length / 450));
        for (let i = 0; i < data.samples.length; i += stride) {
            const s = data.samples[i];
            const p = this.track.frames[i];
            if (p)
                this.framing.push(xyz(p));
            for (const person of viewPlayers(s, continuous)) {
                if (!person.position || Math.abs(person.position[1]) > 3.25 || Math.abs(person.position[0]) > 1.8)
                    continue;
                this.framing.push(person.position);
                if (person.joints3d?.[0])
                    this.framing.push(person.joints3d[0]);
            }
        }
        this.setFrame(0);
        this.invalidate();
    }
    setFrame(index, range = null) {
        if (this.range !== range) {
            // Filter once when entering a rally. Redraws and scrubbing within
            // it should not scan every event and every path in a long match.
            this.range = range;
            this.paths = this.track.paths;
            this.events = this.data.events;
            if (range) {
                const from = this.data.byFrame.get(range.start_frame).t;
                const to = this.data.byFrame.get(range.end_frame).t;
                this.paths = this.paths.filter(path => path[0].t <= to && path.at(-1).t >= from)
                    .map(path => path.filter(p => p.t >= from && p.t <= to)).filter(path => path.length);
                this.events = this.events.filter(e => e.frame >= range.start_frame && e.frame <= range.end_frame);
            }
            this.dirty = true;
        }
        this.current = index;
        this.time = this.data.samples[index].t;
        this.request();
    }
    setTime(time) {
        if (!this.continuous || !this.data)
            return;
        const s = this.data.samples[this.current], next = this.data.samples[this.current+1];
        this.time = s.frame === this.range?.end_frame ? s.t : clamp(time, s.t, next?.t ?? s.t);
        this.request();
    }
    invalidate() { this.dirty = true; this.request(); }
    request() { if (this.pending)
        return; this.pending = true; requestAnimationFrame(() => { this.pending = false; this.draw(); }); }
    prepare(w, h) {
        const c = Math.cos(this.elevation), direction = [c * Math.cos(this.azimuth), c * Math.sin(this.azimuth), Math.sin(this.elevation)];
        const target = [0, 0, .04], distance = 10;
        this.eye = target.map((n, i) => n + distance * direction[i]);
        this.forward = direction.map(v => -v);
        this.right = unit(cross(this.forward, [0, 0, 1]));
        this.up = cross(this.right, this.forward);
        // Fit both extents together so a near player on one side does not
        // force the table into a small symmetric box around the screen centre.
        let left = 0, right = 0, bottom = 0, top = 0;
        for (const p of this.framing) {
            const [x, y, depth] = this.camera(p);
            if (depth < 1)
                continue;
            left = Math.min(left, x/depth);
            right = Math.max(right, x/depth);
            bottom = Math.min(bottom, y/depth);
            top = Math.max(top, y/depth);
        }
        const scale = Math.min(w * .92/(right-left), h * .82/(top-bottom), h * 4.2);
        this.cx = w * .5 - (left+right) * scale/2;
        this.cy = h * .5 + (bottom+top) * scale/2;
        this.scale = scale * this.zoom;
    }
    camera(p) { const v = p.map((n, i) => n - this.eye[i]); return [dot(v, this.right), dot(v, this.up), dot(v, this.forward)]; }
    screen(q) { return [this.cx + q[0] * this.scale / q[2], this.cy - q[1] * this.scale / q[2]]; }
    project(p) { const q = this.camera(p); return q[2] > .22 ? this.screen(q) : null; }
    line(a, b, color, width = 1, dash = []) {
        let q = this.camera(a), r = this.camera(b);
        if (q[2] < .22 && r[2] < .22)
            return;
        if (q[2] < .22 || r[2] < .22) {
            const f = (.22 - q[2]) / (r[2] - q[2]), p = q.map((n, i) => n + f * (r[i] - n));
            if (q[2] < .22)
                q = p;
            else
                r = p;
        }
        const start = this.screen(q), end = this.screen(r), g = this.g;
        g.beginPath();
        g.moveTo(...start);
        g.lineTo(...end);
        g.strokeStyle = color;
        g.lineWidth = width;
        g.setLineDash(dash);
        g.stroke();
        g.setLineDash([]);
    }
    polygon(points, color, stroke) {
        const pts = points.map(p => this.project(p));
        if (pts.some(p => !p))
            return;
        const g = this.g;
        g.beginPath();
        g.moveTo(...pts[0]);
        for (const pt of pts.slice(1))
            g.lineTo(...pt);
        g.closePath();
        g.fillStyle = color;
        g.fill();
        if (stroke) {
            g.strokeStyle = stroke;
            g.lineWidth = 1;
            g.stroke();
        }
    }
    ring(p, r, color, width = 1.4) {
        const g = this.g;
        g.beginPath();
        let started = false;
        for (let i = 0; i <= 32; i++) {
            const t = i * Math.PI / 16, pt = this.project([p[0] + r * Math.cos(t), p[1] + r * Math.sin(t), p[2]]);
            if (!pt)
                continue;
            if (started)
                g.lineTo(...pt);
            else {
                g.moveTo(...pt);
                started = true;
            }
        }
        g.strokeStyle = color;
        g.lineWidth = width;
        g.stroke();
    }
    ball(p, r, color, outline) {
        const pt = this.project(p);
        if (!pt)
            return;
        const g = this.g;
        g.beginPath();
        g.arc(pt[0], pt[1], r, 0, 2 * Math.PI);
        g.fillStyle = color;
        g.fill();
        if (outline) {
            g.strokeStyle = outline;
            g.lineWidth = 1.5;
            g.stroke();
        }
    }
    background(w, h) {
        const g = this.g, grad = g.createRadialGradient(w * .51, h * .40, h * .06, w * .5, h * .5, Math.max(w * .6, h * .73));
        grad.addColorStop(0, '#2d3831');
        grad.addColorStop(.65, '#1e2822');
        grad.addColorStop(1, '#17201b');
        g.fillStyle = grad;
        g.fillRect(0, 0, w, h);
        for (let i = -14; i <= 14; i++) {
            const n = i * .5, col = i % 2 === 0 ? '#697c6c36' : '#697c6c1b';
            this.line(ground(n, -7), ground(n, 7), col, .85);
            this.line(ground(-7, n), ground(7, n), col, .85);
        }
        const outline = [ground(-2.5, -4), ground(2.5, -4), ground(2.5, 4), ground(-2.5, 4)];
        for (let i = 0; i < 4; i++)
            this.line(outline[i], outline[(i + 1) % 4], '#778c764e', 1);
        // Elliptical table shadow in the ground plane.
        for (let layer = 3; layer > 0; layer--) {
            const pts = [];
            for (let n = 0; n < 50; n++) {
                const t = n * Math.PI / 25;
                pts.push(ground((.84 + layer * .065) * Math.cos(t) + .06, (1.45 + layer * .09) * Math.sin(t) + .08));
            }
            this.polygon(pts, '#080f0b22');
        }
        const W = HALF_WIDTH, L = HALF_LENGTH, top = [[-W, -L, 0], [W, -L, 0], [W, L, 0], [-W, L, 0]];
        const legs = [[-.61, -1.03], [.61, -1.03], [-.61, 1.03], [.61, 1.03]];
        legs.sort((a, b) => this.camera([...b, 0])[2] - this.camera([...a, 0])[2]);
        for (const [x, y] of legs) {
            this.line([x, y, -.09], ground(x, y), '#0a1516', 5);
            this.line([x - .01, y, -.1], [x - .01, y, -.70], '#657878', 1.5);
            this.line(ground(x - .047, y), ground(x + .047, y), '#0b1512', 4);
        }
        for (const x of [-.61, .61])
            this.line([x, -1.03, -.45], [x, 1.03, -.45], '#4c605d', 2.4);
        for (const y of [-1.03, 1.03])
            this.line([-.61, y, -.42], [.61, y, -.42], '#6c7c76', 2.4);
        const faces = top.map((p, i) => { const q = top[(i + 1) % 4]; return [p, q, [q[0], q[1], -.09], [p[0], p[1], -.09]]; });
        faces.sort((a, b) => b.reduce((v, p) => v + this.camera(p)[2], 0) - a.reduce((v, p) => v + this.camera(p)[2], 0));
        for (const face of faces)
            this.polygon(face, '#18312e', '#516d65');
        this.polygon(top, '#32615b', '#91b4a9');
        const corners = top.map(p => [p[0] * .986, p[1] * .991, .001]);
        for (let i = 0; i < 4; i++)
            this.line(corners[i], corners[(i + 1) % 4], '#dfebdb', 1.55);
        this.line([0, -L, .002], [0, L, .002], '#cfdfd1', 1.1);
        this.net();
    }
    net() {
        const n = HALF_WIDTH + .1525, h = .1525;
        this.polygon([[-n, 0, .002], [n, 0, .002], [n, 0, h], [-n, 0, h]], '#0f1a1ac9');
        for (let i = -27; i <= 27; i++)
            this.line([n * i / 27, 0, .004], [n * i / 27, 0, h], '#afc9bc66', .53);
        for (let i = 1; i < 6; i++)
            this.line([-n, 0, h * i / 6], [n, 0, h * i / 6], '#adc9bb70', .55);
        for (const x of [-n, n])
            this.line([x, 0, -.035], [x, 0, h + .012], '#d8dfd1', 1.6);
        this.line([-n, 0, h], [n, 0, h], '#ebece0', 2);
    }
    path(samples, color, width) {
        if (!samples.length)
            return;
        const g = this.g;
        g.beginPath();
        let start = true;
        for (const s of samples) {
            const p = this.project(xyz(s));
            if (!p) {
                start = true;
                continue;
            }
            if (start) {
                g.moveTo(...p);
                start = false;
            }
            else
                g.lineTo(...p);
        }
        g.strokeStyle = color;
        g.lineWidth = width;
        g.stroke();
        if (samples.length === 1)
            this.ball(xyz(samples[0]), 1.75, color);
    }
    player(person, i) {
        const color = person.position ? (person.position[1] < 0 ? '#a7baf9' : '#94d5cb')
            : (person.id ?? i) % 2 ? '#a7baf9' : '#94d5cb';
        if (this.layers.players && person.position?.length === 3 && valid(...person.position)) {
            this.ring(person.position, .115, color, 1.6);
            this.ball(person.position, 2.4, color);
        }
        const j = person.joints3d;
        if (!this.layers.pose || !Array.isArray(j))
            return;
        // Connect a cropped upper body to its approximate position without
        // drawing inferred legs as measured joints.
        if (this.layers.players && person.position && person.source && !j[27] && !j[28]) {
            const [a, b] = j[23] && j[24] ? [j[23], j[24]] : [j[11], j[12]];
            if (a && b)
                this.line(a.map((v, k) => (v+b[k])/2), person.position, color + '87', 1.2, [3, 4]);
        }
        const size = clamp(this.scale / 880, .68, 2.2);
        if (j[11] && j[12] && j[23] && j[24])
            this.polygon([j[11], j[12], j[24], j[23]], color + '36');
        if (j[0] && j[11] && j[12])
            this.line(j[0], j[11].map((v, k) => (v + j[12][k])/2), color, 3.5 * size);
        for (const [a, b] of BONES)
            if (j[a] && j[b] && valid(...j[a], ...j[b]))
                this.line(j[a], j[b], color, (a >= 23 ? 3.8 : 3.1) * size);
        for (const joint of [0, 11, 12, 15, 16, 23, 24, 27, 28])
            if (j[joint] && valid(...j[joint]))
                this.ball(j[joint], (joint === 0 ? 6 : 2.35) * size, color);
    }
    overview(shot) {
        const ctx = this.g;
        for (const path of this.paths) {
            if (path[0].shot !== shot)
                continue;
            let start = 0;
            for (let i = 1; i <= path.length; i++) {
                if (i < path.length && path[i].kind === path[start].kind)
                    continue;
                const kind = path[start].kind;
                const extra = kind === 'projected' || kind === 'bridge';
                ctx.setLineDash(extra ? [2, 4] : kind === 'sensitive' ? [6, 4] : []);
                this.path(path.slice(start, i+1), extra ? '#cdb6ff89' : '#ffbc748a', 1.5);
                start = i;
            }
            ctx.setLineDash([]);
        }
    }
    history(current, ball) {
        // The trail spans strokes and survives temporary loss, even on seek.
        const ctx = this.g, now = this.time;
        for (const path of this.paths) {
            if (path[0].shot !== current.shot || path[0].t > now || path.at(-1).t < now - 1.25)
                continue;
            let left = 0, right = path.length;
            while (left < right) {
                const mid = (left+right) >>> 1;
                if (path[mid].t < now - 1.25)
                    left = mid + 1;
                else
                    right = mid;
            }
            let prev = null;
            for (let i = left; i < path.length; i++) {
                const point = path[i];
                const p = point.t <= now ? point : ball;
                if (prev && p && prev.run === p.run && p.t > prev.t) {
                    const heat = Math.pow(clamp(1 - (now - p.t)/1.25, 0, 1), 1.4);
                    ctx.globalAlpha = heat;
                    this.line(xyz(prev), xyz(p), heat > .74 ? '#fff2c5' : '#ffb468', 1.6 + 2.2*heat);
                }
                if (point.t > now)
                    break;
                prev = point;
            }
            ctx.globalAlpha = 1;
        }
    }
    draw() {
        const { ctx, width: w, height: h } = fitCanvas(this.canvas);
        if (!w || !h)
            return;
        const current = this.data?.samples[this.current];
        if (this.dirty || this.cachedShot !== current?.shot || this.cachedPath !== this.layers.path) {
            this.prepare(w, h);
            const bg = this.staticCanvas;
            bg.width = this.canvas.width;
            bg.height = this.canvas.height;
            this.g = bg.getContext('2d');
            this.g.setTransform(bg.width / w, 0, 0, bg.height / h, 0, 0);
            this.background(w, h);
            this.cachedShot = current?.shot;
            this.cachedPath = this.layers.path;
            if (current && this.layers.path)
                this.overview(current.shot);
            this.dirty = false;
        }
        this.g = ctx;
        ctx.drawImage(this.staticCanvas, 0, 0, w, h);
        if (!current)
            return;
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        const a = this.track.frames[this.current], b = this.track.frames[this.current+1];
        const ball = this.continuous && a && b && a.chunk === b.chunk ? between(a, b, this.time) : a;
        this.history(current, ball);
        if (this.layers.events) {
            for (const ev of this.events) {
                if (!valid(ev.x, ev.y) || ev.type !== 'bounce' || this.data.byFrame.get(ev.frame)?.shot !== current.shot)
                    continue;
                const p = [ev.x, ev.y, .004];
                this.ring(p, .046, '#73d6c8');
                this.ball(p, 1.9, '#81e5d4');
                const age = this.time - (ev.fitted_t ?? ev.t);
                const contact = this.track.frames[this.data.indices.get(ev.frame)];
                if (age >= 0 && age < .32 && (!this.continuous || (contact &&
                    Math.hypot(contact.x-ev.x, contact.y-ev.y) < .6 && contact.z < .26))) {
                    ctx.globalAlpha = 1-age/.32;
                    this.ring(p, .055 + age*.45, '#acfff2', 2);
                    ctx.globalAlpha = 1;
                }
            }
        }
        const people = playersAt(current, this.data.samples[this.current+1], this.time, this.continuous);
        for (const [i, p] of people.entries())
            this.player(p, i);
        if (ball) {
            const p = xyz(ball);
            const inTable = Math.abs(p[0]) <= HALF_WIDTH && Math.abs(p[1]) <= HALF_LENGTH;
            const floorPt = [p[0], p[1], inTable ? .005 : FLOOR];
            this.line(p, floorPt, '#fff2ca8c', 1, [2, 4]);
            this.ring(floorPt, .035, '#efdbb3aa', 1);
            this.ball(p, 12, '#ffbf6f24');
            this.ball(p, 7.5, '#ffb65342');
            this.ball(p, 4.8, '#ffb247', '#fff4d3');
        }
    }
}
