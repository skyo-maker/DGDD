import { $, frameUrl, contain, icon } from './ui.js';
import { fitCanvas, valid, BONES } from './scene.js';
import { viewPoint, viewPlayers, has3d } from './track.js';
function indexAt(samples, time) {
    let left = 0, right = samples.length - 1;
    while (left < right) {
        const mid = Math.ceil((left + right) / 2);
        if (samples[mid].t <= time + .0001)
            left = mid;
        else
            right = mid - 1;
    }
    return left;
}
export class Playback {
    constructor(onFrame, onTime) {
        this.onFrame = onFrame;
        this.onTime = onTime;
        this.continuous = true;
        this.video = $('video');
        this.still = $('still');
        this.canvas = $('overlay-canvas');
        this.playing = false;
        this.rate = 1;
        this.requestId = 0;
        this.data = null;
        this.index = 0;
        this.pose = true;
        this.people = true;
        this.video.addEventListener('error', () => { this.jpegOnly = true; if (this.playing)
            this.startStillClock();
        else if (this.data)
            this.loadStill(this.index); });
        this.video.addEventListener('ended', () => {
            if (this.playing && !this.finishRange(this.data.samples.length))
                this.seek(this.data.samples.length - 1);
        });
        new ResizeObserver(() => this.drawOverlay()).observe(this.canvas);
        $('overlay').onchange = () => this.drawOverlay();
    }
    setData(data, openingRange = null) {
        this.pause(false);
        this.requestId++;
        this.jpegOnly = false;
        this.data = data;
        this.index = 0;
        this.displayIndex = null;
        // Never show the previous match under a new title while the first
        // decoded frame is still on its way.
        this.still.hidden = true;
        this.video.style.visibility = 'hidden';
        this.drawOverlay();
        $('source-frame').textContent = '正在载入…';
        this.video.src = data.video_url || '/api/sessions/' + encodeURIComponent(data.id) + '/video';
        this.video.load();
        // Open on a supported flight near the table. A visible player skeleton is
        // valuable context, especially when several fitted intervals are available.
        let first = openingRange ? data.indices.get(openingRange.start_frame) : 0, bestScore = -Infinity;
        for (const [index, s] of data.samples.entries()) {
            if (openingRange && s.frame < openingRange.start_frame)
                continue;
            if (openingRange && s.frame > openingRange.end_frame)
                break;
            const point = viewPoint(s, this.continuous);
            if (!point)
                continue;
            const seg = data.segmentInfo.get(s.segment);
            const pose = viewPlayers(s, this.continuous).some(p => p.joints3d?.some(Boolean));
            const aboveTable = Math.abs(point.y) < 1.7 && Math.abs(point.x) < 1.2;
            const contactOffset = seg ? Math.min(10, Math.abs(s.frame - seg.contact_frame + 2)) : 0;
            const score = (pose ? 24 : 0) + (aboveTable ? 8 : 0) + (has3d(s) ? 12 : 0)
                + (seg?.observations || 0) * .7 - contactOffset;
            if (score > bestScore) {
                first = index;
                bestScore = score;
            }
        }
        this.seek(Math.max(0, first));
    }
    updateButton() {
        $('play').setAttribute('aria-label', this.playing ? '暂停' : '播放');
        icon($('play'), this.playing ? 'pause' : 'play');
    }
    pause(refresh = true) {
        const was = this.playing;
        this.playing = false;
        this.run = (this.run || 0) + 1;
        this.video.pause();
        this.updateButton();
        if (was && refresh && this.data) {
            this.onFrame(this.index);
            this.loadStill(this.index);
        }
    }
    change(index) {
        this.index = index;
        this.onFrame(index);
    }
    seek(index) {
        if (!this.data)
            return;
        this.pause(false);
        const n = Math.max(0, Math.min(this.data.samples.length - 1, index));
        this.change(n);
        this.loadStill(n);
    }
    loadStill(index) {
        const token = ++this.requestId, img = new Image(), url = frameUrl(this.data.id, this.data.samples[index].frame);
        img.onload = () => {
            if (token !== this.requestId)
                return;
            this.still.src = url;
            this.still.hidden = false;
            this.video.style.visibility = 'hidden';
            this.displayIndex = index;
            this.drawOverlay();
        };
        img.onerror = () => {
            if (token !== this.requestId)
                return;
            this.still.hidden = true;
            if (!this.jpegOnly) {
                this.video.style.visibility = 'visible';
                this.video.currentTime = this.data.samples[index].t;
                this.displayIndex = index;
            }
            else {
                this.displayIndex = null;
                this.video.style.visibility = 'hidden';
                $('source-frame').textContent = '本帧无法解码';
            }
            this.drawOverlay();
        };
        img.src = url;
    }
    setRate(rate) {
        this.rate = rate;
        this.video.playbackRate = rate;
        if (this.playing && this.jpegOnly)
            this.startStillClock();
    }
    finishRange(i) {
        if (!this.playRange || i <= this.playRange.end)
            return false;
        const { next, end } = this.playRange;
        this.seek(next ?? end);
        if (next !== null)
            this.toggle();
        return true;
    }
    async toggle() {
        if (!this.data)
            return;
        if (this.playing) {
            this.pause();
            return;
        }
        if (this.playRange) {
            const { start, end } = this.playRange;
            if (this.index < start || this.index >= end)
                this.seek(start);
        } else if (this.index === this.data.samples.length - 1)
            this.seek(0);
        const token = ++this.run;
        this.playing = true;
        this.updateButton();
        if (this.jpegOnly) {
            this.startStillClock();
            return;
        }
        try {
            this.video.currentTime = this.data.samples[this.index].t + .00005;
            this.video.playbackRate = this.rate;
            await this.video.play();
            if (!this.playing || token !== this.run)
                return;
            this.requestId++;
            this.video.style.visibility = 'visible';
            this.still.hidden = true;
            const advance = t => {
                const i = indexAt(this.data.samples, t);
                if (this.finishRange(i) || (this.playRange && i < this.playRange.start))
                    return;
                this.displayIndex = i;
                if (i !== this.index)
                    this.change(i);
                this.drawOverlay();
            };
            advance(this.video.currentTime);
            if (token !== this.run)
                return;
            if (this.video.requestVideoFrameCallback) {
                // Source overlays stay locked to decoded frames. Animate only
                // the court between successive presentation timestamps.
                let stamp = this.data.samples[this.index].t, shown = performance.now();
                const tick = (_, meta) => {
                    if (!this.playing || this.jpegOnly || token !== this.run)
                        return;
                    advance(meta.mediaTime);
                    if (token !== this.run)
                        return;
                    stamp = meta.mediaTime;
                    shown = meta.expectedDisplayTime;
                    this.video.requestVideoFrameCallback(tick);
                };
                const animate = now => {
                    if (!this.playing || this.jpegOnly || token !== this.run)
                        return;
                    this.onTime(stamp + Math.max(0, now-shown)*.001*this.rate);
                    requestAnimationFrame(animate);
                };
                this.video.requestVideoFrameCallback(tick);
                requestAnimationFrame(animate);
            }
            else {
                const tick = () => {
                    if (!this.playing || this.jpegOnly || token !== this.run)
                        return;
                    advance(this.video.currentTime);
                    if (token !== this.run)
                        return;
                    this.onTime(this.video.currentTime);
                    requestAnimationFrame(tick);
                };
                requestAnimationFrame(tick);
            }
        }
        catch {
            if (!this.playing || token !== this.run)
                return;
            this.jpegOnly = true;
            this.startStillClock();
        }
    }
    startStillClock() {
        // Wait for each source frame before advancing. Slow decoders drop frames against
        // the PTS clock without drawing coordinates over an earlier photograph.
        const token = ++this.run, now = performance.now(), start = this.data.samples[this.index].t;
        const tick = () => {
            if (!this.playing || token !== this.run)
                return;
            const t = start + (performance.now() - now) * .001 * this.rate;
            const i = indexAt(this.data.samples, t), s = this.data.samples[i];
            if (this.finishRange(t >= this.data.duration ? this.data.samples.length : i))
                return;
            if (i === this.data.samples.length - 1 && !this.playRange) {
                this.seek(i);
                return;
            }
            if (i === this.displayIndex) {
                this.onTime(t);
                requestAnimationFrame(tick);
                return;
            }
            const url = frameUrl(this.data.id, s.frame), im = new Image();
            im.onload = () => {
                if (!this.playing || token !== this.run)
                    return;
                this.requestId++;
                this.video.style.visibility = 'hidden';
                this.still.src = url;
                this.still.hidden = false;
                this.displayIndex = i;
                this.change(i);
                this.drawOverlay();
                requestAnimationFrame(tick);
            };
            im.onerror = () => {
                if (!this.playing || token !== this.run)
                    return;
                this.pause();
                $('source-frame').textContent = '本帧无法解码';
            };
            im.src = url;
        };
        requestAnimationFrame(tick);
    }
    drawOverlay() {
        const { ctx, width, height } = fitCanvas(this.canvas);
        ctx.clearRect(0, 0, width, height);
        if (!this.data || this.displayIndex == null || !width)
            return;
        const d = this.data, s = d.samples[this.displayIndex];
        $('source-frame').textContent = 'F ' + s.frame;
        if (!$('overlay').checked)
            return;
        const m = contain(width, height, d.width, d.height), xy = ([u, v]) => [m.x + u * m.scale, m.y + v * m.scale];
        const corners = s.table_corners;
        if (corners?.length === 4 && corners.every(p => Array.isArray(p) && valid(...p))) {
            ctx.beginPath();
            ctx.moveTo(...xy(corners[0]));
            for (const p of corners.slice(1))
                ctx.lineTo(...xy(p));
            ctx.closePath();
            ctx.strokeStyle = '#98ddcda0';
            ctx.lineWidth = 1;
            ctx.stroke();
        }
        for (const [i, player] of (s.players || []).entries()) {
            ctx.strokeStyle = (player.id ?? i) % 2 ? '#a7baf9bf' : '#94d5cbbf';
            ctx.lineWidth = 1.1;
            if (this.people && player.box?.length === 4 && valid(...player.box)) {
                const [a, b, c, e] = player.box, [x, y] = xy([a, b]);
                ctx.strokeRect(x, y, (c - a) * m.scale, (e - b) * m.scale);
            }
            if (this.pose && player.joints2d) {
                const j = player.joints2d;
                ctx.beginPath();
                for (const [a, b] of BONES)
                    if (j[a] && j[b] && valid(...j[a], ...j[b])) {
                        ctx.moveTo(...xy(j[a]));
                        ctx.lineTo(...xy(j[b]));
                    }
                ctx.stroke();
            }
        }
        if (valid(s.u, s.v)) {
            let first = this.displayIndex;
            while (first > 0) {
                const prev = d.samples[first - 1], next = d.samples[first];
                if (prev.shot !== s.shot || prev.frame + 1 !== next.frame || s.t - prev.t > .16 || !valid(prev.u, prev.v))
                    break;
                first--;
            }
            if (first < this.displayIndex) {
                ctx.beginPath();
                ctx.moveTo(...xy([d.samples[first].u, d.samples[first].v]));
                for (let i = first + 1; i <= this.displayIndex; i++)
                    ctx.lineTo(...xy([d.samples[i].u, d.samples[i].v]));
                ctx.strokeStyle = '#ffba6fcf';
                ctx.lineWidth = 1.2;
                ctx.stroke();
            }
            const [x, y] = xy([s.u, s.v]), r = Math.max(5, Math.min(9, d.width * .006 * m.scale));
            ctx.beginPath();
            ctx.arc(x, y, r, 0, Math.PI * 2);
            ctx.strokeStyle = '#ffc274';
            ctx.lineWidth = 1.6;
            ctx.stroke();
            ctx.beginPath();
            ctx.moveTo(x - r - 4, y);
            ctx.lineTo(x - r - 1, y);
            ctx.moveTo(x + r + 1, y);
            ctx.lineTo(x + r + 4, y);
            ctx.stroke();
        }
    }
}
