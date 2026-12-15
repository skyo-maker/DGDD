import { $, contain, frameUrl } from './ui.js';
import { fitCanvas, valid } from './scene.js';
const order = ['近左', '近右', '远右', '远左'];
export class Editor {
    constructor(onSubmit) {
        this.onSubmit = onSubmit;
        this.dialog = $('edit-dialog');
        this.img = $('edit-image');
        this.canvas = $('edit-canvas');
        $('edit-scrub').addEventListener('input', () => this.setFrame(+$('edit-scrub').value));
        $('edit-prev').onclick = () => this.setFrame(this.index - 1);
        $('edit-next').onclick = () => this.setFrame(this.index + 1);
        for (const b of this.dialog.querySelectorAll('[data-edit]'))
            b.onclick = () => { this.mode = b.dataset.edit; this.update(); };
        this.canvas.addEventListener('click', e => this.addPoint(e));
        $('undo').onclick = () => this.undo();
        this.canvas.addEventListener('pointermove', e => {
            if (e.pointerType === 'touch' || !this.ready)
                return;
            const rect = this.canvas.getBoundingClientRect();
            this.cursor = [e.clientX - rect.left, e.clientY - rect.top];
            this.draw();
        });
        this.canvas.addEventListener('pointerleave', () => { this.cursor = null; this.draw(); });
        $('remove-ball').onclick = () => this.setEvidence(this.mode, { frame: this.sample.frame, remove: true });
        const save = automatic => {
            const payload = { edits: [...this.edits.values()], contact_edits: [...this.contacts.values()] };
            if (automatic)
                payload.auto_corner_frame = this.sample.frame;
            else if (this.corners.length === 4) {
                payload.corners = this.corners;
                payload.corner_frame = this.cornerFrame;
            }
            this.onSubmit(this.data.id, payload);
        };
        $('apply').onclick = () => save(false);
        $('auto-corners').onclick = () => save(true);
        this.resize = new ResizeObserver(() => { if (this.dialog.open)
            this.draw(); });
        this.resize.observe(this.canvas);
    }
    open(data, index) {
        this.data = data;
        this.mode = data.samples[index].table_corners ? 'ball' : 'corners';
        this.corners = [];
        this.cornerFrame = null;
        this.edits = new Map();
        this.contacts = new Map();
        this.history = [];
        this.originalContacts = new Map(data.events.filter(e => e.type === 'bounce').map(e => [e.frame, e]));
        $('edit-scrub').max = data.samples.length - 1;
        this.dialog.showModal();
        this.setFrame(index);
    }
    get sample() { return this.data.samples[this.index]; }
    setFrame(index) {
        this.index = Math.max(0, Math.min(this.data.samples.length - 1, index));
        $('edit-scrub').value = this.index;
        this.ready = false;
        this.cursor = null;
        this.img.style.visibility = 'hidden';
        const url = frameUrl(this.data.id, this.sample.frame);
        this.img.onload = () => { this.ready = true; this.img.style.visibility = 'visible'; this.update(); };
        this.img.onerror = () => { this.ready = false; $('edit-help').textContent = '本帧图像读取失败，请切换帧后重试。'; this.draw(); };
        this.img.src = url;
        $('edit-frame-no').textContent = 'F ' + this.sample.frame;
        this.update();
    }
    update() {
        if (!this.data)
            return;
        for (const b of this.dialog.querySelectorAll('[data-edit]'))
            b.setAttribute('aria-pressed', String(b.dataset.edit === this.mode));
        const cornerMode = this.mode === 'corners', n = this.corners.length;
        if (cornerMode) {
            $('edit-help').textContent = n === 4 ? '四角已选定。可保存重算，或撤销后调整。' : n && this.sample.frame !== this.cornerFrame ? '请回到 F ' + this.cornerFrame + ' 完成这组四角。' : n ? '下一点为' + order[n] + '。' : '选一帧边线清楚的画面自动标定，或按近左 → 近右 → 远右 → 远左手动点选四角。保存后生成新回放。';
        }
        else if (this.mode === 'contact') {
            $('edit-help').textContent = '定位触台帧，点选碰撞瞬间的球心以约束三维球路。已编辑 ' + this.contacts.size + ' 个事件。';
        }
        else
            $('edit-help').textContent = '点击当前帧的真实球心，或移除误检。已编辑 ' + this.edits.size + ' 帧。';
        const contact = this.contacts.get(this.sample.frame) || this.originalContacts.get(this.sample.frame);
        $('remove-ball').hidden = cornerMode;
        $('auto-corners').hidden = !cornerMode || n > 0;
        $('auto-corners').disabled = !this.ready;
        $('remove-ball').disabled = !this.ready || (this.mode === 'contact' && (!contact || contact.remove));
        $('remove-ball').textContent = this.mode === 'contact' ? '删除此帧触台事件' : '移除此帧球点';
        $('undo').disabled = !this.history.length;
        $('apply').disabled = (n > 0 && n < 4) || (!this.edits.size && !this.contacts.size && n !== 4);
        $('edit-prev').disabled = this.index === 0;
        $('edit-next').disabled = this.index === this.data.samples.length - 1;
        this.draw();
    }
    addPoint(event) {
        if (!this.ready)
            return;
        const r = this.canvas.getBoundingClientRect(), m = contain(r.width, r.height, this.data.width, this.data.height);
        const u = (event.clientX - r.left - m.x) / m.scale, v = (event.clientY - r.top - m.y) / m.scale;
        if (u < 0 || v < 0 || u >= this.data.width || v >= this.data.height)
            return;
        if (this.mode !== 'corners') {
            this.setEvidence(this.mode, { frame: this.sample.frame, u, v });
            return;
        }
        if (this.corners.length === 4 || (this.corners.length && this.sample.frame !== this.cornerFrame))
            return;
        this.history.push({ type: 'corner' });
        this.cornerFrame = this.sample.frame;
        this.corners.push([u, v]);
        this.update();
    }
    setEvidence(type, value) {
        const changes = type === 'contact' ? this.contacts : this.edits;
        this.history.push({ type, frame: value.frame, before: changes.get(value.frame) });
        changes.set(value.frame, value);
        this.update();
    }
    undo() {
        const last = this.history.pop();
        if (!last)
            return;
        if (last.type === 'corner') {
            this.corners.pop();
            if (!this.corners.length)
                this.cornerFrame = null;
        }
        else {
            const changes = last.type === 'contact' ? this.contacts : this.edits;
            if (last.before)
                changes.set(last.frame, last.before);
            else
                changes.delete(last.frame);
        }
        this.update();
    }
    draw() {
        const { ctx, width, height } = fitCanvas(this.canvas);
        ctx.clearRect(0, 0, width, height);
        if (!this.ready || !width || !height)
            return;
        const m = contain(width, height, this.data.width, this.data.height), imageToScreen = ([u, v]) => [m.x + u * m.scale, m.y + v * m.scale];
        const picked = this.corners.length > 0 && this.sample.frame === this.cornerFrame;
        const corners = picked ? this.corners : (this.sample.table_corners || []);
        if (corners.length && corners.every(p => p?.length === 2 && valid(...p))) {
            ctx.strokeStyle = picked ? '#d4f47b' : '#73d3c7';
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            const pts = corners.map(imageToScreen);
            ctx.moveTo(...pts[0]);
            for (const p of pts.slice(1))
                ctx.lineTo(...p);
            if (pts.length === 4)
                ctx.closePath();
            ctx.stroke();
            for (const [i, [x, y]] of pts.entries()) {
                ctx.beginPath();
                ctx.arc(x, y, 4, 0, Math.PI * 2);
                ctx.fillStyle = ctx.strokeStyle;
                ctx.fill();
                if (this.mode === 'corners') {
                    ctx.fillStyle = '#17221ee8';
                    ctx.fillRect(x + 5, y - 15, 30, 17);
                    ctx.font = '11px sans-serif';
                    ctx.fillStyle = '#eef4eb';
                    ctx.fillText(order[i], x + 8, y - 3);
                }
            }
        }
        const ball = this.edits.get(this.sample.frame) || this.sample;
        if (!ball.remove && valid(ball.u, ball.v)) {
            const [x, y] = imageToScreen([ball.u, ball.v]);
            ctx.strokeStyle = '#ffd18b';
            ctx.lineWidth = 1.7;
            ctx.beginPath();
            ctx.arc(x, y, 7, 0, 2 * Math.PI);
            ctx.moveTo(x - 13, y);
            ctx.lineTo(x - 8, y);
            ctx.moveTo(x + 8, y);
            ctx.lineTo(x + 13, y);
            ctx.stroke();
        }
        const contact = this.contacts.get(this.sample.frame) || this.originalContacts.get(this.sample.frame);
        if (contact && !contact.remove && valid(contact.u, contact.v)) {
            const [x, y] = imageToScreen([contact.u, contact.v]);
            ctx.strokeStyle = '#67e4d0';
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(x, y - 10);
            ctx.lineTo(x + 10, y);
            ctx.lineTo(x, y + 10);
            ctx.lineTo(x - 10, y);
            ctx.closePath();
            ctx.stroke();
        }
        if (this.cursor)
            this.drawMagnifier(ctx, width, height, m);
    }
    drawMagnifier(ctx, width, height, m) {
        const [cx, cy] = this.cursor, u = (cx - m.x) / m.scale, v = (cy - m.y) / m.scale;
        if (u < 0 || v < 0 || u >= this.data.width || v >= this.data.height)
            return;
        const sourceSize = Math.min(32, this.data.width, this.data.height), size = Math.min(116, height / 2, width / 3);
        const sx = Math.max(0, Math.min(u - sourceSize / 2, this.data.width - sourceSize));
        const sy = Math.max(0, Math.min(v - sourceSize / 2, this.data.height - sourceSize));
        const x = cx > width / 2 ? 8 : width - size - 8, y = 8;
        ctx.save();
        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(this.img, sx, sy, sourceSize, sourceSize, x, y, size, size);
        ctx.strokeStyle = '#e3eed7';
        ctx.lineWidth = 1;
        ctx.strokeRect(x, y, size, size);
        const tx = x + (u - sx) * size / sourceSize, ty = y + (v - sy) * size / sourceSize;
        ctx.beginPath();
        ctx.moveTo(tx - 7, ty);
        ctx.lineTo(tx - 2, ty);
        ctx.moveTo(tx + 2, ty);
        ctx.lineTo(tx + 7, ty);
        ctx.moveTo(tx, ty - 7);
        ctx.lineTo(tx, ty - 2);
        ctx.moveTo(tx, ty + 2);
        ctx.lineTo(tx, ty + 7);
        ctx.strokeStyle = '#ffe0a4';
        ctx.stroke();
        ctx.restore();
    }
}
