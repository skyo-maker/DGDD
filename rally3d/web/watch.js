import { $, status, timecode } from './ui.js';
import { distribution, editRanges, locate, playWindow, review, scoreMatch, validRanges, zoneName } from './match.js';
import { drawFlights, drawHeatmap } from './charts.js';

const pad = n => String(n).padStart(2, '0');
const results = { A: 'A 得分', B: 'B 得分', skip: '不计' };
const pressed = (button, value) => button.setAttribute('aria-pressed', String(value));

export class Watch {
    constructor(player, drawStrip) {
        this.player = player;
        this.drawStrip = drawStrip;
        $('watch-link').onclick = () => $('watch').scrollIntoView({ behavior: 'smooth' });
        $('rally-select').onchange = e => this.goto(+e.target.value);
        $('rally-prev').onclick = () => this.goto(this.position.previous);
        $('rally-next').onclick = () => this.goto(this.position.next);
        $('rally-mode').onchange = () => {
            const playing = player.playing;
            if (playing)
                player.pause();
            this.syncMode();
            if (playing)
                player.toggle();
        };
        $('rally-edit').onclick = () => {
            const panel = $('range-tools');
            panel.hidden = !panel.hidden;
            $('rally-edit').setAttribute('aria-expanded', String(!panel.hidden));
        };
        for (const b of document.querySelectorAll('[data-result], [data-range]'))
            b.onclick = () => this.edit(b.dataset.result || b.dataset.range);
        $('match-undo').onclick = () => this.edit('undo');
        $('scope-all').onclick = () => this.chart(false);
        $('scope-one').onclick = () => this.chart(true);
        $('watch-export').onclick = () => this.export();
    }
    load(data) {
        this.data = data;
        this.player.playRange = null;
        this.rallies = [];
        this.range = null;
        this.activeRow = null;
        $('flight-readout').hidden = true;
        $('rally-mode').value = 'all';
        $('watch-link').disabled = $('rally-panel').hidden = $('watch').hidden = !data.watch;
        if (!data.watch) {
            status('请重启本机 Rally3D 服务并刷新页面以启用观赛统计。');
            return;
        }
        this.key = 'rally3d.watch.v1.' + data.id + '.' + (data.video_sha256 || data.samples.length);
        this.history = [];
        this.single = false;
        this.last = data.samples.at(-1).frame;
        this.flights = new Map(data.watch.flights.map(f => [f.segment, f]));
        this.rallies = data.watch.rallies.map(({start_frame, end_frame}) =>
            ({ start_frame, end_frame, result: null }));
        this.message('');
        try {
            const saved = JSON.parse(localStorage.getItem(this.key));
            if (validRanges(saved, this.last))
                this.rallies = saved;
        } catch {
            this.message('无法读取本机记录，当前使用自动分段。');
        }
        this.rebuild();
    }
    message(text) {
        $('watch-message').textContent = text;
        $('watch-message').hidden = !text;
    }
    goto(index) {
        const r = this.rallies[index];
        if (r)
            this.player.seek(this.data.indices.get(r.start_frame));
    }
    edit(action) {
        this.player.pause();
        const frame = this.data.samples[this.player.index].frame;
        this.message('');
        if (action === 'undo') {
            this.rallies = this.history.pop();
        } else {
            try {
                const next = editRanges(this.rallies, frame, action, this.last);
                this.history.push(this.rallies);
                if (this.history.length > 100)
                    this.history.shift();
                this.rallies = next;
            } catch (e) {
                this.message(e.message);
                return;
            }
        }
        try {
            localStorage.setItem(this.key, JSON.stringify(this.rallies));
        } catch {
            this.message('浏览器未能保存更改，离开前请导出全片统计。');
        }
        this.rebuild();
        this.player.onFrame(this.player.index);
    }
    rebuild() {
        this.position = null;
        this.groups = review(this.data, this.rallies);
        this.score = scoreMatch(this.rallies);
        const { a, b, gamesA, gamesB, games, marked, scores } = this.score;
        $('score-progress').textContent = '已标 ' + marked + '/' + this.groups.length;
        $('score-games').textContent = '局分 ' + gamesA + '–' + gamesB;
        $('score-games').title = games.map(g => g.join('∶')).join(' / ') || '11 分制，需领先 2 分';
        $('score-points').textContent = 'A ' + a + ' ∶ ' + b + ' B';
        $('score-points').title = '按全片已标得分累计，点同一结果可取消';
        $('match-undo').disabled = !this.history.length;
        const select = $('rally-select');
        const empty = new Option(this.groups.length ? '回合间隙' : '暂无回合 · 可手动添加', '-1');
        empty.disabled = true;
        select.replaceChildren(empty);
        for (const [i, g] of this.groups.entries()) {
            const t = timecode(this.data.byFrame.get(g.start_frame).t);
            const score = scores[i];
            const suffix = g.result ? results[g.result] + (g.result === 'skip' ? '' : ' ' + score.a + '∶' + score.b)
                : g.landings.length + ' 落点';
            select.append(new Option('回合 ' + pad(i+1) + ' · ' + t + ' · ' + suffix, String(i)));
        }
        select.disabled = !this.groups.length;
        const mode = $('rally-mode');
        mode.options[1].disabled = !this.groups.some(g => g.result !== 'skip');
        mode.options[2].disabled = !this.groups.some(g => g.start_frame < g.end_frame);
        if (mode.selectedOptions[0].disabled)
            mode.value = 'all';
        mode.disabled = !this.groups.length;
    }
    syncMode() {
        const range = playWindow(this.rallies, this.position, $('rally-mode').value);
        const indices = this.data.indices;
        this.player.playRange = range && { start: indices.get(range.start), end: indices.get(range.end),
            next: indices.get(range.next) ?? null };
    }
    update(s) {
        if (!this.data?.watch)
            return;
        const pos = locate(this.rallies, s.frame);
        const group = this.groups[pos.current];
        if (!this.position || this.position.current !== pos.current || this.position.next !== pos.next) {
            const first = !this.position;
            this.position = pos;
            this.range = group || {
                start_frame: (this.groups[pos.previous]?.end_frame ?? -1) + 1,
                end_frame: (this.groups[pos.next]?.start_frame ?? this.last + 1) - 1
            };
            $('rally-select').value = pos.current;
            $('rally-prev').disabled = pos.previous < 0;
            $('rally-next').disabled = pos.next >= this.groups.length;
            for (const b of document.querySelectorAll('[data-result]')) {
                b.disabled = !group;
                pressed(b, group?.result === b.dataset.result);
            }
            $('range-label').textContent = (group ? '回合 ' + pad(group.number) : '空档')
                + ' · F' + this.range.start_frame + '–' + this.range.end_frame;
            const can = { start: !!(group || this.groups[pos.next]), end: !!(group || this.groups[pos.previous]),
                merge: group && this.groups[pos.next], add: !group };
            for (const b of document.querySelectorAll('[data-range]'))
                b.disabled = !can[b.dataset.range];
            this.syncMode();
            $('scope-one').disabled = !group;
            if (first || this.single)
                this.chart(this.single);
            this.drawStrip();
        }
        document.querySelector('[data-range="split"]').disabled = !group || s.frame === group.start_frame;
        const f = this.flights.get(s.segment);
        const tag = $('flight-readout');
        tag.hidden = !f || !group || f.start_frame < group.start_frame || f.end_frame > group.end_frame;
        if (!tag.hidden)
            tag.textContent = '估算段速 ' + f.speed_kmh.toFixed(1) + ' km/h'
                + (f.quality === 'sensitive' ? ' · 深度敏感' : '');
        this.highlight(s);
    }
    highlight(s) {
        const row = this.rows.get(this.flights.get(s.segment)?.contact_frame ?? s.frame);
        if (row !== this.activeRow) {
            this.activeRow?.classList.remove('active');
            row?.classList.add('active');
            this.activeRow = row;
        }
    }
    chart(single) {
        this.single = single;
        pressed($('scope-one'), single);
        pressed($('scope-all'), !single);
        const current = this.groups[this.position.current];
        const groups = single ? (current ? [current] : []) : this.groups;
        const stats = distribution(groups);
        drawHeatmap(stats);
        this.rows = drawFlights(stats.landings, frame => {
            this.player.seek(this.data.indices.get(frame));
            $('viewport').closest('.desk').scrollIntoView({ block: 'start', behavior: 'smooth' });
        });
        if (this.player.data === this.data)
            this.highlight(this.data.samples[this.player.index]);
        const included = groups.filter(g => g.result !== 'skip').length;
        const summary = single && !current ? '当前处于回合间隙' : single && !included ? '当前回合已设为不计' :
            (single ? '回合 ' + pad(current.number) : '统计 ' + included + ' 个回合') + ' · ' + stats.landings.length + ' 个触台候选';
        $('watch-foot').textContent = summary + '。球速仅用原始三维拟合，按原速视频估算，横线表示缺少支持数据。回合校正和记分保存在此浏览器。';
    }
    export() {
        const { landings, ...stats } = distribution(this.groups);
        const report = { version: 2, session: this.data.id, title: this.data.title,
            video_sha256: this.data.video_sha256, score: this.score, rallies: this.groups,
            zones: stats.counts.map((_,i) => zoneName(i)), ...stats };
        const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], {type:'application/json'}));
        const a = document.createElement('a');
        a.href = url;
        a.download = this.data.id + '-watch.json';
        a.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
    }
}
