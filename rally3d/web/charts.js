import { $ } from './ui.js';
import { heatView, zoneName } from './match.js';

const number = n => Number.isFinite(n) ? n.toFixed(1) : '—';
const percent = (n, total) => Math.round(n*100 / total) + '%';
const colors = ['#1b3836', '#255555', '#29736a', '#4d9981', '#8bc995', '#d4f47b'];

export function drawHeatmap(stats) {
    const table = $('heat-table');
    let pinned = null;
    // Keep the original hit targets and keyboard focus intact during previews.
    // A zero in the destination distribution can still be a valid next source.
    const cells = stats.counts.map((count, id) => {
        const cell = document.createElement('button');
        const value = document.createElement('span'), detail = document.createElement('small');
        cell.append(value, detail);
        cell.disabled = count === 0;
        cell.onpointerenter = e => {
            if (e.pointerType !== 'touch' && pinned === null)
                show(count ? id : null);
        };
        cell.onfocus = () => {
            if (pinned === null && cell.matches(':focus-visible'))
                show(id);
        };
        cell.onblur = () => show(pinned);
        cell.onclick = () => pin(pinned === id ? null : id);
        return { cell, value, detail };
    });
    table.replaceChildren(...cells.map(c => c.cell));
    table.onpointerleave = () => show(pinned);
    table.onkeydown = e => {
        if (e.key === 'Escape')
            pin(null);
    };
    $('clear-zone').onclick = () => pin(null);
    function pin(id) {
        pinned = id;
        $('clear-zone').hidden = pinned === null;
        show(pinned);
    }
    function show(source) {
        const overview = source === null;
        const { counts, total, near } = heatView(stats, source);
        const peak = Math.max(1, ...counts);
        $('heat-title').textContent = overview ? '落点热力图' : '下一球热力图';
        $('heat-total').textContent = overview ? total + ' / ' + stats.landings.length + ' 个落点在台内'
            : zoneName(source) + ' · ' + total + ' 对';
        $('near-label').textContent = '近端 · ' + near;
        $('far-label').textContent = '远端 · ' + (total - near);
        for (const [id, count] of counts.entries()) {
            const { cell, value, detail } = cells[id];
            const origin = id === source;
            const share = count ? percent(count, total) : '';
            const shade = Math.ceil(count / peak * (colors.length - 1));
            cell.classList.toggle('origin', origin);
            cell.style.backgroundColor = origin ? '#463621' : colors[shade];
            cell.style.color = origin ? 'var(--warm)' : !count ? '#709a92' : shade >= 3 ? '#0b241e' : 'white';
            value.textContent = origin ? '上一球' : count || '·';
            detail.textContent = origin ? stats.counts[id] + ' 次' : overview ? '' : share;
            cell.setAttribute('aria-pressed', String(id === pinned));
            const description = origin ? '上一球，' + stats.counts[id] + ' 次'
                : (overview ? '' : '下一球，') + count + ' 次' + (share ? '，占 ' + share : '');
            cell.setAttribute('aria-label', zoneName(id) + '，' + description);
        }
        drawTransitions(stats, source);
    }
    pin(null);
}

function drawTransitions({ counts, transitions, pairs }, selected) {
    const paths = [];
    for (const [from, row] of transitions.entries()) {
        if (selected !== null && from !== selected)
            continue;
        for (const [to, n] of row.entries())
            if (n)
                paths.push({ from, to, n });
    }
    paths.sort((a,b) => b.n - a.n);
    const sum = paths.reduce((s, p) => s+p.n, 0);
    $('transition-summary').textContent = selected === null
        ? (pairs ? '共有 ' + pairs + ' 对相邻落点，以下为最常见的线路。' : '暂无可配对的相邻落点。')
        : zoneName(selected) + ' 落点 ' + counts[selected] + ' 次，'
            + (sum ? '其中 ' + sum + ' 次可配对。' : '暂无可配对的下一球。');
    const list = $('transition-list');
    list.replaceChildren();
    for (const { from, to, n } of selected === null ? paths.slice(0, 3) : paths) {
        const row = document.createElement('div'), label = document.createElement('span');
        label.textContent = (selected === null ? zoneName(from) + '  →  ' : '') + zoneName(to);
        const bar = document.createElement('i'), value = document.createElement('span');
        bar.style.setProperty('--share', percent(n, sum));
        value.textContent = n + ' 次 · ' + percent(n, sum);
        row.append(label, bar, value);
        list.append(row);
    }
}

export function drawFlights(landings, jump) {
    const flights = landings.flatMap(p => p.flight ? [p.flight] : []);
    const speeds = flights.map(f => f.speed_kmh);
    const max = speeds.reduce((m, s) => Math.max(m, s), 0);
    $('avg-speed').textContent = number(speeds.reduce((a,b) => a+b, 0)/speeds.length);
    $('max-speed').textContent = number(speeds.length ? max : null);
    $('flight-total').textContent = flights.length + ' / ' + landings.length + ' 个落点可估速';
    const list = $('flight-list'), rows = new Map();
    list.replaceChildren();
    const link = (cell, label, frame, title) => {
        const b = document.createElement('button');
        b.textContent = label;
        b.title = title + ' · F' + frame;
        b.setAttribute('aria-label', b.title + '，' + label);
        b.onclick = () => jump(frame);
        cell.append(b);
    };
    for (const point of landings) {
        const f = point.flight;
        const row = list.insertRow();
        rows.set(point.frame, row);
        link(row.insertCell(), '#' + String(point.number).padStart(2, '0'), point.frame,
            point.zone === null ? '回看触台候选' : zoneName(point.zone));
        const speed = row.insertCell();
        speed.textContent = number(f?.speed_kmh);
        if (f && max)
            speed.style.setProperty('--speed', percent(f.speed_kmh, max));
        row.insertCell().textContent = point.zone === null ? '—' : zoneName(point.zone);
        const quality = row.insertCell();
        quality.textContent = !f ? '无拟合' : f.quality === 'sensitive' ? '深度敏感' : '落点约束';
        if (f?.quality === 'sensitive')
            quality.className = 'caution';
    }
    if (!landings.length) {
        const empty = list.insertRow().insertCell();
        empty.colSpan = 4;
        empty.textContent = '当前范围暂无可统计的落点。';
    }
    return rows;
}
