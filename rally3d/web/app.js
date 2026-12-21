import { $, api, icon, status, timecode } from './ui.js';
import { ReplayScene, fitCanvas, has3d, valid } from './scene.js';
import { Playback } from './playback.js';
import { Editor } from './editor.js';
import { viewPoint } from './track.js';
import { Watch } from './watch.js';
for (const node of document.querySelectorAll('[data-icon]'))
    icon(node, node.dataset.icon);
for (const button of document.querySelectorAll('[data-close]'))
    button.onclick = () => button.closest('dialog').close();
let data = null, catalog = null, loadSequence = 0, eventButtons = new Map(), activeEvent = null;
const scene = new ReplayScene($('scene'), () => setSelectedView('orbit'));
const player = new Playback(updateFrame, time => scene.setTime(time));
const watch = new Watch(player, drawStrip);
const editor = new Editor((id, payload) => startJob('/api/sessions/' + encodeURIComponent(id) + '/refine', payload, '正在重新计算回合'));
const stageState = {
    anchored: '落点约束', sensitive: '深度敏感', projected: '深度补全', bridge: '短时补球'
};
const phaseName = {
    waiting: '等待发球或恢复跟踪', serve: '发球准备', rally: '回合中', lost: '暂时失去球点',
    recovery: '画外回球估算', outside: '球离开台区', ended: '回合可能结束', uncalibrated: '球台待标定'
};
const isExtra = p => p?.kind === 'projected' || p?.kind === 'bridge';
$('continuous').onchange = e => {
    player.continuous = e.target.checked;
    if (!data)
        return;
    scene.setData(data, player.continuous);
    fillDetails();
    updateFrame(player.index);
};
function setSelectedView(key) {
    for (const b of document.querySelectorAll('[data-view]'))
        b.setAttribute('aria-pressed', String(b.dataset.view === key));
}
for (const b of document.querySelectorAll('[data-view]'))
    b.onclick = () => { setSelectedView(b.dataset.view); scene.setView(b.dataset.view); };
for (const key of ['path', 'events', 'players', 'pose']) {
    $('show-' + key).onchange = e => {
        scene.layers[key] = e.target.checked;
        player.people = scene.layers.players;
        player.pose = scene.layers.pose;
        player.drawOverlay();
        scene.request();
    };
}
function togglePanel(button, panel) {
    panel.hidden = !panel.hidden;
    button.setAttribute('aria-expanded', String(!panel.hidden));
}
$('layers-toggle').onclick = () => togglePanel($('layers-toggle'), $('layers'));
$('quality-toggle').onclick = () => togglePanel($('quality-toggle'), $('quality'));
$('expand').onclick = async () => {
    try {
        if (document.fullscreenElement)
            await document.exitFullscreen();
        else
            await $('viewport').requestFullscreen();
    }
    catch {
        status('当前浏览器无法打开场景全屏。');
    }
};
$('play').onclick = () => player.toggle();
$('prev').onclick = () => player.seek(player.index - 1);
$('next').onclick = () => player.seek(player.index + 1);
$('rate').onchange = e => player.setRate(+e.target.value);
$('scrub').oninput = e => player.seek(+e.target.value);
$('edit').onclick = () => { if (data) {
    player.pause();
    editor.open(data, player.index);
} };
$('home').onclick = () => window.scrollTo({ top: 0, behavior: 'smooth' });
document.addEventListener('keydown', e => {
    if (!data || e.altKey || e.ctrlKey || e.metaKey || document.querySelector('dialog[open]') || ['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName))
        return;
    if (e.key === ' ' && e.target.tagName !== 'BUTTON') {
        e.preventDefault();
        player.toggle();
    }
    if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
        e.preventDefault();
        player.seek(player.index + (e.key === 'ArrowLeft' ? -1 : 1));
    }
});
function updateFrame(index) {
    if (!data)
        return;
    const s = data.samples[index], p = viewPoint(s, scene.continuous);
    const previousRange = watch.range;
    watch.update(s);
    if (previousRange !== watch.range)
        fillEventList();
    scene.setFrame(index, watch.range);
    $('scrub').value = index;
    $('time-now').textContent = timecode(s.t);
    $('frame-index').textContent = s.frame + ' / ' + data.samples.at(-1).frame;
    $('prev').disabled = index === 0;
    $('next').disabled = index === data.samples.length - 1;
    for (const c of ['x', 'y', 'z'])
        $('coord-' + c).textContent = Number.isFinite(p?.[c]) ? p[c].toFixed(2) : '—';
    const opening = !p && watch.range?.landings?.[0]?.frame > s.frame && s.phase === 'ended';
    const phase = opening ? '回合准备' : phaseName[s.phase] || '回放';
    const label = $('scene-state'), message = $('scene-empty');
    label.textContent = p ? phase + ' · ' + (stageState[p.kind] || '三维估计') : phase;
    label.parentElement.dataset.kind = !p ? 'idle' : isExtra(p) ? 'extra' : p.kind;
    message.hidden = !!p;
    if (!p) {
        const messages = {
            waiting: '尚未跟踪到连续球路', lost: '球点中断，等待重新捕捉',
            outside: '球已离开跟踪范围', ended: '暂未检测到下一板',
            uncalibrated: '请在「校准与修正」中标定球台四角'
        };
        message.textContent = opening ? '等待本回合球路' : messages[s.phase] || (scene.continuous ?
            '本帧缺少可靠的球点' : '本帧无三维拟合，可开启连续观赛');
    }
    const segment = data.segmentInfo.get(s.segment);
    const info = ['机位 ' + (s.shot + 1)];
    if (scene.continuous && p)
        info.push(isExtra(p) ? '观赛补全位置' : '观赛平滑位置');
    if (has3d(s))
        info.push('原拟合 XYZ ' + [s.x, s.y, s.z].map(n => n.toFixed(2)).join(' / ') + ' m');
    if (scene.continuous && s.display_players?.some(player => player.source !== 'foot'))
        info.push('含估算站位');
    if (s.source === 'manual')
        info.push('球心已人工校订');
    if (Number.isFinite(s.reprojection_px))
        info.push('本帧重投影误差 ' + s.reprojection_px.toFixed(1) + ' px');
    if (Number.isFinite(segment?.model_sensitivity_m))
        info.push('本段模型敏感度 ' + segment.model_sensitivity_m.toFixed(2) + ' m');
    $('frame-quality').textContent = info.join('　·　');
    const button = eventButtons.get(s.frame);
    if (activeEvent !== button) {
        activeEvent?.classList.remove('active');
        button?.classList.add('active');
        activeEvent = button;
    }
}
function drawStrip() {
    const { ctx, width, height } = fitCanvas($('track-strip'));
    ctx.clearRect(0, 0, width, height);
    if (!width)
        return;
    const y = height / 2;
    ctx.fillStyle = '#3a463e';
    ctx.fillRect(0, y - 2, width, 4);
    if (!data)
        return;
    const n = data.samples.length, px = i => i / Math.max(1, n - 1) * width;
    for (const [i, r] of watch.rallies.entries()) {
        const left = px(data.indices.get(r.start_frame)), right = px(data.indices.get(r.end_frame));
        ctx.fillStyle = r.result === 'skip' ? '#424a46' : i === watch.position?.current ? '#d4f47b' : '#658e80';
        ctx.fillRect(left, y + 7, Math.max(1, right - left - 1), 3);
    }
    let start = 0, color = null;
    for (let i = 0; i <= n; i++) {
        const p = scene.track.frames[i];
        const next = p ? (isExtra(p) ? '#ac95d0' : '#88a57c') : null;
        if (next !== color) {
            if (color) {
                ctx.fillStyle = color;
                ctx.fillRect(px(start), y - 2, Math.max(1, px(i) - px(start)), 4);
            }
            color = next;
            start = i;
        }
    }
    ctx.fillStyle = '#76cfc0';
    for (const ev of data.events.filter(e => e.type === 'bounce')) {
        const i = data.indices.get(ev.frame);
        if (i === undefined)
            continue;
        const x = px(i);
        ctx.beginPath();
        ctx.moveTo(x, y - 7);
        ctx.lineTo(x + 3, y - 4);
        ctx.lineTo(x, y - 1);
        ctx.lineTo(x - 3, y - 4);
        ctx.fill();
    }
}
new ResizeObserver(drawStrip).observe($('track-strip'));
function fillDetails() {
    const n = data.samples.length, d3 = data.samples.filter(has3d).length, d2 = data.samples.filter(s => valid(s.u, s.v)).length;
    const visible = scene.track.frames.filter(Boolean).length;
    const events = data.events.filter(e => e.type === 'bounce' && data.indices.has(e.frame));
    $('count-2d').textContent = d2;
    $('count-3d').textContent = visible;
    $('count-label').textContent = scene.continuous ? '观赛球路帧' : '三维拟合帧';
    $('coordinate-mode').textContent = scene.continuous ? '观赛球心' : '拟合球心';
    $('count-events').textContent = events.length;
    $('quality-notes').replaceChildren();
    $('export-json').href = '/api/sessions/' + encodeURIComponent(data.id);
    $('sensitive-legend').hidden = !scene.track.frames.some(p => p?.kind === 'sensitive');
    $('extra-tick').hidden = $('extra-legend').hidden = !scene.track.frames.some(isExtra);
    const note = t => { const p = document.createElement('p'); p.textContent = t; $('quality-notes').append(p); };
    note('共 ' + n + ' 帧，二维观测覆盖 ' + Math.round(d2 / n * 100) + '%，原始三维拟合 ' + d3 + ' 帧。');
    note('连续观赛会平滑相邻球路。紫色点线表示深度估算或短时补球。关闭后可查看原始拟合与接地骨架。');
    note('Z 为相对台面的球心高度。观赛坐标和回合状态仅供辅助观看，不能用于判罚或精确测量。');
    if (!$('sensitive-legend').hidden)
        note('虚线段的深度对视角或物理参数较敏感。模型敏感度是替换阻力与恢复系数后，球路最大的估计位移。');
    if (data.samples.some(s => s.display_players?.length))
        note('选手脚部被遮挡时，使用可见肩髋和邻帧辅助估计站位。');
    for (const message of (data.warnings || []))
        if (typeof message === 'string')
            note(message);
    if (!data.watch || watch.range)
        fillEventList();
    drawStrip();
}
function fillEventList() {
    const group = watch.range;
    const events = group ? (group.landings || []) : data.events.filter(e => e.type === 'bounce' && data.indices.has(e.frame));
    eventButtons = new Map();
    $('event-list').replaceChildren();
    $('event-meta').textContent = group?.landings ? '回合 ' + group.number + ' · ' + events.length + ' 个候选 · 点击定位原帧'
        : events.length ? '全片 · 点击定位原帧' : '';
    for (const [n, ev] of events.entries()) {
        const b = document.createElement('button'), time = document.createElement('time'), i = document.createElement('i');
        b.className = 'event-chip';
        time.textContent = timecode(ev.t ?? data.byFrame.get(ev.frame).t);
        const label = ev.source === 'manual' ? '人工触台 ' : '落点 ';
        b.append(i, document.createTextNode(label + String(ev.number ?? n + 1).padStart(2, '0')), time);
        b.title = '定位到 F ' + ev.frame;
        b.onclick = () => player.seek(data.indices.get(ev.frame));
        $('event-list').append(b);
        eventButtons.set(ev.frame, b);
    }
    if (!events.length) {
        const empty = document.createElement('p');
        empty.className = 'empty';
        empty.textContent = group && !group.landings && watch.rallies.length
            ? '回合间隙，可使用上方回合选择器跳转。' : '本回合暂无可定位的落点。';
        $('event-list').append(empty);
    }
}
function sessionTitle(d) {
    return d.title || d.name || d.id;
}
async function loadSession(id) {
    const token = ++loadSequence;
    status('');
    const d = await api('/api/sessions/' + encodeURIComponent(id));
    if (token !== loadSequence)
        return;
    if (!d.samples?.length || !d.width || !d.height)
        throw new Error('回合缺少可播放的帧或画面尺寸。');
    d.id = d.id || id;
    d.events = d.events || [];
    d.byFrame = new Map(d.samples.map(s => [s.frame, s]));
    d.indices = new Map(d.samples.map((s, i) => [s.frame, i]));
    d.segmentInfo = new Map((d.segments || []).map(seg => [typeof seg.id === 'string' ? seg.id : seg.shot + '-' + seg.id, seg]));
    data = d;
    $('clip-origin').textContent = d.ball_source === 'annotation' ? '球心来源 · 项目标注' : '球心来源 · 视频检测';
    $('clip-title').textContent = sessionTitle(d);
    document.title = sessionTitle(d) + ' · 弧线';
    const last = d.samples.at(-1);
    $('clip-meta').textContent = d.width + ' × ' + d.height + '　·　' + Number(d.fps).toFixed(2).replace(/\.00$/, '') + ' fps　·　' + d.samples.length + ' 帧';
    $('time-end').textContent = timecode(last.t);
    $('scrub').max = d.samples.length - 1;
    for (const id of ['edit', 'play', 'scrub'])
        $(id).disabled = false;
    scene.setData(d, player.continuous);
    watch.load(d);
    fillDetails();
    player.setData(d, watch.rallies.length > 1 ? watch.rallies[0] : null);
    if (!d.samples.some(s => s.table_corners))
        status('本回合需要球台标定。点击「校准与修正」可在原始帧选择四个桌面角点。');
    const url = new URL(location.href);
    url.searchParams.set('session', id);
    history.replaceState(null, '', url);
}
function populateLibrary() {
    $('sessions-list').replaceChildren();
    $('source-select').replaceChildren();
    $('source-select').append(new Option('选择项目中的比赛片段', ''));
    for (const s of catalog.sessions) {
        const b = document.createElement('button');
        b.className = 'library-item';
        b.textContent = sessionTitle(s);
        b.onclick = async () => { try {
            await loadSession(s.id);
            $('library-dialog').close();
        }
        catch (e) {
            $('library-dialog').close();
            status(e.message);
        } };
        $('sessions-list').append(b);
    }
    if (!catalog.sessions.length)
        $('sessions-list').textContent = '尚无已处理回合。';
    for (const v of catalog.videos)
        $('source-select').append(new Option(sessionTitle(v), v.id));
}
async function refreshLibrary() {
    catalog = await api('/api/sessions');
    catalog.sessions ??= [];
    catalog.videos ??= [];
    populateLibrary();
}
async function openLibrary(process) {
    player.pause();
    try {
        await refreshLibrary();
        $('library-dialog').showModal();
        if (process)
            $('source-select').focus();
    }
    catch (e) {
        status(e.message);
    }
}
$('library').onclick = () => openLibrary(false);
$('import').onclick = () => openLibrary(true);
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
async function startJob(path, body, title) {
    const panel = $('job-dialog'), library = $('library-dialog'), ed = $('edit-dialog');
    const source = ed.open ? ed : library.open ? library : null;
    source?.close();
    panel.showModal();
    $('job-title').textContent = title;
    $('job-message').textContent = '正在提交…';
    $('progress').removeAttribute('value');
    $('job-close').hidden = true;
    try {
        const job = await api(path, body);
        for (;;) {
            const j = await api('/api/jobs/' + encodeURIComponent(job.job_id));
            $('job-message').textContent = j.message || '处理中…';
            if (Number.isFinite(j.progress))
                $('progress').value = j.progress;
            if (j.status === 'failed')
                throw new Error(j.error || j.message || '处理失败');
            if (j.status === 'done') {
                await loadSession(j.session_id);
                panel.close();
                await refreshLibrary();
                return;
            }
            await sleep(700);
        }
    }
    catch (e) {
        $('job-title').textContent = '处理遇到问题';
        $('job-message').textContent = e.message;
        $('job-close').hidden = false;
        $('job-close').onclick = () => { panel.close(); if (source)
            source.showModal(); };
    }
}
$('job-dialog').addEventListener('cancel', e => { e.preventDefault(); if (!$('job-close').hidden)
    $('job-close').click(); });
$('process-form').onsubmit = e => {
    e.preventDefault();
    const path = $('source-path').value.trim(), video_id = $('source-select').value;
    if (!path && !video_id) {
        $('source-path').setCustomValidity('请选择项目视频或输入视频文件路径。');
        $('source-path').reportValidity();
        return;
    }
    startJob('/api/process', { ...(path ? { path } : { video_id }), players: $('process-players').checked }, '正在处理视频');
};
for (const id of ['source-path', 'source-select'])
    $(id).addEventListener('input', () => $('source-path').setCustomValidity(''));
async function boot() {
    try {
        await refreshLibrary();
        const requested = new URLSearchParams(location.search).get('session'), id = requested || catalog.default_id || catalog.sessions[0]?.id;
        if (id)
            await loadSession(id);
        else {
            $('clip-meta').textContent = '从项目中选择视频，或输入本机比赛文件路径。';
            $('library-dialog').showModal();
        }
    }
    catch (e) {
        $('clip-meta').textContent = '未能载入回合';
        status(e.message);
    }
}
boot();
