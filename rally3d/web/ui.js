export const $ = id => document.getElementById(id);
const paths = {
    plus: 'M12 5v14 M5 12h14', close: 'M5 5l14 14M19 5L5 19', chevron: 'M5 9l7 7 7-7',
    target: 'M4 8V4h4m8 0h4v4m0 8v4h-4m-8 0H4v-4 M9 12h6m-3-3v6',
    layers: 'm3 8 9-5 9 5-9 5-9-5Zm0 5 9 5 9-5M3 18l9 5 9-5',
    expand: 'M8 3H3v5m13-5h5v5m0 8v5h-5M3 16v5h5',
    crosshair: 'M12 2v4m0 12v4M2 12h4m12 0h4 M19 12a7 7 0 1 1-14 0 7 7 0 0 1 14 0Z',
    prev: 'M5 5v14m13-14-10 7 10 7V5Z', next: 'M19 5v14M6 5l10 7-10 7V5Z',
    play: 'm7 4 13 8-13 8V4Z', pause: 'M8 5v14m8-14v14'
};
export function icon(element, name) {
    const ns = 'http://www.w3.org/2000/svg', svg = document.createElementNS(ns, 'svg'), path = document.createElementNS(ns, 'path');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('class', 'icon');
    svg.setAttribute('aria-hidden', 'true');
    path.setAttribute('d', paths[name]);
    if (name === 'play')
        path.setAttribute('fill', 'currentColor');
    svg.append(path);
    element.replaceChildren(svg);
}
export function timecode(seconds) {
    const cs = Math.max(0, Math.round(seconds * 100));
    return Math.floor(cs / 6000) + ':' + String(Math.floor(cs / 100) % 60).padStart(2, '0') + '.' + String(cs % 100).padStart(2, '0');
}
export function contain(width, height, sourceW, sourceH) {
    const scale = Math.min(width / sourceW, height / sourceH);
    return { scale, x: (width - sourceW * scale) / 2, y: (height - sourceH * scale) / 2 };
}
export async function api(path, body) {
    const opt = body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
    const res = await fetch(path, opt);
    let data;
    try {
        data = await res.json();
    }
    catch {
        throw new Error('服务返回了无法读取的响应（HTTP ' + res.status + '）');
    }
    if (!res.ok)
        throw new Error(data.error || data.detail || data.message || 'HTTP ' + res.status);
    return data;
}
export const frameUrl = (id, frame) => '/api/sessions/' + encodeURIComponent(id) + '/frame/' + frame + '.jpg';
export function status(text) { $('notice').hidden = !text; $('notice').textContent = text; }
