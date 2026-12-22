// Frame ranges are inclusive. Scores and user corrections never change the detector output.
const width = 1.525, length = 2.74;
export const lanes = ['左路', '中路', '右路'];
const depths = ['近端底线', '近端中段', '近端网前', '远端网前', '远端中段', '远端底线'];
export const zoneName = id => depths[id % 6] + ' · ' + lanes[Math.floor(id / 6)];

// Top-down table rotated clockwise. Y increases to the right, X downwards.
export function zoneOf({ x, y }) {
    if (!Number.isFinite(x) || !Number.isFinite(y) || Math.abs(x) > width/2 || Math.abs(y) > length/2)
        return null;
    const col = Math.min(5, Math.floor((y/length + .5)*6));
    const row = Math.min(2, Math.floor((x/width + .5)*3));
    return row*6 + col;
}

export function locate(rallies, frame) {
    let lo = 0, hi = rallies.length;
    while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        if (rallies[mid].end_frame < frame)
            lo = mid + 1;
        else
            hi = mid;
    }
    const current = rallies[lo]?.start_frame <= frame ? lo : -1;
    return { current, previous: lo - 1, next: current < 0 ? lo : lo + 1 };
}

// While scrubbing we can be in a gap or a replay. Choose where play should
// resume without changing the paused frame. At the final point, stop cleanly.
export function playWindow(rallies, pos, mode) {
    if (mode === 'all')
        return null;
    const loop = mode === 'loop';
    const playable = item => loop ? item.start_frame < item.end_frame : item.result !== 'skip';
    let i = pos.current >= 0 ? pos.current : pos.next;
    while (i < rallies.length && !playable(rallies[i]))
        i++;
    if (i === rallies.length)
        i = rallies.findIndex(playable);
    if (i < 0)
        return null;
    const r = rallies[i];
    let next = i;
    if (!loop) {
        next++;
        while (next < rallies.length && !playable(rallies[next]))
            next++;
    }
    return { start: r.start_frame, end: r.end_frame, next: rallies[next]?.start_frame ?? null };
}

export function validRanges(rallies, lastFrame) {
    return Array.isArray(rallies) && rallies.every((r, i) =>
        Number.isInteger(r?.start_frame) && Number.isInteger(r.end_frame)
        && r.start_frame > (rallies[i-1]?.end_frame ?? -1)
        && r.end_frame >= r.start_frame && r.end_frame <= lastFrame
        && [null, 'A', 'B', 'skip'].includes(r.result));
}

export function editRanges(rallies, frame, action, lastFrame) {
    const { current, previous, next } = locate(rallies, frame);
    const updated = rallies.map(r => ({ ...r }));
    const r = updated[current], after = updated[next];
    if (action === 'add' && !r) {
        // Fill the free interval. The viewer can then trim it or split it further.
        updated.splice(next, 0, { start_frame: (updated[previous]?.end_frame ?? -1) + 1,
            end_frame: (after?.start_frame ?? lastFrame + 1) - 1, result: null });
    } else if (action === 'start' && (r || after)) {
        (r || after).start_frame = frame;
    } else if (action === 'end' && (r || updated[previous])) {
        (r || updated[previous]).end_frame = frame;
    } else if (action === 'split' && r && frame > r.start_frame) {
        updated.splice(current, 1, { start_frame: r.start_frame, end_frame: frame - 1, result: null },
            { ...r, start_frame: frame });
    } else if (action === 'merge' && r && after) {
        if (r.result && after.result)
            throw new Error('两个回合都有记录，请先取消其中一个结果。');
        r.end_frame = after.end_frame;
        r.result ??= after.result;
        updated.splice(next, 1);
    } else if (r && ['A', 'B', 'skip'].includes(action)) {
        r.result = r.result === action ? null : action;
    } else {
        throw new Error('请选择合适的帧再操作。');
    }
    if (!validRanges(updated, lastFrame))
        throw new Error('回合范围超出视频或与相邻回合重叠。');
    return updated;
}

export function scoreMatch(rallies) {
    let a = 0, b = 0, gamesA = 0, gamesB = 0, marked = 0;
    const games = [], scores = [];
    for (const r of rallies) {
        if (r.result === 'A')
            a++;
        if (r.result === 'B')
            b++;
        if (r.result)
            marked++;
        scores.push({ game: games.length + 1, a, b });
        if (Math.max(a, b) >= 11 && Math.abs(a-b) >= 2) {
            games.push([a, b]);
            if (a > b)
                gamesA++;
            else
                gamesB++;
            a = b = 0;
        }
    }
    return { a, b, gamesA, gamesB, games, scores, marked };
}

export function review(data, rallies) {
    const groups = rallies.map((r, i) => ({ ...r, number: i+1, landings: [] }));
    // A still-running v1 server may send obsolete measurements. Keep the
    // browser's report limited to the same speed records as the current API.
    const flights = new Map(data.watch.flights.map(({ net, ...f }) => [f.contact_frame, f]));
    let number = 0;
    for (const e of data.events) {
        if (e.type !== 'bounce')
            continue;
        number++;
        const group = groups[locate(rallies, e.frame).current];
        if (!group)
            continue;
        const flight = flights.get(e.frame);
        group.landings.push({ number, frame: e.frame, t: e.t, shot: e.shot, x: e.x, y: e.y,
            zone: zoneOf(e), source: e.source,
            flight: flight && flight.start_frame >= group.start_frame && flight.end_frame <= group.end_frame
                ? flight : null });
    }
    return groups;
}

export function distribution(groups) {
    const counts = Array(18).fill(0), transitions = Array.from({length: 18}, () => Array(18).fill(0));
    const landings = [];
    let total = 0, near = 0, pairs = 0;
    for (const group of groups) {
        if (group.result === 'skip')
            continue;
        let previous = null;
        for (const point of group.landings) {
            landings.push(point);
            if (point.zone !== null) {
                counts[point.zone]++;
                total++;
                if (point.y < 0)
                    near++;
                // Never link across an unlocated candidate, camera cut, or dead time.
                if (previous?.zone != null && previous.shot === point.shot && previous.y * point.y < 0
                    && point.t > previous.t && point.t - previous.t <= 1.8) {
                    transitions[previous.zone][point.zone]++;
                    pairs++;
                }
            }
            previous = point;
        }
    }
    return { landings, total, near, counts, transitions, pairs };
}

// Each row conditions on the previous bounce. Terminal and unpaired bounces
// still count on the overview but do not enter the probability denominator.
export function heatView(stats, source) {
    if (source === null)
        return { counts: stats.counts, total: stats.total, near: stats.near };
    const counts = stats.transitions[source];
    const total = counts.reduce((sum, count) => sum + count, 0);
    const near = source % 6 < 3 ? 0 : total;
    return { counts, total, near };
}
