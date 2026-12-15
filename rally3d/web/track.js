// Viewing coordinates are distinct from the detector and the contact fit.
export const valid = (...values) => values.every(Number.isFinite);
export const has3d = s => !!s && valid(s.x, s.y, s.z);

export function viewPoint(s, continuous) {
    if (continuous && 'display' in s)
        return has3d(s.display) ? s.display : null;
    return has3d(s) ? { x: s.x, y: s.y, z: s.z, kind: s.quality, run: s.segment } : null;
}

export function viewPlayers(s, continuous) {
    return (continuous && s.display_players) || s.players || [];
}

export function playersAt(s, next, time, continuous) {
    const people = viewPlayers(s, continuous);
    if (!continuous || !s.display_players || !next?.display_players || next.shot !== s.shot ||
        next.frame !== s.frame+1 || next.t-s.t > .14 || next.t <= s.t || time <= s.t)
        return people;
    const f = Math.min(1, (time-s.t)/(next.t-s.t));
    const blend = (a, b) => a && b ? a.map((v, i) => v + (b[i]-v)*f) : a;
    return people.map(person => {
        const other = next.display_players.find(p => p.id === person.id);
        if (!other)
            return person;
        return { ...person, position: blend(person.position, other.position),
            joints3d: person.joints3d.map((joint, i) => blend(joint, other.joints3d[i])) };
    });
}

// Monotone cubic Hermite interpolation. At a reversal the derivative of
// that axis goes to zero, so the curve cannot overshoot a return or bounce.
const axes = ['x', 'y', 'z'];
function slope(a, b, c, key) {
    const left = (b[key] - a[key]) / (b.t - a.t);
    const right = (c[key] - b[key]) / (c.t - b.t);
    return left * right > 0 ? 2 * left * right / (left + right) : 0;
}

export function between(a, b, time) {
    if (!a || !b || a.chunk !== b.chunk || a.run !== b.run || a.shot !== b.shot || time <= a.t)
        return a;
    if (time >= b.t)
        return b;
    const dt = b.t - a.t, u = (time - a.t) / dt, v = 1 - u;
    const p = { t: time, run: a.run, shot: a.shot, kind: a.kind };
    for (const key of axes) {
        const m = v * a.velocity[key] - u * b.velocity[key];
        p[key] = a[key] + u * u * (1 + 2 * v) * (b[key] - a[key]) + u * v * dt * m;
    }
    if (a.bounceTime != null) {
        // A real bounce is usually between two frames. Join the two short
        // arcs at ball-radius height without changing horizontal motion.
        const hit = a.bounceTime;
        const [start, end, z0, z1] = time <= hit ? [a.t, hit, a.z, .02] : [hit, b.t, .02, b.z];
        p.z = z0 + (z1-z0)*(time-start)/(end-start) + 4.905*(time-start)*(end-time);
    }
    return p;
}

function markBounces(frames, events) {
    const index = new Map(frames.flatMap((p, i) => p ? [[p.frame, i]] : []));
    for (const ev of events) {
        const t = ev.fitted_t ?? ev.t, i = index.get(ev.frame);
        if (ev.type !== 'bounce' || i == null || !valid(t, ev.x, ev.y))
            continue;
        const j = frames[i].t > t ? i-1 : i;
        const a = frames[j], b = frames[j+1];
        if (!a || !b || a.chunk !== b.chunk || !(a.t < t && t < b.t))
            continue;
        const f = (t-a.t)/(b.t-a.t);
        const dx = a.x+(b.x-a.x)*f-ev.x, dy = a.y+(b.y-a.y)*f-ev.y;
        // Don't force a false candidate or a near-zero time interval to
        // create a vertical spike. Original sample positions stay intact.
        if (Math.hypot(dx, dy) < .23 && Math.min(a.z, b.z) >= .02 &&
            a.z-.02 <= 7*(t-a.t) && b.z-.02 <= 7*(b.t-t))
            a.bounceTime = t;
    }
}

export function buildTrack(samples, continuous, events = []) {
    const frames = [], chunks = [];
    let last = null;
    for (const s of samples) {
        const pos = viewPoint(s, continuous);
        if (!pos) {
            frames.push(null);
            last = null;
            continue;
        }
        const p = { ...pos, frame: s.frame, t: s.t, shot: s.shot, velocity: {} };
        if (!last || last.run !== p.run || last.shot !== p.shot || p.frame !== last.frame + 1 ||
            p.t <= last.t || p.t - last.t > .14) {
            chunks.push([]);
        }
        p.chunk = chunks.length - 1;
        chunks.at(-1).push(p);
        frames.push(p);
        last = p;
    }
    if (continuous && events.length)
        markBounces(frames, events);
    const paths = chunks.map(chunk => {
        const path = [];
        for (const [i, s] of chunk.entries()) {
            const a = chunk[i-1], b = chunk[i+1];
            for (const k of axes) {
                const neighbour = a || b;
                const edge = neighbour ? (neighbour[k] - s[k]) / (neighbour.t - s.t) : 0;
                s.velocity[k] = a && b ? slope(a, s, b, k) : edge;
            }
            if (a && continuous) {
                const times = [1, 2, 3].map(j => a.t + (s.t - a.t) * j / 4);
                if (a.bounceTime != null && !times.includes(a.bounceTime)) {
                    times.push(a.bounceTime);
                    times.sort((x, y) => x-y);
                }
                for (const time of times)
                    path.push(between(a, s, time));
            }
            path.push(s);
        }
        return path;
    });
    return { frames, paths };
}
