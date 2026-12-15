// Run with node --test tests/test_rally_track.mjs
import assert from 'node:assert/strict';
import test from 'node:test';
import { between, buildTrack, playersAt, viewPoint, viewPlayers } from '../rally3d/web/track.js';

function samples() {
    return [0, .5, 1, .55, .12].map((y, i) => ({
        frame: i, t: [0, .04, .085, .11, .16][i], shot: 0,
        x: 0, y, z: .1, segment: i < 2 ? 'left' : 'right', quality: 'anchored',
        display: { x: .1*i, y, z: .02+.1*Math.abs(i-2), run: 0, kind: 'projected' }
    }));
}

test('a return stays connected and bounded at variable frame rates', () => {
    const s = samples();
    const { frames, paths } = buildTrack(s, true);
    assert.equal(paths.length, 1);
    assert.equal(buildTrack(s, false).paths.length, 2);
    assert.equal(frames[2].velocity.y, 0);
    assert.equal(frames[2].velocity.z, 0);
    for (const point of paths[0]) {
        assert.ok(point.y >= 0 && point.y <= 1);
        assert.ok(point.z >= .02);
    }
    const p = between(frames[1], frames[2], .065);
    assert.ok(p.y > .5 && p.y < 1);
    assert.equal(between(frames[2], frames[3], frames[3].t), frames[3]);
});

test('no cross-shot, long-gap or missing-frame interpolation', () => {
    for (const change of [{shot: 1}, {frame: 9}, {t: .8}, {display: null}]) {
        const s = samples();
        Object.assign(s[3], change);
        const { frames, paths } = buildTrack(s, true);
        assert.ok(paths.length > 1);
        assert.equal(between(frames[2], frames[3], .1), frames[2]);
    }
});

test('raw mode exposes only original coordinates and pose evidence', () => {
    const s = samples()[0];
    s.x = s.y = s.z = null;
    s.players = [];
    s.display_players = [{ id: 1 }];
    assert.equal(viewPoint(s, true).kind, 'projected');
    assert.equal(viewPoint(s, false), null);
    assert.deepEqual(viewPlayers(s, true), s.display_players);
    assert.deepEqual(viewPlayers(s, false), []);
});

test('subframe bounce touches the table only when close to a supported contact', () => {
    const s = samples();
    s[2].display.z = .06;
    const event = { type: 'bounce', t: .08, fitted_t: .063, x: .15, y: .75, frame: 2 };
    const {frames, paths} = buildTrack(s, true, [event]);
    const atHit = between(frames[1], frames[2], event.fitted_t);
    assert.ok(Math.abs(atHit.z-.02) < 1e-8);
    assert.ok(paths[0].some(p => p.t === event.fitted_t));
    assert.ok(paths[0].every((p,i) => !i || p.t > paths[0][i-1].t));
    assert.equal(s[2].display.z, .06);
    for (const change of [{x: 1.5}, {fitted_t: .0401}, {x: null}]) {
        const trial = buildTrack(s, true, [{...event, ...change}]);
        assert.equal(trial.frames[1].bounceTime, undefined);
    }
});

test('interpolate only matching poses and visible joints in the same shot', () => {
    const [a, b] = samples();
    a.display_players = [{id: 3, position: [0, 2, -.76], joints3d: [null, [0, 2, .4]]}];
    b.display_players = [{id: 3, position: [.2, 2, -.76], joints3d: [[0, 2, .2], [.1, 2, .4]]}];
    const [p] = playersAt(a, b, .02, true);
    assert.deepEqual(p.position, [.1, 2, -.76]);
    assert.deepEqual(p.joints3d, [null, [.05, 2, .4]]);
    assert.deepEqual(playersAt(a, {...b, shot: 1}, .02, true), a.display_players);
    b.display_players[0].id = 4;
    assert.deepEqual(playersAt(a, b, .02, true), a.display_players);
});
