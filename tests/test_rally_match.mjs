import assert from 'node:assert/strict';
import test from 'node:test';
import { distribution, editRanges, heatView, locate, playWindow, review, scoreMatch, validRanges, zoneOf }
    from '../rally3d/web/match.js';

const point = (start_frame, end_frame, result = null) => ({ start_frame, end_frame, result });
const bounce = (frame, x, y, shot = 0) => ({ type: 'bounce', frame, t: frame/25, x, y, shot });

test('18 zones include table edges but never coerce missing coordinates to zero', () => {
    assert.equal(zoneOf({ x: -.7625, y: -1.37 }), 0);
    assert.equal(zoneOf({ x: .7625, y: 1.37 }), 17);
    assert.equal(zoneOf({ x: 0, y: -.1 }), 8);
    assert.equal(zoneOf({ x: 0, y: .1 }), 9);
    for (const x of [.77, null, NaN, undefined])
        assert.equal(zoneOf({ x, y: -.4 }), null);
});

test('only consecutive located opposite-side bounces in one shot and rally form a pair', () => {
    const data = { events: [
        bounce(0, 0, -.1), bounce(8, .6, 1.1), bounce(15, .5, .8), bounce(20, null, null),
        bounce(26, 0, -.6), bounce(32, 0, .6, 1), bounce(43, .1, -.9, 1),
        bounce(105, 0, .6, 1), bounce(114, .1, -.8, 1)
    ], watch: { flights: [{ contact_frame: 8, start_frame: 5, end_frame: 10, speed_kmh: 25,
        net: { clearance_cm: 5 } }] } };
    const groups = review(data, [point(0, 32), point(33, 105), point(106, 120, 'skip')]);
    const stats = distribution(groups);
    assert.equal(stats.total, 7);
    assert.equal(stats.landings.length, 8);
    assert.equal(stats.pairs, 1);
    assert.equal(stats.transitions[8][17], 1);
    assert.equal(stats.landings[1].flight.speed_kmh, 25);
    assert.ok(!('net' in stats.landings[1].flight));
    assert.equal(review(data, [point(7, 10)])[0].landings[0].flight, null);
    assert.equal(distribution([]).pairs, 0);
});

test('heatmap previews show only next landings and restore the untouched overview', () => {
    const data = { events: [bounce(0, 0, -.1), bounce(8, .6, 1.1), bounce(16, 0, -.1),
        bounce(24, .6, 1.1), bounce(32, 0, -.1), bounce(40, 0, .1), bounce(48, 0, -.1)],
        watch: { flights: [] } };
    const stats = distribution(review(data, [point(0, 48)]));
    const selected = heatView(stats, 8);
    assert.equal(stats.counts[8], 4);
    assert.equal(selected.total, 3);
    assert.equal(selected.near, 0);
    assert.equal(selected.counts[17], 2);
    assert.equal(selected.counts[9], 1);
    assert.equal(heatView(stats, 17).near, 2);
    assert.deepEqual(heatView(stats, null), {counts: stats.counts, total: 7, near: 4});
    const lastOnly = distribution(review(data, [point(48, 48)]));
    assert.equal(heatView(lastOnly, 8).total, 0);
    assert.ok(heatView(lastOnly, 8).counts.every(n => n === 0));
});

test('deuce requires a two-point lead, ignored and unmarked rallies award no points', () => {
    const result = s => scoreMatch([...s].map(x => ({result: x})).concat([{result:'skip'},{result:null}]));
    const tie = 'AB'.repeat(10);
    assert.deepEqual(result(tie + 'A').games, []);
    const match = result(tie + 'ABAA' + 'B'.repeat(11) + 'A');
    assert.deepEqual(match.games, [[13,11],[0,11]]);
    assert.deepEqual([match.gamesA, match.gamesB, match.a, match.b], [1,1,1,0]);
    assert.deepEqual(match.scores[23], {game:1, a:13, b:11});
    const original = [point(0, 20, 'A')];
    const changed = editRanges(original, 3, 'B', 30);
    assert.equal(scoreMatch(changed).a, 0);
    assert.equal(scoreMatch(changed).b, 1);
    assert.equal(scoreMatch(editRanges(changed, 3, 'B', 30)).b, 0);
    assert.equal(scoreMatch(original).a, 1);
});

test('frame editing preserves order and results and cannot silently erase two scores', () => {
    const original = [point(10,30,'B'), point(40,60,'A')];
    assert.deepEqual(locate(original, 39), { current:-1, previous:0, next:1 });
    const split = editRanges(original, 22, 'split', 70);
    assert.deepEqual(split, [point(10,21),point(22,30,'B'),point(40,60,'A')]);
    assert.deepEqual(editRanges(split, 12, 'merge', 70), original);
    assert.throws(() => editRanges(original, 11, 'merge', 70));
    assert.equal(editRanges(original, 34, 'start', 70)[1].start_frame, 34);
    assert.equal(editRanges(original, 34, 'end', 70)[0].end_frame, 34);
    assert.deepEqual(editRanges(original, 34, 'add', 70)[1], point(31,39));
    assert.deepEqual(editRanges([], 7, 'add', 70), [point(0,70)]);
    for (const invalid of [[point(0,71)], [point(1,2),point(2,3)], [point(3,0)], [point(1,3,'C')], null])
        assert.equal(validRanges(invalid, 70), false);
});

test('continuous rally mode skips gaps and replays, looping stays inside the selected rally', () => {
    const groups = [point(10,30),point(35,42,'skip'),point(53,70)];
    const play = (frame, mode = 'rallies') => playWindow(groups, locate(groups, frame), mode);
    assert.deepEqual(play(0), {start:10, end:30, next:53});
    assert.deepEqual(play(30), play(0));
    assert.deepEqual(play(32), {start:53, end:70, next:null});
    assert.deepEqual(play(37), play(60));
    assert.deepEqual(play(55,'loop'), {start:53, end:70, next:53});
    assert.equal(play(55,'all'), null);
    assert.equal(playWindow([], locate([], 0), 'rallies'), null);
});
