import { afterEach, expect, it, vi } from 'vitest';
import { advance, DEFAULT_SLOPE, newRace } from '../../core/minigames/engines/slope';
import { courseOf } from '../../core/minigames/snowcross/course';
import { snowcrossView } from '../../core/minigames/snowcross/view';
import { createSnowcrossScene } from './scene3d';
import { finishRows } from './scoreboard';

// Exercise the actual chase camera, projection and course geometry without a GPU.
vi.mock('three', async importOriginal => {
  const three = await importOriginal<typeof import('three')>();
  return { ...three, WebGLRenderer: class {
    shadowMap = {};
    setPixelRatio() {} setClearColor() {} resetState() {} setScissorTest() {}
    setSize() {} setViewport() {} clear() {} setScissor() {} render() {} dispose() {}
  } };
});
vi.mock('./riders', async importOriginal => ({
  ...await importOriginal<typeof import('./riders')>(), modelledRider: () => null,
}));

afterEach(() => vi.unstubAllGlobals());

it('holds a perfect final jump below the standings and keeps riders in view through the finish', () => {
  vi.stubGlobal('window', { devicePixelRatio: 1 });
  const text = vi.fn();
  vi.stubGlobal('document', { createElement: () => ({ getContext: () => ({
    fillRect() {}, fillText: text, moveTo() {}, lineTo() {}, stroke() {},
    createRadialGradient: () => ({ addColorStop() {} }),
  }) }) });
  const scene = createSnowcrossScene({ clientWidth: 960, clientHeight: 540 } as HTMLCanvasElement);
  const course = courseOf(8), j = course.jumps.length - 1;
  const race = newRace(10000);
  race.r.forEach((r, i) => Object.assign(r, { s: course.jumps[j].at - 14, v: 19, pop: { j, q: i ? .4 : 1 } }));
  const view = snowcrossView({ race, order: ['a', 'b'], seed: course.seed, stage: 'racing',
    stageEndsAt: 30000, slope: DEFAULT_SLOPE });
  let highest = 1;
  for (let now = 10000; now <= 15800; now += 50) {
    view.race = advance(view.race, now, course);
    const frame = scene.frame(view, now, ['#ea2450', '#03ba80'], undefined, undefined, ['Alice', 'Bob']);
    for (const tag of frame.tags) {
      expect(tag.show).toBe(true);
      highest = Math.min(highest, tag.y);
    }
  }
  expect(view.race.r.every(r => r.done)).toBe(true);
  expect(highest).toBeGreaterThan(.2);
  const board = text.mock.calls.map(c => c[0]);
  expect(board).toEqual(expect.arrayContaining(['YuleDuel', 'Alice', 'Bob', 'HOME']));
  expect(board.filter(t => t === 'YuleDuel').length).toBeLessThan(10);
  scene.dispose();
});

it('displays official places and times for the active heat without inventing a time for unfinished runs', () => {
  const view = snowcrossView({ order: ['a', 'b', 'c'], race: newRace(0, DEFAULT_SLOPE, 3),
    event: { at: { round: 0, heat: 0 }, rounds: [{ heats: [{ riders: ['a', 'b', 'c'], lines: [
      { id: 'b', place: 1, ms: 50100 }, { id: 'a', place: 2, m: 700 }, { id: 'c', place: 3, dns: true },
    ] }] }] } });
  expect(finishRows(view, view.race.r, ['Alice', 'Bob', 'Carla'], ['red', 'blue', 'green'])).toEqual([
    { name: 'Bob', color: 'blue', place: 1, score: '50.1 s' },
    { name: 'Alice', color: 'red', place: 2, score: '700 m' },
  ]);
});
