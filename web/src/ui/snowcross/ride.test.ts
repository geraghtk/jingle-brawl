import { expect, it } from 'vitest';
import * as THREE from 'three';
import { courseOf } from '../../core/minigames/snowcross/course';
import { alpineFurniture } from './alpine';
import { jumpRoom, snowAngles, SnowTrack, Suspension } from './ride';

it('keeps the normal chase distance on rollers and opens the view for a high kicker', () => {
  expect(jumpRoom(.55)).toBe(0);
  expect(jumpRoom(5)).toBeGreaterThan(3);
  expect(jumpRoom(12)).toBe(4.5);
});

it('leans the board with either bank without pitching into a drop at the lip', () => {
  const a = snowAngles(.25, 0, -.25, .18);
  expect(a.pitch).toBeCloseTo(Math.atan(-.25));
  expect(a.bank).toBeCloseTo(.173, 2);
  const b = snowAngles(.25, 0, -1.4, -.18);
  expect(b.pitch).toBe(a.pitch);
  expect(b.bank).toBe(-a.bank);
});

it('compresses once on landing, with a larger burst for a harder landing', () => {
  const rider = new Suspension();
  expect(rider.step(0, null)).toEqual({ burst: 0, compress: false });
  rider.step(100, 4);
  rider.step(200, -3);
  const soft = rider.step(250, null);
  expect(soft.burst).toBeGreaterThan(0);
  expect(rider.step(300, null)).toEqual({ burst: 0, compress: true });
  expect(rider.step(550, null).compress).toBe(false);
  rider.step(700, -11);
  expect(rider.step(750, null).burst).toBeGreaterThan(soft.burst);
});

it('fades the track without drawing a bridge across a jump or leaving tracks in a new heat', () => {
  const track = new SnowTrack(), g = track.mesh.geometry;
  const sample = (s: number, ground = true) => track.step(s * 100, s, ground, new THREE.Vector3(0, 1, -s), 0, .2, .25);
  sample(0); sample(1); sample(2, false);
  expect(g.drawRange.count).toBe(6);
  expect(g.getAttribute('position').getY(1) - g.getAttribute('position').getY(0)).toBeCloseTo(.1);
  sample(3); sample(4);
  expect(g.drawRange.count).toBe(12);
  expect([...g.index!.array.slice(6, 12)]).toEqual([4, 6, 5, 5, 6, 7]);
  expect(g.getAttribute('color').getW(0)).toBeLessThan(g.getAttribute('color').getW(6));
  sample(30, false);
  expect(g.drawRange.count).toBe(0);
  sample(31); sample(32); track.clear();
  expect(g.drawRange.count).toBe(0);
});

it('marks both sides of every actual jump and keeps lodges and signs outside the racing line', () => {
  for (const seed of [1, 22, 403, 811]) {
    const c = courseOf(seed), mounts: number[][] = [];
    const mesh = alpineFurniture(c, (s, x, v) => { mounts.push([s, x]); v.set(x, 0, -s); return 0; });
    expect(mesh.count).toBeGreaterThan(100);
    for (const j of c.jumps) {
      const edges = mounts.filter(([s]) => s === j.at).map(([, x]) => Math.sign(x));
      expect(edges).toEqual([-1, 1]);
    }
    expect(mounts.every(([s, x]) => s === 1 || Math.abs(x) > c.half)).toBe(true);
  }
});
