import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { PARTS } from '../../core/minigames/robots/robots';
import { inkless, DRUM_MAJOR_URL, NUTCRACKER_URL, PART_NODES, PIVOT_NODES, robotNodes } from './nodes';

const ALL = [
  PIVOT_NODES.root, PIVOT_NODES.body, PIVOT_NODES.head, PIVOT_NODES.key,
  ...(['L', 'R'] as const).flatMap((s) => [PIVOT_NODES.shoulder[s], PIVOT_NODES.elbow[s], PIVOT_NODES.glove[s]]),
  ...Object.values(PART_NODES),
];

describe('Knockout: the modelled fighter is found by node name', () => {
  it('fills every pivot and every part from the names', () => {
    const n = robotNodes((name) => ({ name }));
    expect(n).not.toBeNull();
    expect(n!.arms.L.glove).toEqual({ name: 'glove_L' });
    expect(n!.arms.R.shoulder).toEqual({ name: 'shoulder_R' });
    expect(Object.keys(n!.parts).sort()).toEqual([...PARTS].sort());
    for (const p of PARTS) expect(n!.parts[p]).toEqual({ name: PART_NODES[p] });
  });
  it('gives nothing when the model lacks any of them (the scene keeps its shapes)', () => {
    for (const missing of new Set(ALL)) expect(robotNodes((name) => (name === missing ? undefined : { name }))).toBeNull();
  });
});

/** The nodes of the .glb the scene loads: each named node's parent and local position (three.js units). */
function glbNodes(url: string): Map<string, { parent: string | null; t: number[] }> {
  const b = readFileSync(join(__dirname, '../../../public', url));
  const len = b.readUInt32LE(12);
  const json = JSON.parse(b.subarray(20, 20 + len).toString('utf8')) as { nodes: { name: string; translation?: number[]; children?: number[]; rotation?: number[] }[] };
  const out = new Map<string, { parent: string | null; t: number[] }>();
  json.nodes.forEach((nd) => out.set(nd.name, { parent: null, t: nd.translation || [0, 0, 0] }));
  json.nodes.forEach((nd) => (nd.children || []).forEach((c) => { out.get(json.nodes[c].name)!.parent = nd.name; }));
  for (const nd of json.nodes) expect(nd.rotation ?? [0, 0, 0, 1]).toEqual([0, 0, 0, 1]);     // (the scene sets rotations outright)
  return out;
}

describe('Knockout: the model file has the pivots where the robot built from shapes has them', () => {
  // [node, parent, local position]: buildRobot's numbers in scene3d.ts
  const WANT: [string, string | null, number[]][] = [
    ['root', null, [0, 0, 0]], ['body', 'root', [0, 0.52, 0]], ['head', 'body', [0, 0.93, 0]], ['hat', 'head', [0, 0.4, 0]],
    ['key', 'body', [-0.27, 0.55, 0]], ['chest_door', 'body', [0.27, 0.52, 0]],
    ['left_shoulder', 'body', [0, 0.76, -0.48]], ['right_shoulder', 'body', [0, 0.76, 0.48]],
    ['shoulder_L', 'body', [0, 0.72, -0.45]], ['shoulder_R', 'body', [0, 0.72, 0.45]],
    ['elbow_L', 'shoulder_L', [0, -0.3, 0]], ['elbow_R', 'shoulder_R', [0, -0.3, 0]],
    ['glove_L', 'elbow_L', [0, -0.34, 0]], ['glove_R', 'elbow_R', [0, -0.34, 0]],
  ];
  it.each([NUTCRACKER_URL, DRUM_MAJOR_URL])('%s has every pivot under its expected parent and at its expected position', url => {
    const got = glbNodes(url);
    for (const name of ALL) expect(got.has(name), name).toBe(true);
    for (const [name, parent, t] of WANT) {
      const n = got.get(name)!;
      expect(n.parent, name).toBe(parent);
      n.t.forEach((v, k) => expect(v, `${name}[${k}]`).toBeCloseTo(t[k], 4));
    }
  });
  it('the face is painted on: only the skin of the head is outlined, never its eyes, brows, moustache or cheeks; the hat and body are', () => {
    for (const m of ['dark', 'white', 'cheek', 'nose', 'iris']) expect(inkless(['head_geo_3', 'head_geo', 'head'], m), m).toBe(true);
    expect(inkless(['head_geo_1', 'head_geo', 'head'], 'skin')).toBe(false);
    expect(inkless(['head_geo'], 'iris')).toBe(true);
    expect(inkless(['hat_geo_1', 'hat_geo', 'hat', 'head'], 'dark')).toBe(false);
    expect(inkless(['body_geo_2', 'body_geo', 'body'], 'white')).toBe(false);
  });
});
