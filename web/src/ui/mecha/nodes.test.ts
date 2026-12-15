import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { CLOCKWORK_URL, inkless, loadSanta, MECHA_SANTA_URL, SANTA, SANTA_NODES, santaNodes } from './nodes';

const ALL = [SANTA_NODES.root, SANTA_NODES.tilt, SANTA_NODES.body, SANTA_NODES.key, SANTA_NODES.flame, SANTA_NODES.head, SANTA_NODES.aerial, SANTA_NODES.smile, ...SANTA_NODES.brows, ...SANTA_NODES.legs, ...SANTA_NODES.arms];

describe('Mecha Santa: the modelled robot is found by node name', () => {
  it('fills every group from the names', () => {
    const n = santaNodes((name) => ({ name }));
    expect(n).not.toBeNull();
    expect(n!.legs).toEqual([{ name: 'leg0' }, { name: 'leg1' }]);
    expect(n!.arms[1]).toEqual({ name: 'arm1' });
    expect(n!.flame).toEqual({ name: 'flame' });
  });
  it('gives nothing when the model lacks any of them (the scene keeps its shapes)', () => {
    for (const missing of ALL) expect(santaNodes((name) => (name === missing ? undefined : { name }))).toBeNull();
  });
});

interface GlbNode { name: string; translation?: number[]; rotation?: number[]; scale?: number[]; children?: number[] }
/** The nodes of the .glb the scene loads: each named node's parent, local position and scale (three.js units). */
function glbNodes(url: string): Map<string, { parent: string | null; t: number[]; s: number[] }> {
  const b = readFileSync(join(__dirname, '../../../public', url));
  const len = b.readUInt32LE(12);
  const json = JSON.parse(b.subarray(20, 20 + len).toString('utf8')) as { nodes: GlbNode[] };
  const out = new Map<string, { parent: string | null; t: number[]; s: number[] }>();
  json.nodes.forEach((nd) => out.set(nd.name, { parent: null, t: nd.translation || [0, 0, 0], s: nd.scale || [1, 1, 1] }));
  json.nodes.forEach((nd) => (nd.children || []).forEach((c) => { out.get(json.nodes[c].name)!.parent = nd.name; }));
  // (the scene sets rotations outright, and the flame is built pointing backwards: no node may bring its own turn)
  for (const nd of json.nodes) expect(nd.rotation ?? [0, 0, 0, 1], nd.name).toEqual([0, 0, 0, 1]);
  return out;
}

describe('Mecha Santa model selection', () => {
  const good = { scene: { getObjectByName: (name: string) => ({ name }) } };
  const incomplete = { scene: { getObjectByName: () => undefined } };
  it('loads Workshop Loader alone when its rig is usable', async () => {
    const requests: string[] = [];
    await loadSanta(async url => { requests.push(url); return good; });
    expect(requests).toEqual(['/art/mecha/workshop-loader.glb']);
  });
  it.each(['missing', 'incomplete'])('uses Clockwork when the loader is %s', async problem => {
    const requests: string[] = [];
    const model = await loadSanta(async url => {
      requests.push(url);
      if (url === CLOCKWORK_URL) return good;
      if (problem === 'missing') throw new Error('404');
      return incomplete;
    });
    expect(model).toBe(good);
    expect(requests).toEqual([MECHA_SANTA_URL, CLOCKWORK_URL]);
  });
  it('rejects two broken rigs so the scene can keep its shapes and retry', async () => {
    await expect(loadSanta(async () => incomplete)).rejects.toThrow(CLOCKWORK_URL);
  });
});

describe.each([MECHA_SANTA_URL, CLOCKWORK_URL])('Mecha Santa pivots in %s', url => {
  const got = glbNodes(url);
  it('names every group the scene moves, under the same parent', () => {
    for (const name of ALL) expect(got.has(name), name).toBe(true);
    const parents: [string, string | null][] = [['root', null], ['tilt', 'root'], ['leg0', 'tilt'], ['leg1', 'tilt'], ['body', 'tilt'],
      ['arm0', 'body'], ['arm1', 'body'], ['key', 'body'], ['flame', 'body'], ['face', 'head'], ['head', 'body'],
      ['aerial', 'head'], ['brow0', 'face'], ['brow1', 'face'], ['smile', 'face']];
    for (const [name, parent] of parents) expect(got.get(name)?.parent, name).toBe(parent);
  });
  it('the hips, the body and the scale are buildSanta\'s numbers (the body is put back at the hips every frame)', () => {
    got.get('tilt')!.s.forEach((v) => expect(v).toBeCloseTo(SANTA.scale, 5));
    const near = (name: string, t: number[]) => got.get(name)!.t.forEach((v, k) => expect(v, `${name}[${k}]`).toBeCloseTo(t[k], 4));
    for (const name of ['brow0', 'brow1']) expect(got.get(name)!.t[1]).toBeCloseTo(SANTA.browY, 4);
    near('root', [0, 0, 0]);
    near('tilt', [0, 0, 0]);
    near('body', [0, SANTA.hip, 0]);
    near('leg0', [0, SANTA.hip, -SANTA.legZ]);
    near('leg1', [0, SANTA.hip, SANTA.legZ]);
  });
  it('the shoulders are at the shapes\' height, arm 0 on the far side; the key and the flame are behind (-x), on the middle', () => {
    for (const [name, side] of [['arm0', -1], ['arm1', 1]] as const) {
      const [x, y, z] = got.get(name)!.t;
      expect(x).toBeCloseTo(0, 4);
      expect(y).toBeCloseTo(SANTA.shoulderY, 4);
      expect(Math.sign(z)).toBe(side);
    }
    for (const name of ['key', 'flame']) {
      const [x, , z] = got.get(name)!.t;
      expect(x, name).toBeLessThan(0);
      expect(z, name).toBeCloseTo(0, 4);
    }
  });
  it('the face is painted on: nothing under the face node is outlined, nor the skin, nor the flame; the helmet, beard and coat are', () => {
    for (const m of ['steel', 'eye', 'dark', 'white', 'nose', 'blush', 'mouth']) expect(inkless(['face_mesh_2', 'face_mesh', 'face', 'head', 'body'], m), m).toBe(true);
    expect(inkless(['head_mesh_2', 'head_mesh', 'head', 'body'], 'skin')).toBe(true);
    expect(inkless(['flame_mesh_0', 'flame_mesh', 'flame', 'body'], 'flame')).toBe(true);
    for (const m of ['team', 'white', 'steel', 'iron']) expect(inkless(['head_mesh_1', 'head_mesh', 'head', 'body'], m), m).toBe(false);
    expect(inkless(['body_mesh_1', 'body_mesh', 'body', 'tilt'], 'white')).toBe(false);
  });
});
