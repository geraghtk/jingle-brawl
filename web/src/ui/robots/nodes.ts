// Nutcracker Knockout's modelled fighter (web/public/art/knockout/nutcracker.glb, made by tools/art/knockout/nutcracker.py):
// the names of the nodes the ring's scene turns, one for each pivot of the robot built from shapes, at the same points.
// No three.js here: a lookup by name.
import type { Part } from '../../core/minigames/robots/robots';

export const DRUM_MAJOR_URL = '/art/knockout/drum-major.glb';
export const NUTCRACKER_URL = '/art/knockout/nutcracker.glb';

/** The pivots by node name. `L` is the fighter's left (three.js z < 0, as in the robot built from shapes). */
export const PIVOT_NODES = {
  root: 'root', body: 'body', head: 'head', key: 'key',
  shoulder: { L: 'shoulder_L', R: 'shoulder_R' },
  elbow: { L: 'elbow_L', R: 'elbow_R' },
  glove: { L: 'glove_L', R: 'glove_R' },
} as const;

/** The parts that can be knocked off, by node name (each its own node, flung whole). */
export const PART_NODES: Record<Part, string> = {
  hat: 'hat', left_shoulder: 'left_shoulder', right_shoulder: 'right_shoulder', chest_door: 'chest_door', key: 'key', head: 'head',
};

export interface RobotNodes<T> {
  root: T; body: T; head: T; key: T;
  arms: { L: { shoulder: T; elbow: T; glove: T }; R: { shoulder: T; elbow: T; glove: T } };
  parts: Record<Part, T>;
}

/** Every node the scene needs, found by name; null if the model lacks any (the scene then keeps its shapes). */
export function robotNodes<T>(find: (name: string) => T | undefined | null): RobotNodes<T> | null {
  const need = (name: string): T => { const o = find(name); if (o == null) throw new Error(name); return o; };
  try {
    const arm = (s: 'L' | 'R') => ({ shoulder: need(PIVOT_NODES.shoulder[s]), elbow: need(PIVOT_NODES.elbow[s]), glove: need(PIVOT_NODES.glove[s]) });
    const parts = Object.fromEntries((Object.keys(PART_NODES) as Part[]).map((p) => [p, need(PART_NODES[p])])) as Record<Part, T>;
    return { root: need(PIVOT_NODES.root), body: need(PIVOT_NODES.body), head: need(PIVOT_NODES.head), key: need(PIVOT_NODES.key), arms: { L: arm('L'), R: arm('R') }, parts };
  } catch {
    return null;
  }
}

/** The modelled fighter's materials, by role: the coat takes the side's colour; skin-like paint is shaded softly. */
export const COAT_MATERIAL = 'team';
export const SOFT_MATERIALS = new Set(['skin', 'white', 'cheek', 'nose', 'iris']);

/** The face is painted on: its eyes, brows, moustache, teeth, nose and cheeks are pieces of the head's own geometry
 *  (`head_geo`) and get no ink outline of their own (an outline each read as a scribble); the head's skin does, so its
 *  silhouette keeps one. `names`: the mesh's name and its parents' names. */
export const FACE_GEO = 'head_geo';
export const inkless = (names: readonly string[], material: string): boolean =>
  material !== 'skin' && names.some((n) => n === FACE_GEO || n.startsWith(`${FACE_GEO}_`));
