// Mecha Santa Mayhem's modelled robot (web/public/art/mecha/mecha_santa.glb, made by tools/art/mecha/santa.py): the
// names of the nodes the rooftop scene moves, one for each group of the robot built from shapes, at the same pivots.
// No three.js here: a lookup by name, and the numbers both robots share.

export const MECHA_SANTA_URL = '/art/mecha/mecha_santa.glb';

/** The pivots both robots share (inside `tilt`, before its scale): the hips' height (the body is put back there every
 *  frame), how far apart the legs are, the shoulders' height above the hips, and the whole robot's scale. */
export const SANTA = { hip: 0.95, legZ: 0.34, shoulderY: 1.04, scale: 0.9 } as const;

/** The groups by node name. Index 0 is the far side (three.js z < 0), as in the robot built from shapes. */
export const SANTA_NODES = {
  root: 'root', tilt: 'tilt', body: 'body', key: 'key', flame: 'flame',
  legs: ['leg0', 'leg1'], arms: ['arm0', 'arm1'],
} as const;

export interface SantaNodes<T> {
  root: T; tilt: T; body: T; key: T; flame: T;
  legs: [T, T]; arms: [T, T];
}

/** Every node the scene moves, found by name; null if the model lacks any (the scene then keeps its shapes). */
export function santaNodes<T>(find: (name: string) => T | undefined | null): SantaNodes<T> | null {
  const need = (name: string): T => { const o = find(name); if (o == null) throw new Error(name); return o; };
  try {
    const N = SANTA_NODES;
    return {
      root: need(N.root), tilt: need(N.tilt), body: need(N.body), key: need(N.key), flame: need(N.flame),
      legs: [need(N.legs[0]), need(N.legs[1])], arms: [need(N.arms[0]), need(N.arms[1])],
    };
  } catch {
    return null;
  }
}

/** The materials by role: the coat takes the team's colour; skin-like paint is shaded softly; the flame is its own light. */
export const COAT_MATERIAL = 'team';
export const SOFT_MATERIALS = new Set(['skin', 'white', 'eye', 'nose', 'blush', 'mouth']);
export const FLAME_MATERIALS = new Set(['flame', 'flame_core']);

/** The face is painted on: its eyes, nose, cheeks, moustache, smile and rivets are under the `face` node and get no ink
 *  outline of their own (an outline each read as a scribble), nor does the skin painted on the helmet. The helmet, the
 *  beard and the fur trim do, so the head keeps its silhouette. The flame is light, never outlined.
 *  `names`: the mesh's name and its parents' names. */
export const FACE_NODE = 'face';
export const inkless = (names: readonly string[], material: string): boolean =>
  FLAME_MATERIALS.has(material) || material === 'skin' || names.some((n) => n === FACE_NODE);
