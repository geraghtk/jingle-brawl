// The riders of North Pole Snowboard Cross, built from simple shapes in the house look (ui/toon3d.ts): an elf, a
// polar bear, a penguin, a snowman, a gingerbread man, a reindeer. Each is seen mostly from behind, so each is told
// by what shows from there: a hat, ears, antlers, a tail, a scarf flying. They ride with knees bent, one foot in
// front of the other, arms out for balance, a race bib on the back; the board is their side's colour whatever they wear.
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import type { GLTF } from 'three/examples/jsm/loaders/GLTFLoader.js';
import * as SkeletonUtils from 'three/examples/jsm/utils/SkeletonUtils.js';
import type { RiderLook } from '../../core/minigames/snowcross/view';
import { at, ball, box, cone, cyl } from '../toon3d';
import { jacketHex, KIND_HEX } from './fx';

const hex = (s: string) => new THREE.Color(s).getHex();
/** `arms`: each pivots at its shoulder (they lift in the air and tip with a lean). `scarf`: it flies behind. */
export interface RiderModel {
  root: THREE.Group; body: THREE.Group; board: THREE.Group; arms: [THREE.Group, THREE.Group]; scarf: THREE.Group | null; made: string;
  /** A modelled rider (a .glb made in Blender: tools/art/snowcross) moves by its own animations: the scene names the one to play. */
  anim?: { update(dt: number, won?: boolean): void; play(name: RiderMove): void };
}
export type RiderMove = 'ride' | 'tuck' | 'air' | 'skid';
/** The kinds that have a modelled rider, and where it is served from. The others are built from shapes below. */
const MODELS: Record<string, string> = {
  elf: '/art/snowcross/elf.glb', polar_bear: '/art/snowcross/polar_bear.glb', penguin: '/art/snowcross/penguin.glb',
  snowman: '/art/snowcross/snowman.glb', gingerbread: '/art/snowcross/gingerbread.glb', reindeer: '/art/snowcross/reindeer.glb',
};
const loaded = new Map<string, Promise<GLTF>>();
/** A turn about the upright for every model, should an export come out facing the wrong way (it does not today). */
const FACING = 0;
/** A colour made bolder: more saturated, and neither washed out nor muddy (white, black and skin are left alone). */
function bold(c: THREE.Color): THREE.Color {
  const hsl = { h: 0, s: 0, l: 0 };
  c.getHSL(hsl);
  if (hsl.s < 0.12 || hsl.l > 0.9 || hsl.l < 0.08) return c;
  return c.setHSL(hsl.h, Math.min(1, hsl.s * 1.35 + 0.08), Math.min(0.62, Math.max(0.3, hsl.l)));
}
/** Three flat steps of light and shade for a modelled rider (shadow, mid, lit), so a face and a jacket have form:
 *  with the plain toon ramp and this much sky light they came out as one flat colour. */
const SHADES = ramp([150, 212, 255]);
function ramp(steps: number[]): THREE.DataTexture {
  const t = new THREE.DataTexture(new Uint8Array(steps.flatMap((v) => [v, v, v, 255])), steps.length, 1, THREE.RGBAFormat);
  t.minFilter = t.magFilter = THREE.NearestFilter;
  t.needsUpdate = true;
  return t;
}
/** Bodies and faces: two gentle steps. */
const SOFT = ramp([215, 255]);
/** The materials that are clothing (the rest is the character itself). */
const CLOTHES = new Set(['trousers', 'scarf', 'accent', 'jacket', 'team', 'scarf_main', 'scarf_stripe']);
// --- the shared wardrobe (tools/art/snowcross: wardrobe.glb, wardrobe.json): hats, scarves, goggles and boards made
// once for the riders' one skeleton, and fitted to each kind of rider by numbers (a scale and an offset about a bone)
interface Fit { scale: [number, number, number]; offset: [number, number, number] }
interface WardrobeJson {
  fitBones: Record<string, string>;
  fit: Record<string, Record<string, Fit>>;
  overrides?: Record<string, Record<string, Fit>>;
  defaults: Record<string, { hat?: string; scarf?: string; goggles?: string; board?: string }>;
}
interface Kit { gltf: GLTF; json: WardrobeJson }
let kit: Promise<Kit> | null = null;
function wardrobe(): Promise<Kit> {
  kit ||= Promise.all([new GLTFLoader().loadAsync('/art/snowcross/wardrobe.glb'), fetch('/art/snowcross/wardrobe.json').then((r) => { if (!r.ok) throw new Error('no wardrobe'); return r.json() as Promise<WardrobeJson>; })])
    .then(([gltf, json]) => ({ gltf, json }));
  kit.catch(() => { kit = null; });
  return kit;
}
/** The piece a look asks for in a slot: its own pick, `none`, or what that kind of rider wears by habit. */
function pieceFor(look: RiderLook, slot: 'hat' | 'scarf' | 'goggles', json: WardrobeJson): string | null {
  const pick = look[slot];
  if (pick === 'none') return null;
  if (pick !== 'auto') return `${slot}_${pick}`;
  return json.defaults[look.kind]?.[slot] || null;
}
/** Put one piece on a rider: its geometry fitted to this kind (scaled about the slot's bone, then moved), and bound
 *  to the rider's own bones by name, so the rider's moves carry it. */
function wear(root: THREE.Object3D, body: THREE.SkinnedMesh, kind: string, name: string, slot: string | null, k: Kit) {
  const piece = k.gltf.scene.getObjectByName(name);
  if (!piece) return;
  const M = new THREE.Matrix4();
  const fit = slot ? k.json.overrides?.[kind]?.[name] || k.json.fit[kind]?.[slot] : null;
  if (slot && fit) {
    const at = body.skeleton.bones.findIndex((b) => b.name === k.json.fitBones[slot]);
    if (at >= 0) {
      const P = new THREE.Vector3().setFromMatrixPosition(body.skeleton.boneInverses[at].clone().invert());
      M.makeTranslation(P.x + fit.offset[0], P.y + fit.offset[1], P.z + fit.offset[2])
        .multiply(new THREE.Matrix4().makeScale(fit.scale[0], fit.scale[1], fit.scale[2]))
        .multiply(new THREE.Matrix4().makeTranslation(-P.x, -P.y, -P.z));
    }
  }
  piece.traverse((o) => {
    const from = o as THREE.SkinnedMesh;
    if (!from.isSkinnedMesh) return;
    const geo = from.geometry.clone();
    geo.applyMatrix4(M);
    const bones = from.skeleton.bones.map((b) => root.getObjectByName(b.name) as THREE.Bone).filter(Boolean);
    if (bones.length !== from.skeleton.bones.length) return;                 // (a bone this rider has not got: the piece is left off)
    const inverses = bones.map((b) => body.skeleton.boneInverses[body.skeleton.bones.indexOf(b)] || new THREE.Matrix4());
    const mesh = new THREE.SkinnedMesh(geo, from.material);
    mesh.name = name;
    mesh.bind(new THREE.Skeleton(bones, inverses), body.bindMatrix);
    body.parent?.add(mesh);
  });
}
/** Dress a rider from the wardrobe: the board, and whatever hat, scarf and goggles the look asks for. */
function dress(root: THREE.Object3D, look: RiderLook, k: Kit) {
  let body: THREE.SkinnedMesh | null = null;
  root.traverse((o) => { if (!body && (o as THREE.SkinnedMesh).isSkinnedMesh) body = o as THREE.SkinnedMesh; });
  if (!body) return;
  wear(root, body, look.kind, `board_${look.board}`, null, k);
  for (const slot of ['hat', 'scarf', 'goggles'] as const) { const name = pieceFor(look, slot, k.json); if (name) wear(root, body, look.kind, name, slot, k); }
}

const hulls = new WeakMap<THREE.BufferGeometry, THREE.BufferGeometry>();
/** The geometry an ink outline is drawn from: the mesh's own, but with one normal for every place, the average of
 *  all the faces that meet there. Pushed out along its own hard-edged normals a mesh comes apart at every crease,
 *  into spikes and loose slivers (the snowman's bindings and coal did: the owner saw "odd shape anomalies"). */
function hullOf(geo: THREE.BufferGeometry): THREE.BufferGeometry {
  const had = hulls.get(geo);
  if (had) return had;
  const pos = geo.getAttribute('position'), nor = geo.getAttribute('normal');
  const out = geo.clone();
  if (pos && nor) {
    const sums = new Map<string, [number, number, number]>(), keys: string[] = [];
    for (let i = 0; i < pos.count; i++) {
      const k = `${Math.round(pos.getX(i) * 2000)},${Math.round(pos.getY(i) * 2000)},${Math.round(pos.getZ(i) * 2000)}`;
      keys.push(k);
      const s2 = sums.get(k) || [0, 0, 0];
      s2[0] += nor.getX(i); s2[1] += nor.getY(i); s2[2] += nor.getZ(i);
      sums.set(k, s2);
    }
    const smooth = new Float32Array(pos.count * 3);
    for (let i = 0; i < pos.count; i++) {
      const [x, y, z] = sums.get(keys[i])!, len = Math.hypot(x, y, z) || 1;
      smooth[i * 3] = x / len; smooth[i * 3 + 1] = y / len; smooth[i * 3 + 2] = z / len;
    }
    out.setAttribute('normal', new THREE.BufferAttribute(smooth, 3));
  }
  hulls.set(geo, out);
  return out;
}
const INK_HULL = new THREE.MeshBasicMaterial({ color: 0x1d2a3a, side: THREE.BackSide });
INK_HULL.onBeforeCompile = (shader) => {
  shader.vertexShader = shader.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>' + String.fromCharCode(10) + 'transformed += normalize(normal) * 0.013;');
};
/** The modelled rider for a look, if its kind has one: loaded once, copied for each rider, coloured by material name
 *  (`team`: the side's colour on the board and the hat; `jacket`: the rider's own pick). Rejects when it cannot be had. */
export function modelledRider(look: RiderLook, team: string, lane?: number): Promise<RiderModel> | null {
  const url = MODELS[look.kind];
  if (!url) return null;
  if (!loaded.has(url)) loaded.set(url, new GLTFLoader().loadAsync(url));
  return Promise.all([loaded.get(url)!, wardrobe()]).then(([gltf, kit]) => {
    const root = SkeletonUtils.clone(gltf.scene) as THREE.Group;
    // Each digit has its own skinned primitive. Prune before making ink hulls.
    const unused: THREE.Object3D[] = [];
    root.traverse((o) => {
      const material = (o as THREE.Mesh).material;
      const name = Array.isArray(material) ? undefined : material?.name;
      if (name && /^lane[1-4]$/.test(name) && (lane == null || name !== 'lane' + (lane + 1))) unused.push(o);
    });
    for (const o of unused) o.removeFromParent();
    dress(root, look, kit);
    const paint: Record<string, string> = { team, jacket: jacketHex(look, team), scarf_main: jacketHex(look, team) };   // a scarf's knit takes the colour pick (the team's unless chosen); its stripes stay white
    const made = new Map<string, THREE.Material>();
    const meshes: THREE.Mesh[] = [];
    const openEyes: THREE.Mesh[] = [], closedEyes: THREE.Mesh[] = [];
    root.traverse((o) => {
      const mesh = o as THREE.Mesh;
      if (!mesh.isMesh) return;
      mesh.castShadow = true;
      const toon = (m: THREE.Material) => {
        if (!made.has(m.name)) {
          // (bold, as the riders built from shapes are: the model's own colours are pushed toward full strength)
          // (clothes are pushed toward full strength; skin, fur, feathers, biscuit and snow keep the colour they were
          // given, and softer shading: bold, a brown reindeer went orange and a face took a hard band of shadow)
          // North Star bakes the fabric into the base map. Keep it shared across clones
          // and tint it with the chosen jacket colour, just as in the wardrobe.
          const { color: own, map } = m as THREE.MeshStandardMaterial;
          const color = paint[m.name] ? new THREE.Color(paint[m.name]) : CLOTHES.has(m.name) ? bold(own.clone()) : own;
          made.set(m.name, new THREE.MeshToonMaterial({ color, map, name: m.name, gradientMap: CLOTHES.has(m.name) || paint[m.name] ? SHADES : SOFT }));
        }
        return made.get(m.name)!;
      };
      mesh.material = Array.isArray(mesh.material) ? mesh.material.map(toon) : toon(mesh.material);
      // An expanded outline would swallow the freckles and double the eyelids.
      const name = Array.isArray(mesh.material) ? '' : mesh.material.name;
      if (!name.startsWith('paint_')) meshes.push(mesh);
      if (name === 'paint_eye' || name === 'paint_white') openEyes.push(mesh);
      if (name === 'paint_closed') {
        mesh.visible = false;
        closedEyes.push(mesh);
      }
    });
    // the ink outline of the house look: the same mesh again, pushed out along its normals and seen from inside
    for (const mesh of meshes) {
      const skinned = mesh as THREE.SkinnedMesh;
      const hull = skinned.isSkinnedMesh ? new THREE.SkinnedMesh(hullOf(mesh.geometry), INK_HULL) : new THREE.Mesh(hullOf(mesh.geometry), INK_HULL);
      if (skinned.isSkinnedMesh) (hull as unknown as THREE.SkinnedMesh).bind(skinned.skeleton, skinned.bindMatrix);
      hull.position.copy(mesh.position); hull.quaternion.copy(mesh.quaternion); hull.scale.copy(mesh.scale);
      hull.frustumCulled = false;
      mesh.parent?.add(hull);
    }
    const mixer = new THREE.AnimationMixer(root);
    const actions = new Map(gltf.animations.map((clip) => [clip.name, mixer.clipAction(clip)]));
    let on = '';
    const play = (name: RiderMove) => {
      if (on === name || !actions.has(name)) return;
      const next = actions.get(name)!, was = actions.get(on);
      next.reset().setEffectiveWeight(1).fadeIn(0.14).play();
      was?.fadeOut(0.14);
      on = name;
    };
    // Stagger the blinks of riders sharing a lineup. Only the face changes, so
    // a blink can finish even while the body crossfades between moves.
    const blinkOffset = (root.id % 17) * .13;
    const update = (dt: number, won = false) => {
      mixer.update(dt);
      if (!closedEyes.length) return;
      const closed = won || (mixer.time + blinkOffset) % 4.7 >= 4.56;
      for (const eye of openEyes) eye.visible = !closed;
      for (const eye of closedEyes) eye.visible = closed;
    };
    play('ride');
    const holder = new THREE.Group();
    root.rotation.y = FACING;
    holder.add(root);
    return { root: holder, body: root, board: (root.getObjectByName('Board') as THREE.Group) || root, arms: [new THREE.Group(), new THREE.Group()], scarf: null, made: lookKey(look, team, lane), anim: { update, play } };
  });
}

function boardOf(team: number, pattern: string): THREE.Group {
  const g = new THREE.Group();
  g.add(box(0.46, 0.07, 1.8, team));
  // (the nose and the tail turn up, and are rounded off)
  for (const z of [-1, 1]) { const tip = at(cyl(0.23, 0.23, 0.07, team, 14), 0, 0.045, z * 0.92); tip.rotation.x = z * -0.28; g.add(tip); }
  const paint = (w: number, d: number, z: number, c: number) => g.add(at(new THREE.Mesh(new THREE.BoxGeometry(w, 0.014, d), new THREE.MeshBasicMaterial({ color: c })), 0, 0.04, z));
  if (pattern === 'stripe') { paint(0.46, 0.16, 0.42, 0xffffff); paint(0.46, 0.16, -0.42, 0xffffff); }
  else if (pattern === 'flame') { paint(0.4, 0.5, -0.55, 0xffc21a); paint(0.26, 0.34, -0.2, 0xff7a1a); paint(0.14, 0.2, 0.08, 0xff3b3b); }
  else if (pattern === 'star') { paint(0.24, 0.24, 0, 0xffe680); paint(0.12, 0.12, 0.5, 0xffe680); paint(0.12, 0.12, -0.5, 0xffe680); }
  // bindings
  g.add(at(box(0.5, 0.09, 0.16, 0x1d2a3a), 0, 0.07, -0.34), at(box(0.5, 0.09, 0.16, 0x1d2a3a), 0, 0.07, 0.34));
  return g;
}

interface Suit { fur: number; top: number; legs: number; head: number; mitt: number; boot: number; wide: number }
/** A limb from `a` to `b`: a rounded bar. */
function limb(a: THREE.Vector3, b: THREE.Vector3, r: number, c: number): THREE.Group {
  const g = cyl(r, r * 0.92, a.distanceTo(b), c, 10);
  g.position.copy(a).lerp(b, 0.5);
  g.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), b.clone().sub(a).normalize());
  return g;
}
const V = (x: number, y: number, z: number) => new THREE.Vector3(x, y, z);

/** A rider on two legs, facing down the hill (-z): the board runs under them, front foot ahead of the back one. */
function walker(s: Suit, team: number): { g: THREE.Group; upper: THREE.Group; arms: [THREE.Group, THREE.Group]; headY: number } {
  const legs = new THREE.Group(), g = new THREE.Group(), w = s.wide;
  // legs: boots on the board, knees bent out, hips low
  for (const z of [-0.34, 0.34]) {
    // (boots across the board, toes to the side; both knees bend over the toes)
    legs.add(at(box(0.36, 0.16, 0.2 * w, s.boot), 0.03, 0.14, z));
    const knee = V(0.16, 0.46, z * 0.95), hip = V(0, 0.74, z * 0.42);
    legs.add(limb(V(0, 0.2, z), knee, 0.12 * w, s.legs), limb(knee, hip, 0.14 * w, s.legs), at(ball(0.13 * w, s.legs), knee.x, knee.y, knee.z));
  }
  // the body: hips, a chest leaning into the hill, shoulders
  g.add(at(ball(0.26 * w, s.legs), 0, 0.78, 0));
  const chest = cyl(0.3 * w, 0.27 * w, 0.56, s.top, 16);
  chest.position.set(0, 1.08, -0.05); chest.rotation.x = -0.2;
  g.add(chest, at(ball(0.3 * w, s.top), 0, 1.34, -0.1));
  // a race bib on the back, in the side's colour
  const bib = at(new THREE.Mesh(new THREE.PlaneGeometry(0.34 * w, 0.3), new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide })), 0, 1.12, 0.26 * w);
  bib.rotation.x = -0.2;
  const mark = at(new THREE.Mesh(new THREE.PlaneGeometry(0.2 * w, 0.14), new THREE.MeshBasicMaterial({ color: team, side: THREE.DoubleSide })), 0, 0, 0.005);
  bib.add(mark); g.add(bib);
  // arms out for balance, each on its shoulder
  const arms = [-1, 1].map((side) => {
    const arm = new THREE.Group();
    arm.position.set(side * 0.3 * w, 1.34, -0.1);
    const elbow = V(side * 0.34, -0.12, -0.04), hand = V(side * 0.62, -0.2, -0.16);
    arm.add(limb(V(0, 0, 0), elbow, 0.105 * w, s.top), limb(elbow, hand, 0.095 * w, s.top), at(ball(0.13 * w, s.mitt), hand.x, hand.y, hand.z));
    g.add(arm);
    return arm;
  }) as [THREE.Group, THREE.Group];
  // side-on to the hill: the chest faces the toe side, so the arms lie along the board, front hand leading
  const whole = new THREE.Group();
  g.rotation.y = -1.2;
  whole.add(legs, g);
  return { g: whole, upper: g, arms, headY: 1.72 };
}

/** A scarf round the neck with a tail that flies out behind. */
function scarfOf(color: number, y: number, r: number): THREE.Group {
  const g = new THREE.Group();
  g.add(at(cyl(r, r, 0.12, color, 14), 0, y, -0.08));
  const tail = new THREE.Group();
  tail.position.set(0.12, y, r * 0.8);
  tail.add(at(box(0.16, 0.05, 0.5, color), 0, 0, 0.25), at(box(0.16, 0.05, 0.14, 0xffffff), 0, 0, 0.56));
  g.add(tail);
  g.userData.tail = tail;
  g.rotation.y = 1.2;                           // (the body is side-on: the tail still flies straight back up the hill)
  return g;
}

function build(kind: string, jacket: number, team: number): { g: THREE.Group; arms: [THREE.Group, THREE.Group]; scarf: THREE.Group | null } {
  const k = KIND_HEX[kind] || KIND_HEX.elf;
  const fur = k.body ? hex(k.body) : jacket, head = hex(k.head);
  if (kind === 'snowman') {
    // three balls on the board, stick arms, a top hat
    const g = new THREE.Group();
    g.add(at(ball(0.44, fur), 0, 0.5, 0), at(ball(0.34, fur), 0, 1.08, -0.04), at(ball(0.26, head), 0, 1.56, -0.08));
    g.add(at(cone(0.055, 0.3, 0xff7a1a, 8), 0, 1.56, -0.4).rotateX(-Math.PI / 2));
    g.add(at(cyl(0.21, 0.21, 0.3, 0x1d2a3a, 16), 0, 1.92, -0.08), at(cyl(0.32, 0.32, 0.05, 0x1d2a3a, 16), 0, 1.78, -0.08), at(cyl(0.215, 0.215, 0.07, team, 16), 0, 1.83, -0.08));
    for (const y of [0.98, 1.16]) g.add(at(ball(0.045, 0x1d2a3a), 0, y, -0.36));
    const arms = [-1, 1].map((side) => {
      const arm = new THREE.Group();
      arm.position.set(side * 0.3, 1.16, -0.04);
      const hand = V(side * 0.6, 0.1, -0.1);
      arm.add(limb(V(0, 0, 0), hand, 0.035, 0x6b4a2b), limb(hand, V(side * 0.72, 0.26, -0.1), 0.025, 0x6b4a2b), limb(hand, V(side * 0.76, 0.04, -0.14), 0.025, 0x6b4a2b));
      g.add(arm);
      return arm;
    }) as [THREE.Group, THREE.Group];
    const scarf = scarfOf(jacket, 1.33, 0.3);
    scarf.rotation.y = 0;                        // (a snowman faces down the hill: nothing to undo)
    g.add(scarf);
    return { g, arms, scarf };
  }
  const suit: Suit = kind === 'elf' ? { fur, top: jacket, legs: 0x2f4f3a, head, mitt: 0xffffff, boot: 0x1d2a3a, wide: 1 }
    : kind === 'polar_bear' ? { fur, top: fur, legs: fur, head, mitt: fur, boot: 0xe6edf5, wide: 1.32 }
    : kind === 'penguin' ? { fur, top: fur, legs: fur, head, mitt: fur, boot: 0xffa51a, wide: 1.2 }
    : kind === 'gingerbread' ? { fur, top: fur, legs: fur, head, mitt: fur, boot: fur, wide: 1.15 }
    : { fur, top: fur, legs: fur, head, mitt: 0x3a2a1c, boot: 0x3a2a1c, wide: 1.1 };
  const { g: whole, upper: g, arms, headY } = walker(suit, team);
  const hy = headY, hz = 0;
  const H = new THREE.Group();
  H.position.z = -0.14;
  H.rotation.y = 0.85;                          // the head looks down the hill while the body is side-on
  g.add(H);
  const big = kind === 'polar_bear' ? 0.36 : kind === 'penguin' ? 0.3 : 0.29;
  H.add(at(ball(big, head), 0, hy, hz));
  let scarf: THREE.Group | null = null;
  if (kind === 'elf') {
    // a tall hat that flops back, with a pom; pointed ears; a belt
    const hat = cone(0.27, 0.7, team, 16); hat.position.set(0, hy + 0.42, hz + 0.1); hat.rotation.x = 0.5; H.add(hat);
    H.add(at(cyl(0.3, 0.3, 0.1, 0xffffff, 16), 0, hy + 0.14, hz), at(ball(0.1, 0xffffff), 0, hy + 0.7, hz + 0.42));
    for (const side of [-1, 1]) H.add(at(cone(0.07, 0.26, head, 6), side * 0.32, hy + 0.02, hz).rotateZ(-side * 1.25));
    g.add(at(cyl(0.305, 0.305, 0.09, 0x1d2a3a, 16), 0, 0.86, -0.02), at(box(0.12, 0.1, 0.04, 0xffc21a), 0, 0.86, 0.29));
    scarf = scarfOf(0xffffff, hy - 0.3, 0.26); g.add(scarf);
  } else if (kind === 'polar_bear') {
    for (const side of [-1, 1]) H.add(at(ball(0.13, head), side * 0.26, hy + 0.3, hz), at(ball(0.07, 0xd9a6b0), side * 0.26, hy + 0.3, hz + 0.09));
    H.add(at(ball(0.15, 0xe6edf5), 0, hy - 0.06, hz - 0.3), at(ball(0.06, 0x1d2a3a), 0, hy - 0.02, hz - 0.44));
    g.add(at(ball(0.13, fur), 0, 0.82, 0.36));
    scarf = scarfOf(jacket, hy - 0.36, 0.34); g.add(scarf);
  } else if (kind === 'penguin') {
    const belly = at(ball(0.3, 0xf4f8fc), 0, 1.08, -0.24); belly.scale.set(0.9, 1.15, 0.6); g.add(belly);
    H.add(at(cone(0.09, 0.26, 0xffa51a, 8), 0, hy - 0.04, hz - 0.36).rotateX(-Math.PI / 2));
    // a bobble hat in the rider's colour, and a little tail
    H.add(at(ball(0.3, jacket), 0, hy + 0.12, hz + 0.02), at(cyl(0.31, 0.31, 0.1, 0xffffff, 16), 0, hy + 0.02, hz), at(ball(0.11, 0xffffff), 0, hy + 0.44, hz + 0.02));
    g.add(at(cone(0.12, 0.3, fur, 8), 0, 0.72, 0.4).rotateX(1.9));
    // (flippers, not arms)
    arms.forEach((arm) => arm.scale.set(1, 0.6, 1.5));
  } else if (kind === 'gingerbread') {
    // icing at the wrists, the ankles and round the head; buttons down the back as well as the front
    for (const z of [-0.34, 0.34]) whole.add(at(cyl(0.15, 0.15, 0.05, 0xffffff, 12), 0, 0.26, z));
    arms.forEach((arm, i) => arm.add(at(cyl(0.11, 0.11, 0.05, 0xffffff, 10), (i ? 1 : -1) * 0.5, -0.17, -0.1).rotateZ(Math.PI / 2)));
    H.add(at(cyl(0.3, 0.3, 0.05, 0xffffff, 16), 0, hy + 0.16, hz));
    for (const y of [1.0, 1.2]) g.add(at(ball(0.055, 0xff5c7a), 0, y, -0.34), at(ball(0.055, 0x7be0c0), 0.16, y, 0.3));
    scarf = scarfOf(jacket, hy - 0.3, 0.29); g.add(scarf);
  } else {
    // a reindeer: antlers that branch, ears, a red nose, a white tail
    for (const side of [-1, 1]) {
      const base = V(side * 0.14, hy + 0.24, hz), tip = V(side * 0.34, hy + 0.72, hz + 0.04);
      H.add(limb(base, tip, 0.04, 0xd9c7a0), limb(base.clone().lerp(tip, 0.5), V(side * 0.5, hy + 0.56, hz - 0.08), 0.03, 0xd9c7a0), limb(base.clone().lerp(tip, 0.8), V(side * 0.2, hy + 0.86, hz - 0.1), 0.03, 0xd9c7a0));
      H.add(at(cone(0.08, 0.24, head, 6), side * 0.34, hy + 0.1, hz + 0.04).rotateZ(-side * 1.2));
    }
    H.add(at(ball(0.14, 0xa97848), 0, hy - 0.06, hz - 0.26), at(ball(0.08, 0xff3b3b), 0, hy - 0.02, hz - 0.4));
    g.add(at(ball(0.1, 0xffffff), 0, 0.84, 0.34));
    scarf = scarfOf(jacket, hy - 0.3, 0.3); g.add(scarf);
  }
  // goggles on every face (the strap shows from behind)
  if (kind !== 'reindeer') H.add(at(cyl(big + 0.012, big + 0.012, 0.07, 0x1d2a3a, 18), 0, hy + 0.04, hz));
  return { g: whole, arms, scarf };
}

export const lookKey = (look: RiderLook, team: string, lane?: number) => `${look.kind}|${look.jacket}|${look.board}|${look.hat}|${look.scarf}|${look.goggles}|${team}|${lane ?? ''}`;
/** A rider: the board along z (the way they travel is -z), the body standing on it. */
export function buildRider(look: RiderLook, team: string, lane?: number): RiderModel {
  const root = new THREE.Group();
  const teamHex = hex(team);
  const board = boardOf(teamHex, look.board);
  const made = build(look.kind, hex(jacketHex(look, team)), teamHex);
  made.g.position.y = 0.04;
  root.add(board, made.g);
  return { root, body: made.g, board, arms: made.arms, scarf: made.scarf, made: lookKey(look, team, lane) };
}
