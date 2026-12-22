// Nutcracker Knockout's ring, in 3D (three.js, loaded only when this game is on a screen). Two wind-up
// toy robots built from simple shapes with flat toon shading and dark outlines, to sit beside the
// game's sticker art. Everything they do is read from the room's view each frame (a punch from its
// start and landing times, a guard, a flinch): the scene decides nothing. A part the view says is
// lost is knocked off and flies; the head goes last and furthest.
import { followThrough, heavyPose, smooth, keySpeed, reachAt, SHOULDER_PER_REACH, windUp, shownMark } from './fx';
import { buildArena } from './arena3d';
import * as THREE from 'three';
import { addTown } from '../winterTown';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import type { GLTF } from 'three/examples/jsm/loaders/GLTFLoader.js';
import type { Part } from '../../core/minigames/robots/robots';
import type { RobotFighterView, RobotView } from '../../core/minigames/robots/view';

import { at, ball, box, cyl, ease, GLOVE, GOLD, INK, piece, SNOW, STEEL, barrel } from '../toon3d';
import { inkHull, SHADES, SOFT, toonModel } from '../toonModel';
import { COAT_MATERIAL, DRUM_MAJOR_URL, NUTCRACKER_URL, robotNodes, SOFT_MATERIALS, inkless } from './nodes';

interface Arm { shoulder: THREE.Object3D; elbow: THREE.Object3D; glove: THREE.Object3D }
interface Robot {
  root: THREE.Object3D;     // stands on the floor, faces +x
  body: THREE.Object3D;     // everything above the hips (leans, flinches)
  head: THREE.Object3D;
  arms: { L: Arm; R: Arm };
  key: THREE.Object3D;
  parts: Record<Part, THREE.Object3D>;
  /** What the view last said was lost (to see a part go). */
  gone: Set<Part>;
  /** Each part's own resting turn (a loose part rattles around it). */
  rest: Map<Part, THREE.Euler>;
  /** Smoothed poses. */
  lean: number; guardAmt: number; reach: { L: number; R: number };
  /** The key's turn so far (it races while a haymaker is wound), the body's twist, the winding glove's swell. */
  keyTurn: number; twist: number; swell: number;
}

/** One robot, about 1.9 units tall, in its duelist's colour. Built facing +x. */
function buildRobot(color: number): Robot {
  const root = new THREE.Group();
  // legs and hips stay put; the rest leans from the hips
  // (rounded like the Mecha Santas: turned wooden legs, a drum of a chest, a round head; the same clockwork joints)
  for (const z of [-0.17, 0.17]) {
    root.add(at(barrel(0.13, 0.44, INK, 0.3, 14), 0, 0.3, z));
    root.add(at(ball(0.085, GOLD), 0, 0.5, z));                                           // hip pin
    root.add(at(box(0.34, 0.12, 0.28, INK), 0.05, 0.06, z), at(box(0.12, 0.1, 0.3, STEEL), 0.2, 0.055, z));   // boot, steel toe
  }
  const body = at(new THREE.Group(), 0, 0.52, 0);
  root.add(body);
  const round = (o: THREE.Object3D) => { o.scale.set(0.78, 1, 1); return o; };            // (a barrel, deeper across the shoulders than front to back)
  body.add(at(round(cyl(0.3, 0.34, 0.2, STEEL, 22)), 0, 0.08, 0));                        // hips
  body.add(at(round(barrel(0.4, 0.64, color, 0.24)), 0, 0.5, 0));                         // chest
  body.add(at(round(cyl(0.385, 0.385, 0.09, GOLD, 24)), 0, 0.2, 0));                      // belt
  body.add(at(round(cyl(0.345, 0.345, 0.06, GOLD, 24)), 0, 0.8, 0));                      // collar
  const chestDoor = at(box(0.06, 0.34, 0.4, GOLD), 0.27, 0.52, 0);
  chestDoor.add(at(ball(0.035, INK), 0.04, 0, 0.13));
  body.add(chestDoor);
  // the wind-up key in its back
  const key = at(new THREE.Group(), -0.27, 0.55, 0);
  key.add(at(cyl(0.035, 0.035, 0.22, STEEL, 10), -0.1, 0, 0).rotateZ(Math.PI / 2));
  const bow = piece(new THREE.TorusGeometry(0.12, 0.04, 10, 20), GOLD, 0.02);
  bow.rotation.y = Math.PI / 2;
  key.add(at(bow, -0.26, 0, 0));
  body.add(key);
  // neck spring, head, hat
  body.add(at(cyl(0.09, 0.11, 0.12, STEEL, 12), 0, 0.87, 0));
  const head = at(new THREE.Group(), 0, 0.93, 0);
  head.add(at(barrel(0.25, 0.42, 0xffe3c2, 0.26), 0, 0.2, 0));
  for (const z of [-0.235, 0.235]) head.add(at(cyl(0.06, 0.06, 0.05, GOLD, 12), 0, 0.2, z).rotateX(Math.PI / 2));   // a bolt in each ear
  // the face of a painted nutcracker: big eyes under heavy brows, rosy cheeks, a round nose, a handlebar
  // moustache over a row of teeth, a white beard, white hair at the back
  const blob = (r: number, c: number, sx: number, sy: number, sz: number) => { const o = piece(new THREE.SphereGeometry(r, 18, 12), c, 0.02); o.scale.set(sx, sy, sz); return o; };
  const lamp = (r: number, c: number) => new THREE.Mesh(new THREE.SphereGeometry(r, 12, 8), new THREE.MeshBasicMaterial({ color: c }));
  head.add(at(blob(0.13, 0xffffff, 0.75, 1, 1.25), 0.15, -0.02, 0));                      // beard
  head.add(at(box(0.07, 0.085, 0.24, 0xffffff), 0.215, 0.075, 0));                        // teeth
  for (const z of [-0.06, 0, 0.06]) head.add(at(new THREE.Mesh(new THREE.BoxGeometry(0.008, 0.075, 0.012), new THREE.MeshBasicMaterial({ color: INK })), 0.252, 0.075, z));   // (thin lines: no outline)
  head.add(at(blob(0.055, 0xf2a98c, 1, 1, 1), 0.27, 0.2, 0));                             // nose
  for (const z of [-1, 1]) {
    head.add(at(blob(0.075, 0xffffff, 0.55, 1.1, 0.95), 0.205, 0.285, z * 0.1));          // eye
    head.add(at(lamp(0.04, INK), 0.24, 0.28, z * 0.095));
    head.add(at(lamp(0.014, 0xffffff), 0.27, 0.297, z * 0.085));                          // a glint
    head.add(at(new THREE.Mesh(new THREE.BoxGeometry(0.03, 0.026, 0.13), new THREE.MeshBasicMaterial({ color: INK })), 0.232, 0.372, z * 0.1).rotateX(z < 0 ? 0.38 : -0.38));   // a fine furrowed brow
    head.add(at(blob(0.045, 0xff9aa8, 0.35, 0.8, 1), 0.2, 0.225, z * 0.2));            // cheek
    // a handlebar moustache: full under the nose, sweeping out round the cheek, thinning to a tip that curls up
    for (let k = 0; k <= 7; k++) {
      const t = k / 7;
      const tuft = new THREE.Mesh(new THREE.SphereGeometry(0.046 * (1 - 0.72 * t), 12, 8), new THREE.MeshBasicMaterial({ color: INK }));
      head.add(at(tuft, 0.268 - 0.05 * t * t, 0.142 - 0.032 * Math.sin(Math.PI * t) + 0.085 * t * t * t, z * (0.028 + 0.2 * t)));
    }
    head.add(at(blob(0.1, 0xffffff, 1, 1.2, 0.7), -0.14, 0.12, z * 0.17));                // hair
  }
  const hat = at(new THREE.Group(), 0, 0.4, 0);
  hat.add(at(cyl(0.2, 0.22, 0.34, color), 0, 0.17, 0));
  hat.add(at(cyl(0.225, 0.225, 0.07, GOLD), 0, 0.05, 0));
  hat.add(at(cyl(0.26, 0.26, 0.04, INK), 0.05, 0.01, 0));
  hat.add(at(ball(0.07, GOLD), 0, 0.38, 0));
  head.add(hat);
  body.add(head);
  // arms: a shoulder that swings, an elbow that straightens, a big glove
  const arm = (z: number): { arm: Arm; plate: THREE.Object3D } => {
    const shoulder = at(new THREE.Group(), 0, 0.72, z);
    shoulder.add(at(cyl(0.075, 0.075, 0.3, STEEL, 10), 0, -0.15, 0));
    const elbow = at(new THREE.Group(), 0, -0.3, 0);
    elbow.add(at(cyl(0.065, 0.065, 0.26, STEEL, 10), 0, -0.13, 0));
    const glove = at(ball(0.17, GLOVE), 0, -0.34, 0);
    elbow.add(glove);
    elbow.add(at(cyl(0.12, 0.12, 0.08, 0xffffff, 14), 0, -0.2, 0));
    shoulder.add(elbow);
    body.add(shoulder);
    const plate = at(ball(0.16, GOLD), 0, 0.76, z + Math.sign(z) * 0.03);
    plate.scale.set(1, 0.7, 1);
    body.add(plate);
    return { arm: { shoulder, elbow, glove }, plate };
  };
  const L = arm(-0.45), R = arm(0.45);
  const parts: Record<Part, THREE.Object3D> = { hat, left_shoulder: L.plate, right_shoulder: R.plate, chest_door: chestDoor, key, head };
  const rest = new Map(Object.entries(parts).map(([k, o]) => [k as Part, o.rotation.clone()]));
  return { root, body, head, key, arms: { L: L.arm, R: R.arm }, parts, rest, gone: new Set(), lean: 0, guardAmt: 0, reach: { L: 0, R: 0 }, keyTurn: 0, twist: 0, swell: 1 };
}

/** The modelled fighter (a .glb made in Blender: tools/art/knockout), loaded once for both robots. */
const fightersByUrl = new Map<string, Promise<GLTF>>();
const MODEL_INK = inkHull(0.014, INK);

/** One robot from the modelled fighter: a copy of the model, its own materials in the house look (the coat in `color`,
 *  marked to be recoloured like the shapes' coat), an ink outline; null if the model lacks a pivot the scene turns. */
function modelledRobot(gltf: GLTF, color: number): Robot | null {
  const scene = gltf.scene.clone(true);
  const n = robotNodes((name) => scene.getObjectByName(name));
  if (!n) return null;
  const meshes = toonModel(scene, (name, own) => new THREE.MeshToonMaterial({
    name, color: name === COAT_MATERIAL ? new THREE.Color(color) : own, gradientMap: SOFT_MATERIALS.has(name) ? SOFT : SHADES,
  }), MODEL_INK, (mesh) => {
    const names: string[] = [];
    for (let o: THREE.Object3D | null = mesh; o; o = o.parent) names.push(o.name);
    return inkless(names, (Array.isArray(mesh.material) ? mesh.material[0] : mesh.material).name);
  });
  for (const m of meshes) if ((m.material as THREE.Material).name === COAT_MATERIAL) m.userData.coat = true;
  const parts = n.parts;
  const rest = new Map(Object.entries(parts).map(([k, o]) => [k as Part, o.rotation.clone()]));
  return { root: n.root, body: n.body, head: n.head, key: n.key, arms: n.arms, parts, rest, gone: new Set(), lean: 0, guardAmt: 0, reach: { L: 0, R: 0 }, keyTurn: 0, twist: 0, swell: 1 };
}

interface Loose { obj: THREE.Object3D; v: THREE.Vector3; spin: THREE.Vector3; born: number; rest: boolean }
interface Spark { obj: THREE.Object3D; born: number; life: number; v: THREE.Vector3 }

export interface RobotScene {
  /** Draw the fight as the room's view has it at `now` (the room's clock). `colors`: fighter 0's and 1's. */
  frame(view: RobotView, now: number, colors: [string, string]): void;
  resize(): void;
  dispose(): void;
}

export function createRobotScene(canvas: HTMLCanvasElement): RobotScene {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(32, 16 / 9, 0.1, 60);
  const CAM = new THREE.Vector3(0, 1.6, 5.9), LOOK = new THREE.Vector3(0, 1.08, 0);

  scene.add(new THREE.HemisphereLight(0xffffff, 0xb9c8dc, 1.5));
  const sun = new THREE.DirectionalLight(0xfff1d8, 2);
  sun.position.set(2.5, 6, 4);
  sun.castShadow = true;
  sun.shadow.intensity = .62;
  sun.shadow.mapSize.set(1024, 1024);
  Object.assign(sun.shadow.camera, { left: -4, right: 4, top: 4, bottom: -2, near: 1, far: 16 });
  scene.add(sun);

  // the ring: a round snowy stage with a gold rim, candy-cane posts, a rope
  const stage = cyl(3.1, 3.3, 0.36, SNOW, 48);
  stage.position.y = -0.18;
  stage.children.forEach((m) => { (m as THREE.Mesh).receiveShadow = true; (m as THREE.Mesh).castShadow = false; });
  scene.add(stage, at(cyl(3.32, 3.32, 0.12, GOLD, 48), 0, -0.36, 0));
  // Painted rings sit flush on the snowy platform and take the fighters' shadows.
  for (const [radius, width, color] of [[2.49, .045, 0xc78f4c], [2.4, .018, 0xc78f4c], [.86, .04, 0xbacde2]]) {
    const stripe = new THREE.Mesh(new THREE.RingGeometry(radius, radius + width, 96), new THREE.MeshStandardMaterial({ color }));
    stripe.rotation.x = -Math.PI / 2;
    stripe.receiveShadow = true;
    scene.add(at(stripe, 0, .003, 0));
  }
  for (let i = 0; i < 6; i++) {
    const a = (i / 6) * Math.PI * 2 + Math.PI / 6, x = Math.cos(a) * 2.85, z = Math.sin(a) * 2.85;
    if (z > 1.2) continue;                                                              // none between the camera and the fight
    const post = new THREE.Group();
    for (let k = 0; k < 6; k++) post.add(at(cyl(0.07, 0.07, 0.17, k % 2 ? 0xffffff : GLOVE, 12), 0, 0.085 + k * 0.17, 0));
    post.add(at(ball(0.11, GOLD), 0, 1.1, 0));
    scene.add(at(post, x, 0, z));
  }
  const rope = piece(new THREE.TorusGeometry(2.85, 0.03, 8, 64, Math.PI * 1.34), 0xffffff, 0.012);
  rope.rotation.set(Math.PI / 2, 0, Math.PI * 0.83);
  scene.add(at(rope, 0, 0.8, 0));

  const arena = buildArena(scene);
  let cheer = 0;                                    // how excited the crowd is (a blow lifts it, it settles again)

  const robots: [Robot, Robot] = [buildRobot(0xff3366), buildRobot(0x18b88a)];
  const GAP = 0.8;                                                                      // apart at rest; a punch steps in (LUNGE) to reach the other's chin
  const LUNGE = 0.42;
  /** Each robot is turned a little to the camera, so the faces show (a pure side view hides them). */
  const TURN = 0.28;
  /** Where each robot stands (along the ring) and which way it faces: eased, so a change of sides is a walk round. */
  const stand = [{ x: -GAP, turn: -TURN, from: -GAP, to: -GAP, at: 0 }, { x: GAP, turn: Math.PI + TURN, from: GAP, to: GAP, at: 0 }];
  /** A change of sides: a beat first (the one on the floor gets up), then this long walking round. */
  const SWAP_WAIT = 700, SWAP_MS = 1700;
  robots.forEach((r, i) => { r.root.position.x = stand[i].x; r.root.rotation.y = stand[i].turn; });
  scene.add(robots[0].root, robots[1].root);
  let tinted: [string, string] = ['', ''];
  let disposed = false;
  addTown(scene, 0, () => disposed);
  // the modelled fighters take the shapes' places once the model is in (until then, or if it cannot be had, the shapes fight)
  ([0, 1] as const).forEach(i => {
    const url = i === 0 ? NUTCRACKER_URL : DRUM_MAJOR_URL;
    if (!fightersByUrl.has(url)) fightersByUrl.set(url, new GLTFLoader().loadAsync(url));
    fightersByUrl.get(url)!.then(model => {
      if (disposed) return;
      const old = robots[i], next = modelledRobot(model, i === 0 ? 0xff3366 : 0x18b88a);
      if (!next) return;
      // carry on where the shapes were: the same place, pose and losses
      next.root.position.copy(old.root.position); next.root.rotation.copy(old.root.rotation);
      Object.assign(next, { lean: old.lean, guardAmt: old.guardAmt, reach: { ...old.reach }, keyTurn: old.keyTurn, twist: old.twist, swell: old.swell, gone: new Set(old.gone) });
      for (const [part, obj] of Object.entries(next.parts) as [Part, THREE.Object3D][]) obj.visible = !next.gone.has(part);
      scene.remove(old.root);
      scene.add(next.root);
      robots[i] = next;
      tinted[i] = '';
    }).catch(() => fightersByUrl.delete(url));
  });

  const loose: Loose[] = [];
  const sparks: Spark[] = [];
  const starGeo = new THREE.OctahedronGeometry(0.09);
  let seenEvent = -1, last = performance.now(), shake = 0, primed = false, lastRound = -1;
  /** The knockout: for a moment everything that flies is slowed, and the camera goes with the head. */
  let slowUntil = 0, flyingHead: THREE.Object3D | null = null;
  const look = LOOK.clone();

  /** Colour a robot's coat and hat (the first build uses placeholders). */
  function tint(r: Robot, hex: string) {
    const c = new THREE.Color(hex);
    r.root.traverse((o) => {
      const m = (o as THREE.Mesh).material as THREE.MeshToonMaterial | undefined;
      if (m && (m as THREE.Material).type === 'MeshToonMaterial' && o.userData.coat) m.color.copy(c);
    });
  }
  // mark the coat-coloured pieces once (chest and hat body: the two placeholders above)
  for (const r of robots) {
    const want = r === robots[0] ? 0xff3366 : 0x18b88a;
    r.root.traverse((o) => { const m = (o as THREE.Mesh).material as THREE.MeshToonMaterial | undefined; if (m?.color && m.type === 'MeshToonMaterial' && m.color.getHex() === want) o.userData.coat = true; });
  }

  /** Knock a part off: the piece on the robot hides, a copy flies away from the punch. */
  function fling(r: Robot, part: Part, side: 0 | 1) {
    const src = r.parts[part];
    const copy = src.clone(true);
    src.updateWorldMatrix(true, false);
    src.matrixWorld.decompose(copy.position, copy.quaternion, copy.scale);
    src.visible = false;
    scene.add(copy);
    const away = side === 0 ? -1 : 1, big = part === 'head';
    loose.push({
      obj: copy, born: performance.now(), rest: false,
      v: new THREE.Vector3(away * (big ? 2.6 : 1.6 + Math.random()), big ? 6.2 : 3 + Math.random() * 1.5, (Math.random() - 0.3) * (big ? 1.2 : 2.4)),
      spin: new THREE.Vector3(Math.random() * 8 - 4, Math.random() * 8 - 4, (big ? 9 : 6) * -away),
    });
    if (big) { shake = 0.5; slowUntil = performance.now() + 1300; flyingHead = copy; }
  }

  function burst(x: number, y: number, color: number, n: number, speed: number) {
    for (let i = 0; i < n; i++) {
      const s = new THREE.Mesh(starGeo, new THREE.MeshBasicMaterial({ color, transparent: true }));
      s.position.set(x, y, 0.35);
      const a = Math.random() * Math.PI * 2;
      scene.add(s);
      sparks.push({ obj: s, born: performance.now(), life: 420 + Math.random() * 260, v: new THREE.Vector3(Math.cos(a) * speed, Math.sin(a) * speed + 1, (Math.random() - 0.5) * speed) });
    }
  }

  /** How far a punching arm is thrown (0 at rest, negative drawn back, 1 at full reach). A jab is the
   *  left arm, quick and short on the draw; a haymaker is the right, drawn far back for a long time. */
  function reachOf(f: RobotFighterView, hand: 'L' | 'R', now: number): number {
    const p = f.punch;
    if (!p || (p.kind === 'heavy' ? 'R' : 'L') !== hand) return 0;
    return reachAt(p, now);
  }

  const lastHeavy = new WeakMap<Robot, number>();
  function pose(r: Robot, f: RobotFighterView, i: 0 | 1, side: 0 | 1, now: number, dt: number, t: number, stage: RobotView['stage'], won: boolean) {
    const busy = f.busy && f.busyUntil > now ? f.busy : undefined;
    const down = f.health <= 0;
    const dodging = !!f.dodge && now < f.dodge.until;
    // a haymaker being wound up: the whole toy shows it (it is the only warning the other player gets): it rocks back
    // and turns its shoulder away, the elbow draws back and the glove pauses, the glove swells, the key in its back races
    const { wind, thrown } = windUp(f.punch, now);
    const heavy = f.punch?.kind === 'heavy' ? f.punch : undefined;
    if (heavy) lastHeavy.set(r, heavy.lands);
    if (stage !== 'fighting' || down || f.guard || dodging || (f.punch && !heavy) || busy === 'flinch') lastHeavy.delete(r);
    const sinceImpact = now - (lastHeavy.get(r) ?? -Infinity);
    const u = heavy ? Math.max(0, Math.min(1, (now-heavy.at)/(heavy.lands-heavy.at))) : 0;
    const { coil, arm, drive } = heavyPose(u);
    // Visual follow-through uses the last scheduled impact, even when the next
    // room snapshot has already cleared the punch. The room controls recovery.
    const follow = heavy ? 0 : followThrough(sinceImpact, busy === 'whiff');
    const extension = heavy ? drive : follow;
    const sm = wind * wind * (3 - 2 * wind);                                  // (eased at both ends: nothing starts or stops with a jerk)
    r.twist = ease(r.twist, f.punch?.kind === 'heavy' ? (-.48*coil + .67*smooth((u-.68)/.30)) : 0, dt, thrown ? 18 : 16);
    r.body.rotation.y = r.twist;
    r.swell = ease(r.swell, f.punch?.kind === 'heavy' ? 1 + 0.34 * sm : 1 + .34 * follow, dt, 14);
    r.arms.R.glove.scale.setScalar(r.swell);
    r.keyTurn += dt * keySpeed(wind, down);
    // lean: back when hit, right back for a dodge, forward into a punch and stumbling after a miss, flat when the head is gone
    const wantLean = down ? -1.15 : dodging ? -0.62 : busy === 'flinch' ? -0.38 : busy === 'whiff' ? 0.5 : busy === 'guard_break' ? 0.3
      : f.punch ? (f.punch.kind === 'heavy' ? (-.27*coil + .64*smooth((u-.66)/.34)) : 0.16) : f.guard ? -0.08 : 0;
    r.lean = ease(r.lean, wantLean, dt, busy === 'flinch' || dodging ? 26 : 12);
    r.body.rotation.z = -r.lean;
    r.body.position.y = 0.52 + (down ? -0.02 : Math.sin(t * 3.2 + i * 1.7) * 0.018);
    const step = Math.max(extension * (LUNGE + .18), (heavy || follow ? r.reach.L : Math.max(r.reach.L, r.reach.R)) * LUNGE, 0) - Math.max(0, -r.lean) * 0.3;        // in with a punch, back when hit
    // its side of the ring this round (they change over between rounds: it walks across, round the other one)
    const st = stand[i];
    const want = side === 0 ? -GAP : GAP, facing = side === 0 ? -TURN : Math.PI + TURN, ms = t * 1000;
    if (!primed) { st.x = st.from = st.to = want; st.turn = facing; }             // a screen opened mid-match: already in place
    else if (st.to !== want) { st.from = st.x; st.to = want; st.at = ms + SWAP_WAIT; }
    const k = st.to === st.from ? 1 : Math.max(0, Math.min(1, (ms - st.at) / SWAP_MS)), go = k * k * (3 - 2 * k);
    st.x = st.from + (st.to - st.from) * go;
    if (k >= 1) st.from = st.to;
    const walking = k > 0 && k < 1;
    if (k > 0.1) st.turn = ease(st.turn, facing, dt, 4);
    r.root.position.x = st.x + (side === 0 ? 1 : -1) * step;
    r.root.position.z = (i === 0 ? 0.75 : -0.75) * Math.max(0, 1 - (st.x / GAP) * (st.x / GAP));
    r.root.position.y = walking ? Math.abs(Math.sin(t * 9 + i)) * 0.07 : 0;       // a waddle: it has no knees
    r.root.rotation.z = walking ? Math.sin(t * 9 + i) * 0.07 : 0;
    r.root.rotation.y = st.turn;
    // a part that has been knocked loose rattles on the robot until the next blow takes it
    for (const [part, obj] of Object.entries(r.parts) as [Part, THREE.Object3D][]) {
      const base = r.rest.get(part)!;
      const rattle = f.loose === part ? 1 : 0;
      if (part === 'key') { obj.rotation.set(r.keyTurn, base.y, base.z + rattle * Math.sin(t * 31) * 0.22); continue; }
      obj.rotation.set(base.x + rattle * Math.sin(t * 27 + 1) * 0.12, base.y + rattle * Math.sin(t * 19) * 0.1, base.z + rattle * Math.sin(t * 33) * 0.16);
    }
    r.guardAmt = ease(r.guardAmt, f.guard ? 1 : 0, dt, 22);
    const cheer = won && (stage === 'ko' || stage === 'done') ? 1 : 0;
    for (const hand of ['L', 'R'] as const) {
      const a = r.arms[hand];
      const target = reachOf(f, hand, now);
      // snap out on the way in, ease back afterwards
      r.reach[hand] = target > r.reach[hand] ? ease(r.reach[hand], target, dt, 40) : ease(r.reach[hand], target, dt, f.punch ? 30 : 9);
      if (hand === 'R' && f.punch?.kind === 'heavy' && !thrown) r.reach[hand] = target;      // (wound by the clock: no lag behind the turn)
      const reach = r.reach[hand];
      const drop = busy === 'guard_break' || down || (busy === 'whiff' && !f.punch) ? 1 : 0;
      // shoulder swings forward (towards +x is a rotation about z); the elbow straightens as the punch goes out
      const rear = hand === 'R';
      const atRest = 1 - Math.min(1, Math.abs(reach));
      const ready = 0.55 - (rear ? .68 : .22) * atRest;                                                               // fists up, the fighting stance
      let sh = ready + reach * SHOULDER_PER_REACH, el = 1.55 - (rear ? .54 : .16) * atRest - Math.max(0, reach) * 1.5 + Math.max(0, -reach) * 0.5;
      sh = sh * (1 - r.guardAmt) + (rear ? 1.52 : 1.67) * r.guardAmt;
      el = el * (1 - r.guardAmt) + (rear ? 2.18 : 2.04) * r.guardAmt;
      sh = sh * (1 - drop) + 0.05 * drop; el = el * (1 - drop) + 0.15 * drop;
      if (rear && heavy) {
        sh = -.13 - 1.95*arm + 4.05*drive;
        el = 1.01 + .43*arm - 1.39*drive + .73*Math.sin(Math.PI*drive);
        r.reach.R = drive;
      }
      if (rear && follow > 0) {
        sh = sh*(1-follow) + 1.97*follow;
        el = el*(1-follow) + .05*follow;
        r.reach.R = 0;
      }
      if (cheer) { sh = 2.9 + Math.sin(t * 8 + (hand === 'L' ? 0 : 1.6)) * 0.12; el = 0.3; }
      a.shoulder.rotation.z = sh;
      a.elbow.rotation.z = el;
      // gloves come together in front of the face for a guard; thrown wide open for a win (clear of the face)
      a.shoulder.rotation.x = (hand === 'L' ? 1 : -1) * (cheer ? -0.75 : 0.12 + r.guardAmt * 0.28);
    }
  }

  function frame(view: RobotView, now: number, colors: [string, string]) {
    const stamp = performance.now(), dt = Math.min(0.05, (stamp - last) / 1000), t = stamp / 1000;
    last = stamp;
    if (colors[0] !== tinted[0] || colors[1] !== tinted[1]) { tint(robots[0], colors[0]); tint(robots[1], colors[1]); tinted = [colors[0], colors[1]]; }
    // a new round: everything back on, the floor swept
    if (view.round !== lastRound && view.stage === 'intro') {
      for (const r of robots) { r.gone.clear(); for (const p of Object.values(r.parts)) p.visible = true; }
      for (const l of loose.splice(0)) scene.remove(l.obj);
    }
    lastRound = view.stage === 'intro' ? view.round : lastRound;
    ([0, 1] as const).forEach((i) => {
      const r = robots[i], f = view.fighters[i];
      for (const part of f.lost) {
        if (r.gone.has(part)) continue;
        r.gone.add(part);
        if (primed) fling(r, part, i === view.left ? 0 : 1); else r.parts[part].visible = false;               // already gone when this screen opened: just not there
      }
      const won = !!view.last && view.last.winner === view.order[i];
      pose(r, f, i, i === view.left ? 0 : 1, now, dt, t, view.stage, won);
    });
    // what just happened: stars for a hit, a ring of sparks off a block
    const newest = view.events.length ? view.events[view.events.length - 1].n : seenEvent;
    seenEvent = shownMark(seenEvent, newest);
    if (primed) for (const e of view.events) {
      if (e.n <= seenEvent) continue;
      const hitSeat = e.by === 0 ? 1 : 0, hitSide = hitSeat === view.left ? 0 : 1, x = (hitSide === 0 ? -1 : 1) * (GAP - 0.42);
      if (e.kind === 'hit' || e.kind === 'counter' || e.kind === 'smash') cheer = Math.max(cheer, e.kind === 'hit' ? 0.7 : 1);
      if (e.kind === 'hit') { burst(x, 1.88, 0xffe27a, 7, 3); shake = Math.max(shake, 0.12); }
      else if (e.kind === 'counter') { burst(x, 1.75, 0xff5a4a, 16, 4.2); shake = Math.max(shake, 0.25); }
      else if (e.kind === 'blocked') burst(x * 0.5, 1.6, 0xc9d2de, 6, 2);
      else if (e.kind === 'smash') { burst(x * 0.6, 1.6, 0xffffff, 14, 3.6); burst(x, 1.7, 0xffe27a, 6, 2.6); shake = Math.max(shake, 0.22); }
      else if (e.kind === 'dodged') burst(x * 1.5, 1.5, 0xdfe8f2, 5, 1.6);
      else if (e.kind === 'guard_break') burst((e.by === view.left ? -1 : 1) * GAP * 0.8, 1.5, 0xffffff, 8, 2.4);
    }
    seenEvent = Math.max(seenEvent, newest);
    primed = true;

    const slow = stamp < slowUntil;
    const pdt = dt * (slow ? 0.28 : 1);                                                   // the knockout, slowed
    for (let k = loose.length - 1; k >= 0; k--) {
      const l = loose[k];
      if (!l.rest) {
        l.v.y -= 13 * pdt;
        l.obj.position.addScaledVector(l.v, pdt);
        l.obj.rotation.x += l.spin.x * pdt; l.obj.rotation.y += l.spin.y * pdt; l.obj.rotation.z += l.spin.z * pdt;
        const floor = Math.hypot(l.obj.position.x, l.obj.position.z) < 3.1 ? 0.14 : -2.5;
        if (l.obj.position.y < floor && l.v.y < 0) {
          l.obj.position.y = floor;
          if (Math.abs(l.v.y) < 1.4) l.rest = true;
          l.v.y *= -0.42; l.v.x *= 0.6; l.v.z *= 0.6; l.spin.multiplyScalar(0.5);
        }
      }
      if (stamp - l.born > 14000) { scene.remove(l.obj); loose.splice(k, 1); }
    }
    for (let k = sparks.length - 1; k >= 0; k--) {
      const s = sparks[k], age = (stamp - s.born) / s.life;
      if (age >= 1) { scene.remove(s.obj); sparks.splice(k, 1); continue; }
      s.v.y -= 6 * pdt;
      s.obj.position.addScaledVector(s.v, pdt);
      s.obj.rotation.x += dt * 9; s.obj.rotation.y += dt * 7;
      s.obj.scale.setScalar(1 - age * 0.6);
      ((s.obj as THREE.Mesh).material as THREE.MeshBasicMaterial).opacity = 1 - age * age;
    }
    shake = Math.max(0, shake - dt * 1.4);
    if (view.stage === 'ko' || view.stage === 'done') cheer = 1;          // a knockout: they are all on their feet
    arena.tick(t, dt, cheer);
    cheer = Math.max(0, cheer - dt * 0.9);
    camera.position.set(CAM.x + Math.sin(t * 0.35) * 0.18 + (Math.random() - 0.5) * shake * 0.35, CAM.y + (Math.random() - 0.5) * shake * 0.35, CAM.z);
    // the camera goes part of the way with the flying head, then comes back to the ring
    const want = slow && flyingHead ? LOOK.clone().lerp(flyingHead.position, 0.55) : LOOK;
    look.lerp(want, Math.min(1, dt * (slow ? 5 : 2.5)));
    if (!slow) flyingHead = null;
    camera.lookAt(look);
    renderer.render(scene, camera);
  }

  function resize() {
    const w = canvas.clientWidth || 1, h = canvas.clientHeight || 1;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    // a tall screen (the console in a narrow window): step back so both robots stay in the picture
    camera.fov = camera.aspect < 1.5 ? 32 * Math.min(2.2, 1.5 / camera.aspect) : 32;
    camera.updateProjectionMatrix();
  }
  resize();

  return {
    frame, resize,
    dispose() {
      disposed = true;
      scene.traverse((o) => {
        const m = o as THREE.Mesh;
        m.geometry?.dispose?.();
        const mat = m.material as THREE.Material | THREE.Material[] | undefined;
        (Array.isArray(mat) ? mat : mat ? [mat] : []).forEach((x) => x.dispose());
      });
      renderer.dispose();
    },
  };
}
