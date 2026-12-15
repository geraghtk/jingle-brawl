// North Pole Snowboard Cross in 3D (three.js, loaded only when the game starts, never by a phone): the hill as a
// ribbon of snow built from the course (its turns, banks, rollers and jumps are in the shape), blue lines at its
// edges, gates on the turns, quiet pines in the haze, and the riders: two, three or four. The picture is drawn from
// the room's view, carried on to "now" with the room's own engine (engines/slope.ts), so it moves between presses.
// The picture splits by pack (fx.ts `packsFor`): riders near each other along the hill share a panel and a chase
// camera, so one picture while the field is together, the leaders and the chasers side by side when it breaks up,
// and a panel a rider only when every one of them is strung out. A pack its camera cannot hold from edge to edge
// is drawn a panel a rider until it can. A new heat (another course, other riders) is a clean start: the seats,
// the cameras and the cuts in the snow begin again.
import * as THREE from 'three';
import { finishBoard, finishRows } from './scoreboard';
import { jumpRoom, SnowTrack, snowAngles, Suspension } from './ride';
import { alpineFurniture, raceNet } from './alpine';
import { advance, inAir, leader, riderAt } from '../../core/minigames/engines/slope';
import type { Rider } from '../../core/minigames/engines/slope';
import { courseOf, featureHeight, hillAt, lineOf } from '../../core/minigames/snowcross/course';
import type { Course } from '../../core/minigames/snowcross/course';
import type { SnowcrossView } from '../../core/minigames/snowcross/view';
import { at, cyl, disposeScene, ease } from '../toon3d';
import { aimShift, chaseRoom, drawnPanes, FIT_IN, fitBack, heirOf, holdsAll, PACK_REACH, packsFor, packsKey, panelsFor, panesKey, spreadOf } from './fx';
import type { PackPane } from './fx';
import { buildRider, lookKey, modelledRider } from './riders';
import type { RiderModel } from './riders';

/** Where a rider's head is in the picture, as fractions of it from the top left (for a name tag drawn over the canvas). */
export interface RiderTag { x: number; y: number; show: boolean }
export interface SnowcrossFrame { split: boolean; panes: PackPane[]; at: Rider[]; tags: RiderTag[] }
export interface SnowcrossScene {
  /** Draw the race as the room's view has it at `now`. `colors` is each lane's side colour (the jacket and the
   *  board); `away` marks a lane whose rider is not on the hill (they did not start) and is not drawn. Says whether
   *  the picture is split, the panels it was drawn into, with the riders in each (`panes`: the stage draws their edges from this list), where each rider is on the hill, and where each is in the picture. */
  frame(view: SnowcrossView, now: number, colors: readonly string[], away?: readonly boolean[], lanes?: readonly number[], names?: readonly string[]): SnowcrossFrame;
  resize(): void;
  dispose(): void;
}

const STEP = 2;                 // metres between rows of the ribbon
const SIDE = 7;                 // soft snow drawn past each edge
const HAZE = 0xb9c6e6;          // what the far hill fades into (the stage's sky at the horizon: snowcross.css)
const BANK_TILT = 0.2;
/** How far out each side the snow is drawn: past the mountains. */
const VALLEY = 340;
/** Riders are drawn bigger than life, as toys are, so they read from across a room. */
const RIDER_SCALE = 1.5;
/** How much further back than its usual place a pack's camera may stand to keep its riders in the picture, in metres. */
const FIT_ROOM = 26;
/** The whole picture stands back only when a rider is this near its edge (a panel: `FIT_IN`). */
const FIT_WHOLE = 0.85;

interface Hill {
  course: Course;
  board: ReturnType<typeof finishBoard>;
  line: ReturnType<typeof lineOf>;
  group: THREE.Group;
  /** Where (s, x) is on the hill, and the way the hill runs there. */
  put(s: number, x: number, out: THREE.Vector3): number;
}

function buildHill(course: Course): Hill {
  const line = lineOf(course, STEP);
  const group = new THREE.Group();
  const row = (s: number) => {
    // (before the start the line is carried straight back up the hill, so a camera can stand behind the gate)
    const f = Math.min(line.length - 1.001, s / STEP), i = Math.max(0, Math.floor(f)), t = f - i, a = line[i], b = line[i + 1];
    return { px: a.px + (b.px - a.px) * t, pz: a.pz + (b.pz - a.pz) * t, dir: a.dir + (b.dir - a.dir) * t, drop: a.drop + (b.drop - a.drop) * t };
  };
  const height = (s: number, x: number) => {
    const h = hillAt(course, Math.min(Math.max(0, s), course.length - 0.01));
    const inside = Math.min(1, Math.max(0, (course.half + SIDE - Math.abs(x)) / SIDE));          // the built snow fades out past the edge
    const soft = Math.max(0, Math.abs(x) - course.half) * 0.12;                                  // and the soft snow rises a little
    // (a bank tilts the course and its verges, not the valley beyond)
    const bx = Math.max(-(course.half + SIDE), Math.min(course.half + SIDE, x));
    return (s <= course.length ? featureHeight(course, s) * inside : 0) - Math.sign(h.curve) * bx * h.bank * BANK_TILT + soft;
  };
  const put = (s: number, x: number, out: THREE.Vector3) => {
    const r = row(s);
    out.set(r.px + Math.cos(r.dir) * x, -r.drop + height(s, x), r.pz + Math.sin(r.dir) * x);
    return r.dir;
  };

  // the snow: a ribbon, rows down the hill, columns across it
  // the land round the course, as one surface over the map: its height at any spot is taken from every part of the
  // course at once (nearer parts count for more), a little below the course beside it and rising away from it. So a
  // bend can never fold ground over the track, and whatever stands on it (pines, mountains) stands on something.
  const marks: [number, number, number][] = [];
  for (let i = 0; i < line.length; i += 3) marks.push([line[i].px, line[i].pz, -line[i].drop]);
  const VERGE = course.half + SIDE;
  const land = (x: number, z: number): { y: number; d: number } => {
    let sum = 0, wsum = 0, least = Infinity;
    for (const [mx, mz, my] of marks) {
      const d2 = (x - mx) * (x - mx) + (z - mz) * (z - mz);
      if (d2 < least) least = d2;
      const w = 1 / ((d2 + 60) * (d2 + 60));
      sum += my * w; wsum += w;
    }
    const d = Math.sqrt(least);
    // (away from the course the land rolls a little, so it is not one flat ramp)
    const roll = Math.sin(x * 0.021) * Math.cos(z * 0.017) * 3.2 + Math.sin(x * 0.007 + z * 0.011) * 5;
    return { y: sum / wsum - 4 + Math.max(0, d - VERGE) * 0.13 + roll * Math.min(1, Math.max(0, d - VERGE) / 70), d };
  };
  const SKIRT = course.half + SIDE + 12;
  const xs = [-SKIRT, -(course.half + SIDE), -(course.half + 2), -course.half, -course.half * 0.5, 0, course.half * 0.5, course.half, course.half + 2, course.half + SIDE, SKIRT];
  // Place a row exactly on the lip, including fractional metre jumps. A wide
  // triangle spanning the drop would swallow the painted stripe on step-downs.
  const samples = [...new Set([...line.map(r => r.s), ...course.jumps.flatMap(j => [j.at - 1, j.at, j.at + .2])])].sort((a, b) => a - b);
  const rows = samples.length, v = new THREE.Vector3();
  const pos = new Float32Array(rows * xs.length * 3), col = new Float32Array(rows * xs.length * 3);
  const groomed = new THREE.Color(0xffffff), soft = new THREE.Color(0xc1d2ec), dark = new THREE.Color(0xe0eafa), ramp = new THREE.Color(0x85b4e8);
  const onRamp = (s: number) => course.jumps.some((j) => s >= j.at - j.up && s <= j.at);
  for (let i = 0; i < rows; i++) for (let j = 0; j < xs.length; j++) {
    put(samples[i], xs[j], v);
    if (Math.abs(xs[j]) === SKIRT) v.y = Math.min(v.y, land(v.x, v.z).y + 0.3);     // (the outermost column is laid down onto the land)
    const k = (i * xs.length + j) * 3;
    pos[k] = v.x; pos[k + 1] = v.y; pos[k + 2] = v.z;
    // (corduroy: every other row of the groomed snow a touch darker, so speed can be read off the ground)
    // (and the way up to a lip is tinted blue, as a real course dyes it, so a jump is seen coming)
    const c = Math.abs(xs[j]) > course.half ? soft : onRamp(samples[i]) ? ramp : samples[i] % 8 < 4 ? groomed : dark;
    const h = hillAt(course, samples[i]);
    const bank = h.bank * Math.max(0, -Math.sign(h.curve) * xs[j] / course.half);
    const shade = 1 - Math.min(.29, bank * .26);
    col[k] = c.r * shade; col[k + 1] = c.g * shade; col[k + 2] = c.b;
  }
  const idx: number[] = [];
  for (let i = 0; i < rows - 1; i++) for (let j = 0; j < xs.length - 1; j++) {
    const a = i * xs.length + j, b = a + 1, c = a + xs.length, d = c + 1;
    idx.push(a, c, b, b, c, d);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  const snow = new THREE.Mesh(geo, new THREE.MeshLambertMaterial({ vertexColors: true, side: THREE.DoubleSide }));
  snow.receiveShadow = true;
  group.add(snow);
  {
    let x0 = Infinity, x1 = -Infinity, z0 = Infinity, z1 = -Infinity;
    for (const [mx, mz] of marks) { x0 = Math.min(x0, mx); x1 = Math.max(x1, mx); z0 = Math.min(z0, mz); z1 = Math.max(z1, mz); }
    x0 -= VALLEY; x1 += VALLEY; z0 -= VALLEY; z1 += VALLEY;
    const CELL = 16, nx = Math.ceil((x1 - x0) / CELL), nz = Math.ceil((z1 - z0) / CELL);
    const lp = new Float32Array((nx + 1) * (nz + 1) * 3), li: number[] = [];
    for (let a = 0; a <= nz; a++) for (let b = 0; b <= nx; b++) {
      const x = x0 + b * CELL, z = z0 + a * CELL, at1 = land(x, z), k = (a * (nx + 1) + b) * 3;
      // (under the course and its verges the land is kept well down, out of sight)
      lp[k] = x; lp[k + 1] = at1.d < VERGE + 4 ? at1.y - 6 : at1.y; lp[k + 2] = z;
    }
    for (let a = 0; a < nz; a++) for (let b = 0; b < nx; b++) { const i0 = a * (nx + 1) + b, i1 = i0 + 1, i2 = i0 + nx + 1, i3 = i2 + 1; li.push(i0, i2, i1, i1, i2, i3); }
    const lg = new THREE.BufferGeometry();
    lg.setAttribute('position', new THREE.BufferAttribute(lp, 3));
    lg.setIndex(li);
    lg.computeVertexNormals();
    const ground = new THREE.Mesh(lg, new THREE.MeshLambertMaterial({ color: 0xdce6f6, side: THREE.DoubleSide }));
    ground.receiveShadow = true;
    group.add(ground);
  }

  // painted on the snow: the blue line at each edge, a line across each lip, the start and the finish
  const paint = (points: [number, number][], color: number, lift = 0.05) => {
    const p: number[] = [], ix: number[] = [];
    points.forEach(([s, x], n) => { put(s, x, v); p.push(v.x, v.y + lift, v.z); if (n >= 2 && n % 2 === 1) { ix.push(n - 3, n - 1, n - 2, n - 2, n - 1, n); } });
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(p), 3));
    g.setIndex(ix);
    group.add(new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide, toneMapped: false })));
  };
  for (const side of [-1, 1]) {
    const pts: [number, number][] = [];
    for (const s of samples) if (s <= course.length) pts.push([s, side * course.half], [s, side * (course.half - 0.35)]);
    paint(pts, 0x3a7bd5);
  }
  const across = (s: number, w: number, color: number) => { const pts: [number, number][] = []; for (let x = -course.half; x <= course.half; x += 1.5) pts.push([s, x], [s + w, x]); paint(pts, color, color === 0xffb522 ? .098 : .07); };
  course.jumps.forEach(j => {
    across(j.at - 1, .94, 0x263a54);
    across(j.at - .79, .55, 0xffb522);
  });
  group.add(alpineFurniture(course, put));
  across(course.length, 1.6, 0x1d2a3a);
  across(2, 0.5, 0xd7263d);

  // gates: a pair of poles with a flag at the way into each turn, on its inside, and the finish posts
  const flag = (s: number, x: number, color: number) => {
    const dir = put(s, x, v);
    const pole = cyl(0.05, 0.05, 2.2, 0x1d2a3a, 6);
    const cloth = new THREE.Mesh(new THREE.PlaneGeometry(0.9, 0.6), new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide }));
    cloth.position.set(0.5, 0.7, 0);
    pole.add(cloth);
    pole.position.set(v.x, v.y + 1.1, v.z);
    pole.rotation.y = -dir;
    group.add(pole);
  };
  course.pieces.forEach((p, i) => {
    if (!p.curve) return;
    const inside = Math.sign(p.curve) * (course.half - 1.2);
    for (let s = course.starts[i] + 6, n = 0; s < course.starts[i] + p.len - 4; s += 16, n++) flag(s, inside, n % 2 ? 0x3a7bd5 : 0xd7263d);
  });
  { // the finish banner
    const a = new THREE.Vector3(), b = new THREE.Vector3();
    put(course.length, -(course.half + 0.6), a); put(course.length, course.half + 0.6, b);
    const cv = document.createElement('canvas'); cv.width = 1024; cv.height = 96;
    const cx = cv.getContext('2d')!;
    cx.fillStyle = '#d7263d'; cx.fillRect(0, 0, 1024, 96);
    for (let x = 0; x < 1024; x += 24) for (let y = 0; y < 96; y += 24) if (((x + y) / 24) % 2 === 0 && (x < 312 || x >= 712)) { cx.fillStyle = (x / 24 + y / 24) % 4 < 2 ? '#fff' : '#1d2a3a'; cx.fillRect(x, y, 24, 24); }
    cx.fillStyle = '#fff'; cx.font = '900 72px system-ui, sans-serif'; cx.textAlign = 'center'; cx.textBaseline = 'middle'; cx.fillText('FINISH', 512, 52);
    const banner = new THREE.Mesh(new THREE.BoxGeometry(a.distanceTo(b), 1.5, 0.14), new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(cv), fog: false, toneMapped: false }));
    banner.position.copy(a).lerp(b, 0.5); banner.position.y += 5.95;
    banner.rotation.y = -line[Math.min(line.length - 1, Math.round(course.length / STEP))].dir;
    group.add(banner);
  }

  // pines beside the course: muted, still, thinning into the haze (nothing here may compete with the riders)
  let seed = course.seed || 1;
  const dice = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
  const spots: [number, number, number][] = [];
  for (let s = -30; s < course.length + 50; s += 7) for (const side of [-1, 1]) {
    if (dice() < 0.35) continue;
    spots.push([Math.max(0, s), side * (course.half + SIDE + 3 + dice() * 34), 0.72 + dice() * 1.22]);
  }
  // (a pine is three skirts of needles, each with snow lying on it, on a short trunk)
  const tiers: [number, number, number][] = [[2.0, 2.6, 1.9], [1.55, 2.3, 3.5], [1.05, 2.1, 5.0]];
  const green = tiers.map(([r, h]) => new THREE.InstancedMesh(new THREE.ConeGeometry(r, h, 8), new THREE.MeshLambertMaterial({ color: 0x3d6258 }), spots.length));
  const white = tiers.map(([r, h]) => new THREE.InstancedMesh(new THREE.ConeGeometry(r * 0.78, h * 0.55, 8), new THREE.MeshLambertMaterial({ color: 0xe6eef8 }), spots.length));
  const stem = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.28, 0.36, 1.6, 6), new THREE.MeshLambertMaterial({ color: 0x5b4636 }), spots.length);
  const m = new THREE.Matrix4(), q = new THREE.Quaternion(), sc = new THREE.Vector3();
  spots.forEach(([s, x, k], i) => {
    put(s, Math.sign(x) * (course.half + SIDE), v);
    const dir = line[Math.min(line.length - 1, Math.round(s / STEP))].dir, far = Math.abs(x) - course.half - SIDE;
    v.x += Math.cos(dir) * Math.sign(x) * far; v.z += Math.sin(dir) * Math.sign(x) * far;
    const stand = land(v.x, v.z);
    v.y = stand.y - 0.2;
    const width = k * (.68 + .32 * Math.abs(Math.sin(i * 5.4)));
    sc.set(width, k, width);
    if (stand.d < VERGE + 2) sc.setScalar(0);                            // (a bend brought this spot onto the course: no tree)
    m.compose(new THREE.Vector3(v.x, v.y + 0.6 * k, v.z), q, sc); stem.setMatrixAt(i, m);
    const tint = new THREE.Color().setScalar(.7 + .3 * Math.abs(Math.sin(i * 8)));
    for (const tier of green) tier.setColorAt(i, tint);
    tiers.forEach(([, h, y], t) => {
      m.compose(new THREE.Vector3(v.x, v.y + y * k, v.z), q, sc); green[t].setMatrixAt(i, m);
      m.compose(new THREE.Vector3(v.x, v.y + (y + h * 0.26) * k, v.z), q, sc); white[t].setMatrixAt(i, m);
    });
  });
  for (const t of [stem, ...green]) t.castShadow = true;
  group.add(stem, ...green, ...white);

  // far mountains either side, deep in the haze: still and pale, only there to give the hill a place. Each is a
  // rough cone, its faces knocked about, rock below a ragged snow line and snow above it; small ones stand in front
  const peaks = new THREE.Group();
  const rockLow = new THREE.Color(0x7f8db6), rockHigh = new THREE.Color(0x9aa8cf), snowCol = new THREE.Color(0xf3f6fc);
  const peak = (r: number, h: number) => {
    const geo = new THREE.ConeGeometry(r, h, 9, 5).toNonIndexed();
    const posA = geo.getAttribute('position') as THREE.BufferAttribute;
    const jig = new Map<string, [number, number, number]>();
    const colors = new Float32Array(posA.count * 3);
    const lineAt = 0.18 + dice() * 0.16;
    for (let n = 0; n < posA.count; n++) {
      const x = posA.getX(n), y = posA.getY(n), z = posA.getZ(n), key = `${x.toFixed(2)},${y.toFixed(2)},${z.toFixed(2)}`;
      const t = y / h + 0.5;                                              // 0 at the foot, 1 at the top
      if (!jig.has(key)) { const k = (1 - t) * r * 0.22; jig.set(key, [(dice() - 0.5) * k, (dice() - 0.5) * h * 0.07 * (t < 0.98 ? 1 : 0), (dice() - 0.5) * k]); }
      const j = jig.get(key)!;
      posA.setXYZ(n, x + j[0], y + j[1], z + j[2]);
      const snowy = t > lineAt + 0.3 + Math.sin(Math.atan2(z, x) * 3 + r) * 0.09;
      const c = snowy ? snowCol : rockLow.clone().lerp(rockHigh, t);
      colors[n * 3] = c.r; colors[n * 3 + 1] = c.g; colors[n * 3 + 2] = c.b;
    }
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    geo.computeVertexNormals();
    return new THREE.Mesh(geo, new THREE.MeshLambertMaterial({ vertexColors: true, flatShading: true }));
  };
  for (let s = -60; s < course.length + 260; s += 70) for (const side of [-1, 1]) {
    const at0 = Math.min(Math.max(0, s), course.length);
    for (const [k, far] of [[1.1 + dice() * 0.9, 230 + dice() * 80], [0.4 + dice() * 0.25, 185 + dice() * 40]] as [number, number][]) {
      put(at0, side * (course.half + SIDE + far), v);
      const stand = land(v.x, v.z), r = 62 * k;
      if (stand.d < r + 70) continue;                                      // (a bend brought this spot near the course: no mountain here)
      const m = peak(r, 105 * k);
      m.position.set(v.x, stand.y + 52.5 * k - 12 * k, v.z);
      m.rotation.y = dice() * 6;
      peaks.add(m);
    }
  }
  group.add(peaks);

  const net = raceNet();
  // netting round the outside of every turn (where a rider is carried), on posts: orange, as on a real course
  course.pieces.forEach((p, i) => {
    if (!p.curve) return;
    const outside = -Math.sign(p.curve) * (course.half + 3.2);
    const pts: number[] = [], ix: number[] = [], uv: number[] = [];
    let n = 0;
    for (let s = course.starts[i] + 2; s <= course.starts[i] + p.len - 2; s += 4, n++) {
      put(s, outside, v);
      pts.push(v.x, v.y + 0.12, v.z, v.x, v.y + 1.55, v.z);
      uv.push(n, 0, n, 1);
      if (n > 0) ix.push(n * 2 - 2, n * 2, n * 2 - 1, n * 2 - 1, n * 2, n * 2 + 1);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(pts), 3));
    g.setIndex(ix);
    g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    group.add(new THREE.Mesh(g, net));
  });
  // --- the people: a stand either side of the run-out past the line, full of fans, and knots of them behind the
  // netting on the turns. A fan is a coat and a head; they are small groups that bob in turn (the frame moves them).
  const scoreboard = finishBoard();
  const spots2: { p: THREE.Vector3; c: number }[] = [];
  const COATS = [0xd7263d, 0x18b88a, 0xffc21a, 0x3a7bd5, 0x8e44ad, 0xff8a3d, 0xf4f8fc, 0x24324f];
  {
    const a = new THREE.Vector3(), b = new THREE.Vector3();
    put(course.length + 6, 0, a); put(course.length + 50, 0, b);
    const fwd = b.clone().sub(a).normalize(), dirF = line[Math.min(line.length - 1, Math.round((course.length + 6) / STEP))].dir;
    const right = new THREE.Vector3(Math.cos(dirF), 0, Math.sin(dirF)), up = new THREE.Vector3().crossVectors(right, fwd).normalize();
    const stand = new THREE.Group();
    stand.matrixAutoUpdate = false;
    stand.matrix.makeBasis(right, up, fwd.clone().negate()).setPosition(a);
    const LEN = 44, ROWS = 6, STEPW = 1.5, RISE = 0.85, FROM = course.half + 4.5;
    const wood = new THREE.MeshLambertMaterial({ color: 0x5c6f96 }), board = new THREE.MeshLambertMaterial({ color: 0xf4f8fc }), red = new THREE.MeshLambertMaterial({ color: 0xd7263d });
    for (const side of [-1, 1]) {
      for (let r = 0; r < ROWS; r++) {
        const step = new THREE.Mesh(new THREE.BoxGeometry(STEPW, RISE * (r + 1), LEN), wood);
        step.position.set(side * (FROM + STEPW * (r + 0.5)), (RISE * (r + 1)) / 2 - 0.4, -LEN / 2);
        step.castShadow = true; step.receiveShadow = true;
        stand.add(step);
        for (let z = 0.6; z < LEN - 0.4; z += 0.78) {
          if (dice() < 0.12) continue;
          const local = new THREE.Vector3(side * (FROM + STEPW * (r + 0.5)) + (dice() - 0.5) * 0.3, RISE * (r + 1) - 0.4, -z);
          spots2.push({ p: local.applyMatrix4(stand.matrix), c: COATS[Math.floor(dice() * COATS.length)] });
        }
      }
      // a roof over the back rows, on posts, and the boards along the front with a red stripe
      const roof = new THREE.Mesh(new THREE.BoxGeometry(STEPW * 4.2, 0.25, LEN + 2), red);
      roof.position.set(side * (FROM + STEPW * (ROWS - 1.6)), RISE * ROWS + 3.1, -LEN / 2); roof.rotation.z = side * 0.12; roof.castShadow = true;
      stand.add(roof);
      // Support both eaves. The far columns alone disappear behind the crowd.
      for (const row of [2.4, ROWS - .05]) {
        const x = FROM + STEPW * row;
        const top = RISE * ROWS + 3.1 + (row - ROWS + 1.6) * STEPW * Math.tan(.12);
        const h = top - RISE * Math.floor(row) + .5;
        const column = new THREE.CylinderGeometry(.16, .2, h, 8);
        for (let z = 1; z < LEN; z += 10.5) stand.add(at(new THREE.Mesh(column, wood), side * x, top - h / 2, -z));
      }
      stand.add(at(new THREE.Mesh(new THREE.BoxGeometry(0.25, 1.1, LEN), board), side * (FROM - 0.6), 0.2, -LEN / 2), at(new THREE.Mesh(new THREE.BoxGeometry(0.27, 0.3, LEN), red), side * (FROM - 0.6), 0.45, -LEN / 2));
    }
    // the wall that closes the finish area, with a big board on it
    stand.add(at(new THREE.Mesh(new THREE.BoxGeometry((FROM - 0.6) * 2, 1.1, 0.3), board), 0, 0.2, -LEN), at(new THREE.Mesh(new THREE.BoxGeometry(19, 9.8, 0.4), new THREE.MeshLambertMaterial({ color: 0x24324f })), 0, 7.4, -LEN - 0.6));
    stand.add(at(scoreboard.panel, 0, 7.4, -LEN - .34));
    for (const x of [-6, 6]) stand.add(at(new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.18, 5, 8), wood), x, 1.6, -LEN - 0.6));
    group.add(stand);
  }
  course.pieces.forEach((p, i) => {
    if (!p.curve) return;
    const outside = -Math.sign(p.curve) * (course.half + 5);
    for (let s = course.starts[i] + p.len * 0.3, n = 0; n < 12; n++, s += 1.1) for (const back of [0, 1.1]) {
      if (dice() < 0.25) continue;
      put(s, outside + Math.sign(outside) * back, v);
      const stand1 = land(v.x, v.z);
      if (stand1.d < VERGE - 4) continue;
      spots2.push({ p: new THREE.Vector3(v.x, Math.max(v.y, stand1.y) + back * 0.25, v.z), c: COATS[Math.floor(dice() * COATS.length)] });
    }
  });
  const crowds = [0, 1, 2].map((half2) => {
    const mine = spots2.filter((_x, n) => n % 3 === half2);
    const coats = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.2, 0.3, 0.95, 8), new THREE.MeshLambertMaterial({ color: 0xffffff }), mine.length);
    const heads = new THREE.InstancedMesh(new THREE.SphereGeometry(0.22, 10, 8), new THREE.MeshLambertMaterial({ color: 0xffffff }), mine.length);
    const hats = new THREE.InstancedMesh(new THREE.ConeGeometry(.26, .35, 8), new THREE.MeshLambertMaterial(), mine.length);
    const col = new THREE.Color(), SKIN = [0xf2c9a0, 0xd9a27a, 0x9a6a45, 0xffe0c2];
    mine.forEach((f, n) => {
      const height = .84 + (n % 7) * .047;
      m.compose(new THREE.Vector3(f.p.x, f.p.y + 0.47 * height, f.p.z), q, sc.set(1, height, 1)); coats.setMatrixAt(n, m); coats.setColorAt(n, col.setHex(f.c));
      m.compose(new THREE.Vector3(f.p.x, f.p.y + .95 * height + .19, f.p.z), q, sc.setScalar(1)); heads.setMatrixAt(n, m); heads.setColorAt(n, col.setHex(SKIN[n % SKIN.length]));
      m.compose(new THREE.Vector3(f.p.x, f.p.y + .95 * height + .48, f.p.z), q, sc);
      hats.setMatrixAt(n, m); hats.setColorAt(n, col.setHex(n % 3 ? f.c : 0x23435d));
    });
    const crowd = new THREE.Group();
    crowd.add(coats, heads, hats);
    group.add(crowd);
    return crowd;
  });
  group.userData.crowds = crowds;
  return { course, line, group, put, board: scoreboard };
}

interface Seat { model: RiderModel | null; shadow: THREE.Mesh; spray: THREE.Points; track: SnowTrack; suspension: Suspension; velocity: Float32Array; emission: number; drops: Float32Array; life: Float32Array; next: number; x: number; lean: number; crouch: number; head: THREE.Vector3 }
/** A pack's chase camera: where it stands and looks, carried from frame to frame while the pack is the same riders. */
interface Rig { pack: number[]; cam: THREE.Vector3; look: THREE.Vector3; placed: boolean }

/** Everything a hill was built from, given back (a knockout builds one a round). */
function disposeHill(group: THREE.Group) {
  group.traverse((o) => {
    const m = o as THREE.Mesh;
    m.geometry?.dispose?.();
    for (const mat of Array.isArray(m.material) ? m.material : m.material ? [m.material] : []) {
      (mat as THREE.MeshBasicMaterial).map?.dispose?.();
      mat.dispose?.();
    }
  });
}

export function createSnowcrossScene(canvas: HTMLCanvasElement): SnowcrossScene {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  // real shadows from the low sun (the riders, the gates, the nearest pines), and a film-like response so the snow
  // is bright without burning out
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.18;
  // (where nothing is drawn the canvas is clear, and the stage's sky shows through)
  renderer.setClearColor(0x000000, 0);
  const scene = new THREE.Scene();
  scene.fog = new THREE.Fog(HAZE, 80, 380);
  const camera = new THREE.PerspectiveCamera(52, 16 / 9, 0.5, 520);
  scene.add(new THREE.HemisphereLight(0xf4f8ff, 0xb4c2e6, 1.9));
  // (low and from the side, so the rollers, the banks and the lips show their shape)
  const sun = new THREE.DirectionalLight(0xfff0d0, 2.3);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, { left: -22, right: 22, top: 22, bottom: -22, near: 1, far: 160 });
  sun.shadow.bias = -0.0006; sun.shadow.normalBias = 0.04; sun.shadow.radius = 3;
  scene.add(sun, sun.target);
  const SUN = new THREE.Vector3(-60, 44, 30);

  const DROPS = 70;
  // (a soft round puff, drawn once)
  const puff = (() => {
    const c = document.createElement('canvas'); c.width = c.height = 64;
    const x = c.getContext('2d')!, g = x.createRadialGradient(32, 32, 2, 32, 32, 30);
    g.addColorStop(0, 'rgba(255,255,255,1)'); g.addColorStop(0.55, 'rgba(255,255,255,.75)'); g.addColorStop(1, 'rgba(255,255,255,0)');
    x.fillStyle = g; x.fillRect(0, 0, 64, 64);
    return new THREE.CanvasTexture(c);
  })();
  const seat = (): Seat => {
    const shadow = new THREE.Mesh(new THREE.CircleGeometry(0.75, 18), new THREE.MeshBasicMaterial({ color: 0x1d2a3a, transparent: true, opacity: 0.28, depthWrite: false }));
    shadow.rotation.x = -Math.PI / 2;
    const drops = new Float32Array(DROPS * 3).fill(-9999);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(drops, 3));
    const spray = new THREE.Points(geo, new THREE.PointsMaterial({ color: 0xf4fbff, map: puff, size: 0.86, transparent: true, opacity: 0.94, toneMapped: false, depthWrite: false }));
    spray.frustumCulled = false;
    const track = new SnowTrack();
    scene.add(shadow, spray, track.mesh);
    return { model: null, shadow, spray, track, suspension: new Suspension(), velocity: new Float32Array(DROPS * 3), emission: 0, drops, life: new Float32Array(DROPS), next: 0, x: NaN, lean: 0, crouch: 0, head: new THREE.Vector3() };
  };
  // two seats to begin with (the duel); a heat of three or four adds its own
  const seats: Seat[] = [seat(), seat()];
  let hill: Hill | null = null;
  let last = 0, started = false, primed = false, heat = '';
  // the packs by distance (`packsFor`), which of them their camera holds (by `packsKey` of the one pack; a pack not
  // listed is held), and the panels as drawn (`drawnPanes`), each with its camera
  let packs: number[][] | null = null, panes: PackPane[] = [], rigs: Rig[] = [];
  const held = new Map<string, boolean>();
  const p = new THREE.Vector3(), p2 = new THREE.Vector3(), ndc = new THREE.Vector3(), side = new THREE.Vector3();
  const tags: RiderTag[] = [];

  /** Where a camera chasing (s, x) sits and looks: behind and above, looking down the hill past the rider. */
  function chase(s: number, x: number, back: number, up: number, cam: THREE.Vector3, look: THREE.Vector3) {
    // Hold short of the finish arch and watch the riders run out under it.
    const cameraS = Math.max(-14, Math.min(s - back, hill!.course.length - 12));
    hill!.put(cameraS, x * 0.55, cam); cam.y += up;
    // (looking well down the hill and a little up, so the riders sit in the lower half with the course ahead above them)
    hill!.put(Math.min(s + 21, hill!.course.length + 16), x * 0.8, look); look.y += 2.1;
  }
  /** A new heat: nothing of the last one is left on the snow, and the cameras start where the riders are. */
  function clean(n: number) {
    while (seats.length < n) seats.push(seat());
    seats.forEach((st, i) => {
      const on = i < n;
      st.shadow.visible = st.spray.visible = st.track.mesh.visible = on;
      if (st.model) st.model.root.visible = on;
      st.x = NaN; st.lean = 0; st.crouch = 0; st.suspension = new Suspension(); st.emission = 0;
      st.track.clear();
      st.drops.fill(-9999); st.life.fill(0);
      (st.spray.geometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
    });
    packs = null; panes = []; rigs = []; held.clear(); started = false; primed = false;
    // COST: the hill is drawn once for every panel, and the sun's shadow pass with it. A heat of three or four
    // riders mostly rides in one panel or two (three are uncommon, four rare: every rider strung out), but when
    // it does break up that far it is three or four whole pictures a frame, so such a heat rides without the
    // shadow pass: each rider keeps the soft disc under the board. Set here, between heats, so the materials are
    // rebuilt behind the bracket board and never in the middle of a race (which is why it goes by the heat's
    // riders and not by the panels of the moment).
    sun.castShadow = n <= 2;
  }

  function frame(view: SnowcrossView, now: number, colors: readonly string[], away?: readonly boolean[], lanes?: readonly number[], names?: readonly string[]): SnowcrossFrame {
    const dt = Math.min(0.1, last ? Math.max(0, (now - last) / 1000) : 0.016);
    last = now;
    if (!hill || hill.course.seed !== courseOf(view.seed).seed) {
      if (hill) { scene.remove(hill.group); disposeHill(hill.group); }
      hill = buildHill(courseOf(view.seed));
      scene.add(hill.group);
    }
    const course = hill.course;
    const n = Math.max(2, Math.min(4, view.race.r.length));
    const key = `${view.seed}|${view.order.join(',')}`;
    if (key !== heat) { heat = key; clean(n); }
    while (tags.length < n) tags.push({ x: 0, y: 0, show: false });
    tags.length = n;
    // the bracket board is up (the knockout, between heats): it covers the hill, so nothing is drawn under it.
    // One frame is, when the heat is new: the riders are built and the materials made ready behind the board,
    // not as the gate comes up.
    if (view.stage === 'board' && primed) {
      for (const t of tags) t.show = false;
      return { split: false, panes: drawnPanes([Array.from({ length: n }, (_, i) => i)], []), at: view.race.r, tags };
    }
    primed = true;
    // the crowds bob in turn, faster once somebody is over the line
    const hasFinisher = view.race.r.some(r => r.done);
    const firstHome = hasFinisher ? leader(view.race) : null;
    const cheer = hasFinisher ? 2 : 1;
    (hill.group.userData.crowds as THREE.Group[] | undefined)?.forEach((c, k) => { c.position.y = Math.abs(Math.sin(now / ((238 + k * 21) / cheer) + k * 1.6)) * 0.22 * cheer; });
    // the race carried on from the view to now, with the room's own engine
    // (once it is decided the room stops counting, but the picture lets them glide on to a stop among the stands;
    //  a heat's result in the knockout stands as it was called)
    const moving = view.stage !== 'gate';
    const race = view.stage === 'racing' ? advance(view.race, Math.min(now, view.stageEndsAt), course, view.slope) : view.stage === 'done' ? advance(view.race, Math.min(now, view.race.asOf + 9000), course, view.slope) : view.race;
    const riders: Rider[] = Array.from({ length: n }, (_, i) => riderAt(race, i, moving ? Math.min(now, race.asOf + 200) : race.asOf, course));

    if (riders.some(r => r.s > course.length - 150)) hill.board.update(finishRows(view, riders, names ?? [], colors));
    riders.forEach((r, i) => {
      const st = seats[i], color = colors[i] ?? colors[i % 2] ?? '#ff3366', key = lookKey(view.looks[i], color, lanes?.[i]);
      if (!st.model || st.model.made !== key) {
        if (st.model) scene.remove(st.model.root);
        st.model = buildRider(view.looks[i], color, lanes?.[i]);
        st.model.root.scale.setScalar(RIDER_SCALE);
        scene.add(st.model.root);
        // a kind with a modelled rider: it takes the place of the one built from shapes as soon as it has loaded
        // (and the built one stays if it cannot be had)
        modelledRider(view.looks[i], color, lanes?.[i])?.then((m) => {
          if (st.model?.made !== m.made || st.model.anim) return;
          scene.remove(st.model.root);
          m.root.scale.setScalar(RIDER_SCALE);
          m.root.visible = st.shadow.visible;
          st.model = m;
          scene.add(m.root);
        }).catch(() => { /* the built rider rides */ });
      }
      // a press that arrives from a phone moves the rider's line a little: ease to it, never jump
      st.x = Number.isNaN(st.x) ? r.x : ease(st.x, r.x, dt, 14);
      const dir = hill!.put(r.s, st.x, p);
      const ground = p.y, air = inAir(r) ? Math.max(0, (r.z || 0) - featureHeight(course, r.s)) : 0;
      const root = st.model.root;
      root.visible = st.shadow.visible = st.track.mesh.visible = st.spray.visible = !away?.[i];
      root.position.set(p.x, ground + air + 0.12, p.z);
      st.head.set(p.x, ground + air + 2.15 * RIDER_SCALE, p.z);
      // the board points the way the rider travels; the rider leans into the lean, and crouches for a jump
      const skid = Math.abs(r.steer) >= 3 && !inAir(r);
      const flying = inAir(r);
      const landing = st.suspension.step(now, flying ? r.vz ?? 0 : null);
      hill!.put(r.s - 1, st.x, p2);
      const back = p2.y;
      hill!.put(r.s + 1, st.x, p2);
      const front = p2.y;
      hill!.put(r.s, st.x + .5, p2);
      const right = p2.y;
      hill!.put(r.s, st.x - .5, p2);
      const across = right - p2.y;
      const { pitch, bank } = snowAngles(back, ground, front, across);
      st.shadow.rotation.set(pitch, -dir, 0, 'YXZ');
      st.shadow.rotateZ(bank);
      st.shadow.rotateX(-Math.PI / 2);
      root.rotation.set(flying ? Math.max(-.3, Math.min(.18, (r.vz ?? 0) * .04)) : pitch, -dir, 0, 'YXZ');
      if (!flying) root.rotateZ(bank);
      root.rotateY(-r.th * (skid ? 1.6 : 1.1));
      st.lean = ease(st.lean, -r.th * (skid ? .77 : 1.16), dt, 9);
      root.rotateZ(st.lean);
      // Roll onto one edge instead of burying the downhill side of the board.
      if (!flying) root.position.y += .2 * Math.abs(Math.sin(st.lean));
      const tuck = r.pop || landing.compress;
      st.crouch = ease(st.crouch, tuck ? 0.74 : flying ? 0.86 : 1, dt, 12);
      if (st.model.anim) {
        // a modelled rider plays its own moves: in the air, loading a jump, skidding, or just riding
        st.model.anim.play(flying ? 'air' : tuck ? 'tuck' : skid ? 'skid' : 'ride');
        st.model.anim.update(dt, i === firstHome);
      } else st.model.body.scale.set(1, st.crouch, 1);
      // arms: out for balance, tipping against the lean, up in the air; the scarf flies with the speed
      const lift = flying ? 0.75 : tuck ? -0.35 : 0;
      st.model.arms[0].rotation.z = ease(st.model.arms[0].rotation.z, -lift + st.lean * 0.9, dt, 10);
      st.model.arms[1].rotation.z = ease(st.model.arms[1].rotation.z, lift + st.lean * 0.9, dt, 10);
      const tail = st.model.scarf?.userData.tail as THREE.Group | undefined;
      if (tail) { tail.rotation.x = -0.5 + Math.min(0.75, r.v * 0.035) + Math.sin(now / 90 + i) * 0.12; tail.rotation.y = st.lean * 0.8; }
      st.shadow.position.set(p.x, ground + 0.09, p.z);
      st.shadow.scale.setScalar(Math.max(0.35, 1 - air * 0.12) * RIDER_SCALE);
      st.track.step(now, r.s, view.stage === 'racing' && !flying && !r.done, p, dir, across,
        skid ? .43 : .105 + Math.abs(r.th) * .42);
      (st.shadow.material as THREE.MeshBasicMaterial).opacity = Math.max(0.05, 0.16 - air * 0.03);

      // snow thrown up: a little in a hard carve, a lot in a skid or in the soft snow
      const throwing = !inAir(r) && view.stage === 'racing' && !r.done && (skid || Math.abs(r.x) > course.half || Math.abs(r.steer) === 2);
      st.emission = throwing ? st.emission + dt * (skid || Math.abs(r.x) > course.half ? 88 : 35) : 0;
      const each = Math.floor(st.emission), burst = Math.round(22 * landing.burst);
      st.emission -= each;
      for (let k = 0; k < DROPS; k++) {
        if (st.life[k] <= 0) continue;
        const a = k * 3;
        st.life[k] -= dt;
        st.velocity[a + 1] -= dt * 10;
        for (let j = a; j < a + 3; j++) st.drops[j] += st.velocity[j] * dt;
        if (st.life[k] <= 0) st.drops[a + 1] = -9999;
      }
      for (let m = 0; m < each + burst; m++) {
        const k = st.next = (st.next + 1) % DROPS, a = k * 3;
        const sign = m < burst ? (m % 2 ? 1 : -1) : -Math.sign(r.th || r.x || 1);
        const speed = sign * (1.4 + Math.random() * (m < burst ? 5 : 2.8));
        const dx = Math.cos(dir), dz = Math.sin(dir);
        st.life[k] = .3 + Math.random() * .24;
        st.drops[a] = p.x + dx * sign * .24 - dz * .8;
        st.drops[a + 1] = ground + .35;
        st.drops[a + 2] = p.z + dz * sign * .24 + dx * .8;
        st.velocity[a] = dx * speed;
        st.velocity[a + 1] = .9 + Math.random() * 2.5;
        st.velocity[a + 2] = dz * speed;
      }
      (st.spray.geometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
    });

    const W = canvas.clientWidth || 1, H = canvas.clientHeight || 1;
    const aim = (cam: THREE.Vector3, look: THREE.Vector3, aspect: number, fov: number) => {
      camera.aspect = aspect; camera.fov = fov;
      camera.updateProjectionMatrix();
      camera.position.copy(cam);
      camera.lookAt(look);
      camera.updateMatrixWorld();
    };
    const shoot = (cam: THREE.Vector3, look: THREE.Vector3, aspect: number, fov: number) => {
      aim(cam, look, aspect, fov);
      sun.target.position.copy(look);
      sun.position.copy(look).add(SUN);
      sun.target.updateMatrixWorld();
      renderer.render(scene, camera);
    };
    /** Rider `i`'s head through the camera as it now stands: across and down the camera's own picture, -1 to 1. */
    const seen = (i: number) => { ndc.copy(seats[i].head).project(camera); return { x: ndc.x, y: ndc.y, behind: ndc.z > 1 }; };
    const snap = !started;
    started = true;
    const ss = riders.map((r) => r.s);
    /** Where the camera of a pack belongs, in a panel of this `aspect` (`whole`: the pack has the whole picture):
     *  behind the rider at its back, far enough to hold the one in front, and far enough back to hold the pack
     *  from side to side, as the one camera chases the whole field. Left in `p` and `p2` (and the camera is left
     *  aimed there); gives the lens. A panel has a wider lens than the whole picture, and its camera turns to keep
     *  its pack in the middle (`aimShift`): a panel is too narrow to hold a rider on the outside of a bend
     *  otherwise. Then the camera is tried: while it would still have one of its riders near an edge it stands
     *  further back (`fitBack`), so a pack strung out round a bend is held by distance, not let go of. Two riders
     *  in the whole picture (the duel, a heat of two) keep the camera they have always had. */
    const place = (pack: readonly number[], aspect: number, whole: boolean): number => {
      const ps = pack.map((i) => ss[i]), xs = pack.map((i) => seats[i].x);
      const backS = Math.min(...ps), spread = spreadOf(ps);
      const lo = Math.min(...xs), hi = Math.max(...xs), mid = (lo + hi) / 2, lens = whole ? 50 : 58;
      const fov = lens + Math.min(14, Math.max(...pack.map((i) => riders[i].v)) * 0.6);
      const asEver = whole && n <= 2, least = 7.5 + spread * 0.3;
      const room = Math.max(...pack.map(i => jumpRoom((riders[i].z ?? 0) - featureHeight(course, ss[i]))));
      let back = least + room + (asEver ? 0 : chaseRoom(hi - lo, mid, spread, aspect, lens));
      const most = back + FIT_ROOM;
      for (let pass = 0; ; pass++) {
        chase(backS + spread * 0.2, mid, back, 3.1 + spread * 0.13 + (back - least) * 0.3, p, p2);
        if (asEver) break;
        aim(p, p2, aspect, fov);
        let at1 = pack.map((i) => seen(i));
        const turn = whole ? 0 : aimShift(at1.map((a) => a.x));
        if (turn) {
          p2.addScaledVector(side.setFromMatrixColumn(camera.matrixWorld, 0), turn * p.distanceTo(p2) * Math.tan((fov * Math.PI) / 360) * aspect);
          aim(p, p2, aspect, fov);
          at1 = pack.map((i) => seen(i));
        }
        // (the whole picture stands back only when a rider is about to leave it; a panel keeps its pack well inside)
        const more = fitBack(Math.max(...at1.map((a) => (a.behind ? Infinity : Math.max(Math.abs(a.x), Math.abs(a.y))))), whole ? FIT_WHOLE : FIT_IN);
        if (more <= 1 || pass >= 3 || back >= most) break;
        back = Math.min(most, back * more);
      }
      return fov;
    };
    const aspectOf = (count: number) => { const pane = panelsFor(count)[0]; return (pane.w * W) / (pane.h * H); };

    // the packs by distance (in the gate everyone is together, as the one camera has always had them); a field of
    // three or four keeps a pack together a little longer than two riders keep one picture
    packs = view.stage === 'gate' || view.stage === 'board' ? [riders.map((_r, i) => i)] : packsFor(ss, packs, riders.map((r) => !!r.done), n > 2 ? PACK_REACH : undefined);
    const holds = (pack: readonly number[]) => pack.length < 2 || held.get(packsKey([pack])) !== false;
    if (n > 2) {
      // riders steer by watching this screen. The last resort: if a pack's camera, from as far back as it may
      // stand, would still lose one of its riders past an edge, that pack is drawn a panel a rider until the
      // camera can hold them all again
      for (const pack of packs) {
        if (pack.length < 2) continue;
        const count = packs.reduce((sum, q) => sum + (q === pack || holds(q) ? 1 : q.length), 0);
        place(pack, aspectOf(count), count === 1);
        held.set(packsKey([pack]), holdsAll(pack.map((i) => seen(i)), holds(pack)));
      }
      for (const key of [...held.keys()]) if (!packs.some((q) => packsKey([q]) === key)) held.delete(key);
    }
    // the panels of this frame: the one list the hill is drawn into here and the stage draws the edges of
    const now1 = drawnPanes(packs, packs.map(holds));
    if (panesKey(now1) !== panesKey(panes)) {
      // the panels have changed. A pack that still stands behind the same rear rider keeps that camera and eases to
      // its new place (two packs joining start from the one behind; the riders left behind when somebody pulls
      // away keep theirs). A pack whose rear rider had no camera of their own starts in its own place at once, so
      // the riders who pulled away are in their panel from its first frame.
      const before = rigs.map((r) => r.pack);
      rigs = now1.map((pane) => {
        const from = rigs[heirOf(pane.riders, ss, before)];
        return { pack: pane.riders, cam: from ? from.cam.clone() : new THREE.Vector3(), look: from ? from.look.clone() : new THREE.Vector3(), placed: !!from };
      });
      panes = now1;
    }
    const split = panes.length > 1;
    // (nothing another renderer on this canvas left behind is trusted: the state is set again, and the picture
    //  cleared to nothing, before every frame)
    renderer.resetState();
    renderer.setScissorTest(false);
    renderer.setViewport(0, 0, W, H);
    renderer.clear();
    if (split) renderer.setScissorTest(true);
    rigs.forEach((rig, k) => {
      // (whole pixels: the first column and row start at the edge, the last end at the other edge)
      const pane = panes[k], w = split ? Math.floor(pane.w * W) : W, h = split ? Math.floor(pane.h * H) : H;
      const x0 = pane.x === 0 ? 0 : pane.x + pane.w >= 0.999 ? W - w : Math.round(pane.x * W);
      const top = pane.y === 0 ? 0 : pane.y + pane.h >= 0.999 ? H - h : Math.round(pane.y * H);
      const fov = place(rig.pack, w / h, !split);
      if (snap || !rig.placed) { rig.cam.copy(p); rig.look.copy(p2); rig.placed = true; } else { rig.cam.lerp(p, Math.min(1, dt * (split ? 7 : 6))); rig.look.lerp(p2, Math.min(1, dt * (split ? 9 : 8))); }
      if (split) { renderer.setViewport(x0, H - top - h, w, h); renderer.setScissor(x0, H - top - h, w, h); }
      shoot(rig.cam, rig.look, w / h, fov);
      // every rider's tag is over them in their own pack's panel, and never leaves it for a neighbour's
      const mx = Math.min(0.06, pane.w * 0.2), my = Math.min(0.06, pane.h * 0.2);
      for (const i of rig.pack) {
        const at1 = seen(i);
        tags[i].x = Math.max(pane.x + mx, Math.min(pane.x + pane.w - mx, pane.x + ((at1.x + 1) / 2) * pane.w));
        tags[i].y = Math.max(pane.y + my, Math.min(pane.y + pane.h - my, pane.y + ((1 - at1.y) / 2) * pane.h));
        tags[i].show = !at1.behind && !away?.[i];
      }
    });
    renderer.setScissorTest(false);
    return { split, panes, at: riders, tags };
  }

  let sized = '';
  function resize() {
    const w = canvas.clientWidth || 1, h = canvas.clientHeight || 1;
    if (sized === `${w}x${h}`) return;
    sized = `${w}x${h}`;
    renderer.setSize(w, h, false);
  }
  resize();
  return { frame, resize, dispose() {
    if (hill) { scene.remove(hill.group); disposeHill(hill.group); }
    puff.dispose();
    disposeScene(scene, renderer);
  } };
}
