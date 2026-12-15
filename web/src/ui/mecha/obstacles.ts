import * as T from 'three';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { GOLD, GLOVE, INK, SNOW } from '../toon3d';
import { ROPE, STACK } from './fx';

const brass = 0xc97523, frost = 0xd9f5ff, blue = 0x579ac8;
export const STACK_H = 3.1;

// One draw per fixed assembly. Bake colour and transforms into its vertices
// so the camera can cull the whole object as it leaves the picture.
class Assembly {
  private parts: T.BufferGeometry[] = [];
  add(geometry: T.BufferGeometry, tint: number, x: number, y: number, z: number) {
    const g = geometry.index ? geometry.toNonIndexed() : geometry;
    g.deleteAttribute('uv');
    const color = new T.Color(tint);
    const rgb = new Float32Array(g.attributes.position.count * 3);
    for (let i = 0; i < rgb.length; i += 3) color.toArray(rgb, i);
    g.setAttribute('color', new T.BufferAttribute(rgb, 3));
    this.parts.push(g.translate(x, y, z));
  }
  box(w: number, h: number, d: number, tint: number, x: number, y: number, z: number, bevel = 0) {
    this.add(bevel ? new RoundedBoxGeometry(w, h, d, 1, bevel) : new T.BoxGeometry(w, h, d), tint, x, y, z);
  }
  axle(radius: number, length: number, tint: number, x: number, y: number, z: number) {
    this.add(new T.CylinderGeometry(radius, radius, length, 12).rotateX(Math.PI / 2), tint, x, y, z);
  }
  mesh(name: string) {
    const result = new T.Mesh(mergeGeometries(this.parts), new T.MeshStandardMaterial({ vertexColors: true }));
    result.name = name;
    result.receiveShadow = true;
    return result;
  }
}

export function chimney(rungs: number) {
  const a = new Assembly(), w = STACK.width, h = STACK_H / 9;
  a.box(w - .04, STACK_H, 1.65, 0x68373c, 0, STACK_H / 2, 0);
  for (let row = 0; row < 9; row++) {
    const y = (row + .5) * h;
    const ends = row % 2 ? [-.85, -.56, 0, .56, .85] : [-.85, -.28, .28, .85];
    for (let j = 1; j < ends.length; j++) {
      const shade = [0xb45037, 0xd87550, 0xbc503b, 0xcb6142][(row + j) % 4];
      a.box(w, h - .018, ends[j] - ends[j-1] - .016, shade, 0, y, (ends[j] + ends[j-1])/2, .028);
    }
  }
  a.box(w+.16, .22, 1.86, 0x733a35, 0, STACK_H+.11, 0, .045);
  a.box(w+.2, .15, 1.9, SNOW, 0, STACK_H+.285, 0, .07);
  for (const side of [-1, 1]) a.box(.08, STACK_H, .075, INK, -w/2-.04, STACK_H/2, side*.62);
  for (let i = 0; i < rungs; i++) {
    const y = (i+1) * STACK_H / (rungs+.4);
    a.axle(.064, 1.52, GOLD, -w/2-.25, y, 0);
    for (const side of [-1, 1]) {
      a.box(.26, .09, .09, brass, -w/2-.13, y, side*.62);
      a.axle(.09, .08, INK, -w/2-.25, y, side*.77);
      a.axle(.053, .09, GOLD, -w/2-.25, y, side*.78);
    }
  }
  return a.mesh('chimney');
}

export function swingSupport() {
  const a = new Assembly(), top = ROPE.pivotY + .12, base = -3.2;
  a.add(new T.CylinderGeometry(.09, .11, top-base, 10), 0x52637b, 0, (base+top)/2, -1.05);
  for (let i = 0; i < 5; i++) {
    a.add(new T.CylinderGeometry(.107, .107, .28, 10), i % 2 ? GLOVE : SNOW, 0, top-.14-i*.28, -1.05);
  }
  a.box(.21, .19, 1.41, INK, 0, top-.08, -.46, .04);
  a.box(.25, .085, 1.46, SNOW, 0, top+.05, -.46, .04);
  a.add(new T.BoxGeometry(.09, .09, 1.2).rotateX(-Math.PI/4), brass, 0, top-.48, -.64);
  return a.mesh('swing support');
}

export function swingBar() {
  const a = new Assembly(), y = -ROPE.length;
  a.axle(.235, .19, INK, 0, 0, 0);
  a.axle(.19, .23, GOLD, 0, 0, 0);
  a.axle(.085, .26, brass, 0, 0, 0);
  a.box(.065, .13, .03, SNOW, 0, -.11, .122);
  // Twist two continuous strands around the axis of the swinging group.
  for (const side of [-1, 1]) {
    const path = Array.from({length: 81}, (_, i) => {
      const t = i / 80, phase = t * Math.PI * 20;
      return new T.Vector3(side*.024*Math.cos(phase), y*t, side*.024*Math.sin(phase));
    });
    a.add(new T.TubeGeometry(new T.CatmullRomCurve3(path), 80, .032, 5), side === 1 ? 0xffdc91 : 0xb56532, 0, 0, 0);
    a.axle(.093, .36, INK, 0, y, side*.74);
    a.axle(.135, .115, GLOVE, 0, y, side*.975);
  }
  a.axle(.077, 2.1, GOLD, 0, y, 0);
  a.box(.18, .21, .2, brass, 0, y+.055, 0, .04);
  return a.mesh('swing bar');
}

export function iceSheet(width: number) {
  const a = new Assembly();
  // A blue vertical edge stays legible at the shallow race camera angle.
  for (const side of [-1, 1]) {
    a.box(.08, .009, 1.78, frost, side * (width/2 - .04), .021, 0);
    a.box(width, .009, .07, frost, 0, .021, side*.86);
  }
  a.box(width, .13, .09, blue, 0, -.062, .965, .023);
  a.box(width, .04, .115, frost, 0, .005, .963, .018);
  for (let x = -.5*width+.25, i = 0; x < width*.5-.2; x += .48, i++) {
    const length = [.11, .27, .16, .38, .23][i%5];
    a.add(new T.ConeGeometry(.095, length, 5).rotateX(Math.PI), i%2 ? frost : 0x91dcfc, x, -.1-length/2, .988);
  }
  for (let x = -.5*width+.62, i = 0; x < width*.5-.56; x += 1.36, i++) {
    const length = [1.56, .86, 1.26, 1.49][i%4], z = [0, -.3, .16, 0][i%4];
    a.add(new T.BoxGeometry(i%2 ? .12 : .34, .004, length).rotateY(-.48), 0xb7efff, x, .022, z);
    a.add(new T.BoxGeometry(.048, .004, length*.76).rotateY(-.48), 0xffffff, x+.23, .022, z);
    // Shallow, crossing blade marks near the edge facing the audience.
    a.add(new T.BoxGeometry(.9, .004, .042).rotateY(i%2 ? .21 : -.13), frost, x, .027, .51);
    a.add(new T.BoxGeometry(.42, .004, .035).rotateY(-.42), blue, x+.1, .027, -.52);
  }
  const ice = a.mesh('ice');
  // A single front layer lets roof shadows show through without a transmission pass.
  const glaze = new T.Mesh(new RoundedBoxGeometry(width, .065, 1.82, 1, .025),
    new T.MeshStandardMaterial({ color: 0x46c5fa, roughness: .23, transparent: true, opacity: .79, depthWrite: false }));
  glaze.position.y = -.014;
  glaze.receiveShadow = true;
  ice.add(glaze);
  return ice;
}

export const blocksLeft = (hits: number, total: number) => Math.ceil(12 * Math.max(0, total - hits) / total);

function placeBlock(block: T.Mesh, k: number, t = 0) {
  const row = Math.floor(k/3), column = k%3;
  block.position.set((row%2 ? .05 : -.05) + t*(.82 + .19*column),
    .21 + row*.42 + 1.85*t - 2*t*t, (column-1)*(.58+.47*t));
  block.rotation.set(t*(column-1)*3, 0, -t*(3+column));
  block.scale.setScalar(1-t*t);
}

export function snowBlock(k: number) {
  const row = Math.floor(k/3);
  const a = new Assembly();
  a.box(.42, .41, .559, row%2 ? 0xc2e1f3 : 0xaed4ee, 0, 0, 0, .066);
  a.box(.42, .116, .558, SNOW, 0, .152, 0, .05);
  const block = a.mesh('snow block');
  placeBlock(block, k);
  block.castShadow = true;
  const fracture = new Assembly();
  for (const side of [-1, 1]) {
    const angle = side * (k%2 ? .57 : -.57);
    fracture.add(new T.BoxGeometry(.039, .18, .01).rotateZ(angle), 0x37628e, .015, .034+side*.07, .281);
    fracture.add(new T.BoxGeometry(.01, .18, .039).rotateX(angle), 0x37628e, -.212, .034+side*.07, 0);
  }
  const crack = fracture.mesh('fracture');
  crack.visible = false;
  block.add(crack);
  return { block, crack, brokenAt: -1 };
}

export type SnowBlock = ReturnType<typeof snowBlock>;

/** Lost blocks tumble outward once. A late spectator skips old impacts. */
export function updateWall(blocks: SnowBlock[], left: number, now: number, impact?: number) {
  blocks.forEach((part, k) => {
    const { block, crack } = part;
    if (k < left) {
      if (part.brokenAt >= 0) placeBlock(block, k);
      part.brokenAt = -1;
      block.visible = true;
      crack.visible = left < blocks.length && k >= left - 3;
      return;
    }
    if (part.brokenAt < 0) part.brokenAt = impact ?? 0;
    if (!block.visible) return;
    const t = Math.min(1, Math.max(0, (now-part.brokenAt)/430));
    block.visible = part.brokenAt > 0 && t < 1;
    if (!block.visible) return;
    placeBlock(block, k, t);
  });
}
