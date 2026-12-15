import * as THREE from 'three';

/** A one-shot landing reaction. Use the last downward speed before the room clears vz. */
export class Suspension {
  private falling: number | null = null;
  private landed = -Infinity;
  impact = 0;

  step(now: number, verticalSpeed: number | null) {
    const touchdown = verticalSpeed === null && this.falling !== null;
    if (touchdown) {
      this.impact = Math.min(1, .38 + Math.max(0, -this.falling!) / 14);
      this.landed = now;
    }
    this.falling = verticalSpeed;
    const age = now - this.landed;
    return { burst: touchdown ? this.impact : 0, compress: verticalSpeed === null && age >= 0 && age < 95 + 95 * this.impact };
  }
}

/** Estimate the snow plane in course space. Sample back from a drop while the board
 * is still on the takeoff. A discontinuity ahead must never tip the nose into the lip. */
export function snowAngles(back: number, centre: number, front: number, across: number) {
  const downhill = Math.abs(front + back - 2 * centre) > .58 ? centre - back : (front - back) / 2;
  return { pitch: Math.atan(downhill), bank: Math.atan(across / Math.hypot(1, downhill)) };
}

/** Reserve headroom for the highest jumper without pulling other panels back. */
export const jumpRoom = (height: number) => Math.min(4.5, Math.max(0, height - .75) * .83);

/** One dynamic mesh per rider. Each point owns its timestamp and the link to its predecessor. */
export class SnowTrack {
  private points: { x: number; y: number; z: number; dx: number; dy: number; dz: number; time: number; link: boolean }[] = [];
  private last = -Infinity;
  private broken = true;
  readonly mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicMaterial>;

  constructor() {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(180 * 3), 3));
    g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(180 * 4).fill(1), 4));
    g.setIndex(new THREE.BufferAttribute(new Uint16Array(89 * 6), 1));
    g.setDrawRange(0, 0);
    this.mesh = new THREE.Mesh(g, new THREE.MeshBasicMaterial({
      color: 0x8faed3, vertexColors: true, side: THREE.DoubleSide, transparent: true, depthWrite: false,
    }));
    this.mesh.frustumCulled = false;
  }

  clear() {
    this.points.length = 0;
    this.broken = true;
    this.mesh.geometry.setDrawRange(0, 0);
  }

  step(now: number, s: number, grounded: boolean, p: THREE.Vector3, dir: number, bank: number, width: number) {
    const pts = this.points;
    while (pts.length && now - pts[0].time >= 2400) pts.shift();
    if (!grounded) this.broken = true;
    else if (this.broken || s - this.last > .55) {
      if (pts.length === 90) pts.shift();
      pts.push({ x: p.x, y: p.y + .07, z: p.z, dx: Math.cos(dir) * width, dy: bank * width,
        dz: Math.sin(dir) * width, time: now, link: !this.broken && s - this.last < 5 });
      this.last = s;
      this.broken = false;
    }
    const g = this.mesh.geometry, position = g.getAttribute('position'), color = g.getAttribute('color'), indices = g.index!;
    let count = 0;
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i], k = i * 2;
      position.setXYZ(k, a.x - a.dx, a.y - a.dy, a.z - a.dz);
      position.setXYZ(k + 1, a.x + a.dx, a.y + a.dy, a.z + a.dz);
      const opacity = .52 * Math.max(0, 1 - (now - a.time) / 2400);
      color.setW(k, opacity); color.setW(k + 1, opacity);
      if (i && a.link) {
        indices.setX(count, k - 2); indices.setX(count + 1, k); indices.setX(count + 2, k - 1);
        indices.setX(count + 3, k - 1); indices.setX(count + 4, k); indices.setX(count + 5, k + 1);
        count += 6;
      }
    }
    position.needsUpdate = color.needsUpdate = indices.needsUpdate = true;
    g.setDrawRange(0, count);
  }
}
