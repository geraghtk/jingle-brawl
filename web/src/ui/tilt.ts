// Steering by tilting the phone. The reading is turned into a steer level, -3 to 3, with a little give between
// levels so a hand that shakes does not flicker between two. Where tilt cannot be had (the page is not secure, the
// phone has no sensor, permission is refused, nothing arrives), it says so and the game shows a slider instead.
// One reader for the page: the wardrobe before a race switches it on (a tap, which an iPhone asks for), the race uses it.

/** Degrees of lean at which levels 1, 2 and 3 begin, and the give before a level is let go of. */
export const TILT_AT = [6, 14, 25], TILT_GIVE = 2;
/** The level for a lean of `deg` degrees (right is positive), given the level before. */
export function tiltLevel(deg: number, was = 0): number {
  const size = Math.abs(deg), sign = Math.sign(deg);
  let level = size >= TILT_AT[2] ? 3 : size >= TILT_AT[1] ? 2 : size >= TILT_AT[0] ? 1 : 0;
  // (hold the level it had until the lean is clearly past the line)
  const had = Math.sign(was) === sign || was === 0 ? Math.abs(was) : 0;
  if (had > level && had >= 1 && size >= TILT_AT[had - 1] - TILT_GIVE) level = had;
  if (had < level && had >= 0 && size < TILT_AT[level - 1] + TILT_GIVE && level - had === 1) level = had;
  return level ? sign * level : 0;
}
/** How far the phone leans left or right, in degrees, whichever way up it is held (`angle`: the screen's rotation). */
export function rollOf(e: { beta: number | null; gamma: number | null }, angle: number): number | null {
  if (e.beta == null || e.gamma == null) return null;
  const a = ((Math.round(angle / 90) * 90) % 360 + 360) % 360;
  return a === 90 ? e.beta : a === 270 ? -e.beta : a === 180 ? -e.gamma : e.gamma;
}

export type TiltState = 'off' | 'asking' | 'on' | 'tap' | 'none';
export type TiltWhy = '' | 'insecure' | 'no-sensor' | 'refused' | 'silent';
interface Reader { state: TiltState; why: TiltWhy; level: number; deg: number }
const reader: Reader = { state: 'off', why: '', level: 0, deg: 0 };
const heard = new Set<() => void>();
const tell = () => heard.forEach((f) => f());
let neutral: number | null = null, firsts: number[] = [], listening = false, waitTimer = 0;

function onTilt(e: DeviceOrientationEvent) {
  const roll = rollOf(e, (screen.orientation?.angle ?? (window as { orientation?: number }).orientation ?? 0) as number);
  if (roll == null) return;
  if (neutral == null) {
    // how the phone is held at the start is "straight" (within reason)
    firsts.push(roll);
    if (firsts.length < 6) return;
    neutral = Math.max(-12, Math.min(12, [...firsts].sort((a, b) => a - b)[3]));
  }
  window.clearTimeout(waitTimer);
  const deg = roll - neutral, level = tiltLevel(deg, reader.level);
  const changed = level !== reader.level || reader.state !== 'on' || Math.abs(deg - reader.deg) > 1.5;
  reader.deg = deg; reader.level = level; reader.state = 'on'; reader.why = '';
  if (changed) tell();
}
function listen() {
  if (listening) return;
  listening = true;
  window.addEventListener('deviceorientation', onTilt);
  // a phone that says it has the sensor and then sends nothing: the slider
  waitTimer = window.setTimeout(() => { if (reader.state !== 'on') { reader.state = 'none'; reader.why = 'silent'; tell(); } }, 1200);
}

/** Switch tilt on. `fromTap`: this is inside a tap (an iPhone gives permission only then). */
export async function startTilt(fromTap = false): Promise<TiltState> {
  if (reader.state === 'on') return 'on';
  const DOE = (window as { DeviceOrientationEvent?: { requestPermission?: () => Promise<string> } }).DeviceOrientationEvent;
  if (!window.isSecureContext) { reader.state = 'none'; reader.why = 'insecure'; tell(); return 'none'; }
  if (!DOE) { reader.state = 'none'; reader.why = 'no-sensor'; tell(); return 'none'; }
  if (typeof DOE.requestPermission === 'function') {
    if (!fromTap) { reader.state = 'tap'; tell(); return 'tap'; }
    reader.state = 'asking'; tell();
    try {
      if ((await DOE.requestPermission()) !== 'granted') { reader.state = 'none'; reader.why = 'refused'; tell(); return 'none'; }
    } catch { reader.state = 'none'; reader.why = 'refused'; tell(); return 'none'; }
  }
  reader.state = 'asking';
  listen();
  tell();
  return reader.state;
}
/** Take "straight" again from how the phone is held now. */
export function recentreTilt() { neutral = null; firsts = []; reader.level = 0; tell(); }
export const tiltNow = (): Readonly<Reader> => reader;
export function onTiltChange(f: () => void): () => void { heard.add(f); return () => { heard.delete(f); }; }
export const TILT_WHY: Record<TiltWhy, string> = {
  '': '', insecure: 'Tilt needs a secure page, so here it is the slider.', 'no-sensor': 'This device has no tilt sensor, so it is the slider.',
  refused: 'Tilt was not allowed, so it is the slider.', silent: 'No tilt came from this device, so it is the slider.',
};
