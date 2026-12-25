// The duel wheel's picture as numbers: where each slice, peg, label and icon goes for any number of options,
// in the SVG's own units (the wheel's outer rim is radius 100), so it is exact at any size. Pure (no DOM).
//
// Labels are set for where the wheel comes to rest (known from the moment it is spun), so with the wheel
// stopped every name reads left to right, like a printed prize wheel; nobody reads them mid-spin. Few options
// (up to ARC_MAX) have their name along an arc near the rim, the icon toward the hub; a slice that rests in the
// lower half has its arc turned over (tops of the letters toward the hub). More options are too narrow for that:
// the name runs along the slice, rim to hub in the left half and hub to rim in the right. No name is ever cut:
// it takes two lines, then smaller type; if any name on the wheel cannot fit even then, every slice shows its
// icon alone (a wheel half named, half not, reads as a mistake) and the result under the wheel names them.
// Every label on a wheel is set at one size, as the names in a row are (docs/DESIGN.md).
import { nameWidth, nameWords } from './nameFit';
import { ICONS } from './icons';
import type { DuelApp, DuelGameOption } from '../core/duelgame';
import { duelAppInfo } from '../core/duelgame';

/** The rim picture's hole, as a share of its outer radius (web/public/art/wheel/rim.json). */
export const RIM_HOLE = 0.7861;
export const RIM_R = 100;
/** The slices run a hair under the rim's inner edge, so no gap shows between them. */
export const SLICE_R = RIM_R * RIM_HOLE + 1.2;
export const CAP_R = 13.5;
export const PEG_R = RIM_R * RIM_HOLE - 3.8;
export const PEG_SIZE = 2.1;
/** The pointer's tip reaches into the slices past the pegs' ring, so a peg passing catches it. */
export const POINTER_TIP = -71.5;
/** The whole picture's box (the pointer stands above the rim, the hard shadow falls right and down). */
export const VIEW = { x: -104, y: -111, w: 208, h: 217 };

/** Few enough options for names along an arc. */
export const ARC_MAX = 6;
/** One letter in the display face at 700 is about this many ems wide, on average (a little over nameFit's 0.54, to be safe). */
const EM = 0.58;
const LINE = 1.1;
/** Labels stay inside the pegs and clear of the hub. */
const OUTER = PEG_R - 3.4, INNER = CAP_R + 3.5;

export type LabelMode = 'arc' | 'radial';
export interface SliceLayout {
  index: number;
  /** Degrees clockwise from the top, at rest. */
  start: number; end: number; mid: number;
  /** The name as set (one or two lines, in reading order), or none: the icon alone. */
  lines: string[];
  /** Turned over so it reads left to right at rest (arc: tops toward the hub; radial: hub to rim). */
  flip: boolean;
}
export interface WheelLayout {
  n: number; seg: number;
  mode: LabelMode;
  /** Shared by every label (SVG units). */
  fontSize: number;
  /** Arc: the baseline radius of each line, outermost first, for one-line and two-line names. */
  arcRadii: { 1: number[]; 2: number[] };
  /** Radial: where a name starts (the rim end); it runs toward the hub. */
  radialStart: number;
  /** Radial: how far toward the hub a name may run (the icon is beyond it); a name is centred between the two. */
  radialInner: number;
  /** The icon: its centre's radius and its size (a square), for a slice with a name and for one with none. */
  icon: { r: number; size: number };
  iconAlone: { r: number; size: number };
  slices: SliceLayout[];
}

const rad = (deg: number) => (deg * Math.PI) / 180;
/** How wide a line sets, in SVG units at `fs`. */
export const lineWidth = (s: string, fs: number) => nameWidth(s) * EM * fs;
/** The width of a chord across the slice at radius r. */
const chord = (r: number, seg: number) => 2 * r * Math.sin(rad(Math.min(seg, 180) / 2));

/** A name in one line, or in the two lines that set narrowest (broken between words only). */
export function splits(name: string): string[][] {
  const words = nameWords(name);
  const join = (ws: string[]) => ws.reduce((s, w) => (s && !s.endsWith('-') ? `${s} ${w}` : `${s}${w}`), '');
  const out: string[][] = [[join(words)]];
  let best: string[] | null = null, bestW = Infinity;
  for (let k = 1; k < words.length; k++) {
    const two = [join(words.slice(0, k)), join(words.slice(k))];
    const w = Math.max(...two.map((l) => nameWidth(l)));
    if (w < bestW) { best = two; bestW = w; }
  }
  if (best) out.push(best);
  return out;
}

// ---- arc labels ----
function arcRadii(fs: number) {
  const first = OUTER - fs * 0.74 - 1.5;            // (a little below the pointer's tip, which hangs over the winner)
  return { 1: [first], 2: [first, first - fs * LINE] };
}
/** The arc a line may use at radius r: the slice less a margin each side (and never more than a third of the wheel). */
const arcRoom = (r: number, seg: number) => r * rad(Math.min(seg, 120)) * 0.84 - 3;
function arcIcon(fs: number, lines: number, seg: number) {
  const bottom = arcRadii(fs)[lines as 1 | 2].at(-1)! - fs * 0.42;
  const room = bottom - INNER - 1.5;
  const size = Math.min(room, seg >= 180 ? 40 : 30, seg >= 180 ? 40 : chord(INNER + room / 2, seg) * 0.8);
  return { r: INNER + room / 2 + 0.5, size: Math.max(0, size) };
}
function arcFits(lines: string[], fs: number, seg: number): boolean {
  const radii = arcRadii(fs)[lines.length as 1 | 2];
  // either line may take the inner arc (a label turned over at rest reads its first line nearer the hub)
  const room = Math.min(...radii.map((r) => arcRoom(r, seg)));
  if (lines.some((l) => lineWidth(l, fs) > room)) return false;
  return arcIcon(fs, lines.length, seg).size >= 9;            // and room left for the icon under it
}

// ---- radial labels ----
/** A radial name runs down the slice's middle, clear of the pegs (they sit on the edges), so it may start nearer the rim. */
const RADIAL_OUTER = SLICE_R - 2.6;
/** Its icon sits at the hub end, where the slice is too narrow for type anyway; `most` is less where a long name needs the room. */
function radialIcon(seg: number, most = ICON_MAX) {
  let size = most;
  for (; size > 5; size -= 0.25) if (size <= chord(INNER + 1 + size * 0.5, seg) * 0.74) break;
  // smaller than this, a ring of icons round the hub reads as specks: the names alone (and no room kept for them)
  return size < ICON_MIN ? { r: INNER, size: 0 } : { r: INNER + 1 + size / 2, size };
}
const ICON_MIN = 8, ICON_MAX = 14;
const radialStart = () => RADIAL_OUTER;
const radialEnd = (seg: number, most?: number) => { const ic = radialIcon(seg, most); return ic.size ? ic.r + ic.size / 2 + 2 : INNER + 1; };
function radialFits(lines: string[], fs: number, seg: number, most?: number): boolean {
  const len = Math.max(...lines.map((l) => lineWidth(l, fs)));
  const inner = RADIAL_OUTER - len;
  if (inner < radialEnd(seg, most)) return false;
  // the lines stack across the slice, which narrows toward the hub: measured where the name ends
  return lines.length * fs * LINE <= chord(inner, seg) * 0.93;
}

/** The largest size (down to `floor`) at which a name fits, and its lines; null if it cannot fit even then. */
function fitOne(name: string, seg: number, mode: LabelMode, max: number, floor: number, most?: number): { fs: number; lines: string[] } | null {
  const fits = mode === 'arc' ? arcFits : radialFits;
  for (let fs = max; ; fs = Math.max(floor, fs - 0.25)) {
    for (const lines of splits(name)) if (fits(lines, fs, seg, most)) return { fs, lines };
    if (fs <= floor) return null;
  }
}

/** The wheel for these option names. `px` is how wide it is drawn on screen: type is never set below
 *  `minPx` there (a name that would need smaller shows its icon alone). */
export function wheelLayout(names: string[], opts: { px?: number; minPx?: number; rest?: number; iconsOnly?: boolean } = {}): WheelLayout {
  const n = Math.max(1, names.length);
  const seg = 360 / n;
  const mode: LabelMode = n <= ARC_MAX ? 'arc' : 'radial';
  const unitPx = (opts.px ?? 300) / VIEW.w;
  const floor = Math.max(4, (opts.minPx ?? 9) / unitPx);
  const max = mode === 'arc' ? (n <= 2 ? 15 : n <= 4 ? 12.5 : 10.5) : n <= 9 ? 8.6 : n <= 12 ? 7.4 : 6.4;
  // one size for every label: the one the hardest name needs (one that cannot fit at all does not set it)
  const fitAll = (most?: number) => names.map((nm) => fitOne(nm || '?', seg, mode, max, Math.min(floor, max), most));
  let most: number = ICON_MAX, fitted = fitAll(most);
  // a name too long at the smallest type: smaller icons before no names
  while (mode === 'radial' && most > ICON_MIN && fitted.some((f) => !f)) fitted = fitAll(most -= 1);
  if (fitted.some((f) => !f)) fitted = fitAll(most = ICON_MAX);
  const sizes = fitted.filter((f): f is NonNullable<typeof f> => !!f).map((f) => f.fs);
  const fs = sizes.length ? Math.min(...sizes) : Math.min(floor, max);
  const fits = mode === 'arc' ? arcFits : radialFits;
  const named = !opts.iconsOnly && fitted.every((f) => !!f);
  const slices = names.map((nm, i) => {
    const lines = named ? splits(nm || '?').find((ls) => fits(ls, fs, seg, most)) ?? fitted[i]!.lines : [];
    const mid = (i + 0.5) * seg;
    return { index: i, start: i * seg, end: (i + 1) * seg, mid, lines, flip: flipAt(mode, mod(mid + (opts.rest ?? 0), 360)) };
  });
  const rows = Math.max(1, ...slices.map((s) => s.lines.length));
  const icon = mode === 'arc' ? arcIcon(fs, rows, seg) : radialIcon(seg, most);
  const alone = mode === 'arc'
    ? { r: (INNER + OUTER) / 2 + 4, size: Math.min(30, (OUTER - INNER) * 0.62, seg >= 180 ? 30 : chord((INNER + OUTER) / 2, seg) * 0.6) }
    : { r: RADIAL_OUTER - Math.min(22, chord(RADIAL_OUTER - 13, seg) * 0.76) / 2 - 2, size: Math.min(22, chord(RADIAL_OUTER - 13, seg) * 0.76) };
  return { n, seg, mode, fontSize: fs, arcRadii: arcRadii(fs), radialStart: radialStart(), radialInner: radialEnd(seg, most), icon, iconAlone: alone, slices };
}

const mod = (a: number, m: number) => ((a % m) + m) % m;
/** Does a label whose slice rests at `world` degrees (clockwise from the top) need turning over to read left to right? */
function flipAt(mode: LabelMode, world: number): boolean {
  return mode === 'arc' ? Math.cos(rad(world)) < -1e-9 : Math.sin(rad(world)) > 1e-9;
}
/** Which way a label reads on the screen (a unit vector, x right, y down), its slice resting at `world` degrees. */
export function labelDirection(mode: LabelMode, flip: boolean, world: number): [number, number] {
  const [c, s] = [Math.cos(rad(world)), Math.sin(rad(world))];
  const d: [number, number] = mode === 'arc' ? [c, s] : [-s, c];      // arc: along the travel; radial: rim to hub
  return flip ? [-d[0], -d[1]] : d;
}

// ---- colours ----
/** The Frost tokens the slices are painted in (web/src/ui/frost.css): pink, green, gold, blue. */
export const SLICE_COLORS = ['#ff3366', '#18b88a', '#ffc53d', '#38b6e6'] as const;
export const INK = '#0d1018';

/** A colour per slice, no two neighbours alike (the last slice touches the first), for any count. */
export function sliceColors(n: number): string[] {
  const out: string[] = [];
  for (let i = 0; i < n; i++) {
    const avoid = new Set([out[i - 1], i === n - 1 && n > 1 ? out[0] : undefined]);
    const pick = [SLICE_COLORS[i % SLICE_COLORS.length], ...SLICE_COLORS].find((c) => !avoid.has(c))!;
    out.push(pick);
  }
  return out;
}

/** Contrast between two colours (WCAG). Every slice colour takes ink type at better than 5 to 1. */
export function contrast(a: string, b: string): number {
  const lum = (hex: string) => {
    const [r, g, bl] = [1, 3, 5].map((k) => parseInt(hex.slice(k, k + 2), 16) / 255).map((c) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));
    return 0.2126 * r + 0.7152 * g + 0.0722 * bl;
  };
  const [x, y] = [lum(a), lum(b)].sort((p, q) => q - p);
  return (x + 0.05) / (y + 0.05);
}

/** A colour mixed toward another (for a slice's highlight and its shade). */
export function mix(a: string, b: string, k: number): string {
  const c = (hex: string, i: number) => parseInt(hex.slice(1 + 2 * i, 3 + 2 * i), 16);
  return `#${[0, 1, 2].map((i) => Math.round(c(a, i) * (1 - k) + c(b, i) * k).toString(16).padStart(2, '0')).join('')}`;
}

// ---- icons ----
/** The sticker pictures for the games that have none in the icon set. */
const APP_ART: Record<string, string> = {
  pass_the_gremlin: 'art/gremlin/calm.webp',
  elf_tower_wars: 'art/village/defenders/elf.png',
  nutcracker_knockout: 'art/icons/knockout.webp',
  mecha_santa: 'art/icons/mecha.webp',
  gift_conveyor: 'art/icons/conveyor.webp',
};
/** A room duel's picture, by a word in what it is called (the first that matches). */
export const ROOM_ART: [RegExp, string][] = [
  [/\b(rock|paper|scissors)/i, 'rps'],
  [/\bthumb/i, 'thumb'],
  [/\b(arm|wrestl|strength)/i, 'arm'],
  [/\b(rhyme|rap|sing|song|battle|joke|story|riddle)/i, 'mic'],
  [/\b(star|stare|blink)/i, 'eye'],
  [/\b(odd|even|dice|roll)/i, 'dice'],
  [/\b(coin|toss|flip)/i, 'chip'],
];
/** Any other room duel (the plain duel sticker is crossed candy canes, which read as a placeholder). */
export const ROOM_FALLBACK = 'art/icons/target.webp';

/** The picture a slice shows for an option (a path under the site's root). */
export function wheelIcon(o: Pick<DuelGameOption, 'name' | 'kind'> & { app?: DuelApp }): string {
  if (o.kind === 'app' && o.app) {
    if (APP_ART[o.app]) return APP_ART[o.app];
    const emoji = duelAppInfo(o.app)?.emoji;
    const icon = emoji ? (ICONS as Record<string, string>)[emoji] : undefined;
    return `art/icons/${icon ?? 'party'}.webp`;
  }
  const hit = ROOM_ART.find(([re]) => re.test(o.name));
  return hit ? `art/icons/${hit[1]}.webp` : ROOM_FALLBACK;
}
