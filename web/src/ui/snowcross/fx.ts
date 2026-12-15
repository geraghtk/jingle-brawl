// North Pole Snowboard Cross, the picture's numbers that are not three.js: which riders share a panel and where the
// panels are, the places on the plates, the bibs of a heat, and what the riders wear. Kept apart from the scene so they can be tested without a canvas.
import { DEFAULT_LOOK, RIDER_KINDS, snowcrossView } from '../../core/minigames/snowcross/view';
import type { RiderLook } from '../../core/minigames/snowcross/view';

/** Deal the default bots different silhouettes in first-round order. Use the same outfit
 * for the briefing and every later heat, even after a bot changes lanes. */
export function dressedView(raw: unknown, players?: Record<string, { isBot?: boolean }>) {
  const v = snowcrossView(raw);
  const first = v.event?.rounds[0]?.heats.flatMap(h => h.riders) ?? v.order;
  const kinds = new Map(first.filter(id => players?.[id]?.isBot)
    .map((id, i) => [id, RIDER_KINDS[(i + 1) % RIDER_KINDS.length]]));
  const dress = (id: string, look: RiderLook) => {
    const kind = kinds.get(id);
    return kind && (Object.keys(DEFAULT_LOOK) as (keyof RiderLook)[]).every(k => look[k] === DEFAULT_LOOK[k])
      ? { ...look, kind } : look;
  };
  v.looks = v.looks.map((look, i) => dress(v.order[i], look));
  if (v.event) for (const [id, look] of Object.entries(v.event.allLooks)) v.event.allLooks[id] = dress(id, look);
  return v;
}

/** Too far apart along the hill for one camera: two riders split past `SPLIT_AT` metres and join again under
 *  `JOIN_AT`. `gap` is the distance between them. (A field is cut into packs by the same two numbers: `packsFor`.) */
export const SPLIT_AT = 30, JOIN_AT = 20;
export function splitFor(gap: number, wasSplit: boolean): boolean {
  return Math.abs(gap) > (wasSplit ? JOIN_AT : SPLIT_AT);
}
/** From the rider furthest down the hill to the one furthest up it, in metres. */
export const spreadOf = (s: readonly number[]): number => (s.length ? Math.max(...s) - Math.min(...s) : 0);

/** The picture splits by pack, not by rider: riders near each other along the hill share a panel. `s` is each
 *  rider's distance down the course (by index on the hill), `prev` the packs of the frame before (null: everyone
 *  together, as in the gate), `done` who is over the line. Front pack first, each pack's riders in lane order.
 *
 *  A pack is a run of the race order in which every two riders are within reach of each other: `SPLIT_AT` metres
 *  for two who shared a pack in `prev`, `JOIN_AT` for two who did not (the split's own hysteresis, for every pair).
 *  So a pack is never longer than one camera holds, however many riders string out behind each other. Of the ways
 *  to cut the field that way it takes the one with the fewest packs, then the one that keeps the most riders
 *  together who were together, then the tightest. Riders over the line stand as one pack (they glide to a stop
 *  among the stands, a few metres apart). With two riders this is `splitFor`: one pack or two, at 30 m and 20 m.
 *  `reach` is those two distances: a field of three or four is given `PACK_REACH`, a little more, since a pack's
 *  camera stands back for its riders and a panel fewer is worth a longer pack.
 *
 *  Packs are runs of the race order, so the panels are in race order too (`panelsFor`): the leaders are always on
 *  the left. Two packs cannot change order without merging first: to pass, a rider has to draw level with the
 *  rider ahead, and riders that near are one pack. A panel never swaps sides. */
export const PACK_REACH = { split: 40, join: 28 };
export function packsFor(s: readonly number[], prev: readonly (readonly number[])[] | null, done?: readonly boolean[], reach: { split: number; join: number } = { split: SPLIT_AT, join: JOIN_AT }): number[][] {
  const n = s.length;
  if (!n) return [];
  const order = s.map((_, i) => i).sort((a, b) => s[b] - s[a] || a - b);
  const was = (a: number, b: number) => !prev || prev.some((p) => p.includes(a) && p.includes(b));
  const near = (a: number, b: number) => (!!done?.[a] && !!done?.[b]) || Math.abs(s[a] - s[b]) <= (was(a, b) ? reach.split : reach.join);
  let best: { runs: number[][]; kept: number; span: number } | null = null;
  // (every way to cut the race order: a bit a place between two neighbours; four riders have eight)
  for (let cuts = 0; cuts < 1 << (n - 1); cuts++) {
    const runs: number[][] = [[order[0]]];
    for (let k = 1; k < n; k++) { if (cuts & (1 << (k - 1))) runs.push([order[k]]); else runs[runs.length - 1].push(order[k]); }
    if (!runs.every((run) => run.every((a, i) => run.every((b, j) => j <= i || near(a, b))))) continue;
    let kept = 0, span = 0;
    for (const run of runs) {
      span += s[run[0]] - s[run[run.length - 1]];
      if (prev) run.forEach((a, i) => run.forEach((b, j) => { if (j > i && was(a, b)) kept++; }));
    }
    if (!best || runs.length < best.runs.length || (runs.length === best.runs.length && (kept > best.kept || (kept === best.kept && span < best.span - 1e-9)))) best = { runs, kept, span };
  }
  return best!.runs.map((run) => [...run].sort((a, b) => a - b));
}
/** The rider at the back of a pack: the one its camera stands behind (level riders: the higher lane). */
export function rearOf(pack: readonly number[], s: readonly number[]): number {
  return pack.reduce((back, i) => (s[i] <= s[back] ? i : back), pack[0]);
}
/** When the packs change, whose camera a new pack starts from: the pack of the frame before that stood behind the
 *  same rear rider (its camera is already where this one belongs, and eases the rest of the way). -1: nobody's,
 *  so the pack's camera starts in its own place (the riders who pulled away get a picture that is theirs at once). */
export function heirOf(pack: readonly number[], s: readonly number[], prev: readonly (readonly number[])[]): number {
  const rear = rearOf(pack, s);
  return prev.findIndex((p) => p.length > 0 && rearOf(p, s) === rear);
}
/** The packs as they are drawn: a pack its camera cannot hold from edge to edge (`held` false) is drawn a panel a
 *  rider, in lane order, in that pack's place. */
export function drawnPacks(packs: readonly (readonly number[])[], held: readonly boolean[]): number[][] {
  return packs.flatMap((p, k) => (held[k] === false && p.length > 1 ? p.map((i) => [i]) : [[...p]]));
}
/** One word for a set of packs: the same packs, the same word. */
export const packsKey = (packs: readonly (readonly number[])[]): string => packs.map((p) => p.join('.')).join('|');

/** A panel of the picture, as fractions of it from the top left. */
export interface Pane { x: number; y: number; w: number; h: number }
/** Where each pack's panel is, in race order (the leading pack first): one pack has the whole picture, two the
 *  left and right halves, three have three upright strips, four a 2 by 2 grid (first and second above, third and
 *  fourth below). */
export function panelsFor(packs: number): Pane[] {
  const n = Math.max(1, Math.min(4, Math.round(packs) || 1));
  if (n === 4) return [0, 1, 2, 3].map((i) => ({ x: (i % 2) / 2, y: Math.floor(i / 2) / 2, w: 0.5, h: 0.5 }));
  return Array.from({ length: n }, (_, i) => ({ x: i / n, y: 0, w: 1 / n, h: 1 }));
}

/** A panel as it is drawn: where it is, and the riders in it (by index on the hill; one rider: their own panel). */
export interface PackPane extends Pane { riders: number[] }

/** Bottom-centred labels in stage pixels. A higher lane index yields to a lower one,
 * so riders trading places don't swap rows at every crossing. Include jump grades. */
export interface TagBox { x: number; y: number; w: number; h: number }
export function packTags(pane: Pane, labels: TagBox[], width: number, height: number): TagBox[] {
  const gap = Math.max(2, height * 0.009);
  const placed: TagBox[] = [];
  const top = Math.max(pane.y + 0.01, 0.16) * height;
  const bottom = Math.min(pane.y + pane.h - 0.01, 0.9) * height;
  for (const label of labels) {
    const { w, h } = label;
    const x = Math.max(pane.x * width + w / 2 + gap, Math.min(label.x, (pane.x + pane.w) * width - w / 2 - gap));
    const y = Math.max(top + h, Math.min(label.y, bottom));
    const near = placed.filter(p => Math.abs(p.x - x) < (w + p.w) / 2 + gap);
    const rows = [y, ...near.map(p => p.y - p.h - gap), ...near.map(p => p.y + gap + h)];
    const fits = rows.filter(r => r >= top + h && r <= bottom &&
      near.every(p => r <= p.y - p.h - gap + 0.01 || r >= p.y + gap + h - 0.01));
    // Prefer leaving the riders' heads clear.
    const cost = (r: number) => r > y ? 4 * (r - y) : y - r;
    placed.push({ x, y: fits.sort((a, b) => cost(a) - cost(b))[0] ?? y, w, h });
  }
  return placed;
}
/** The panels of one frame, in order: what the scene draws the hill into and what the stage draws the edges of.
 *  One list for both, so the two can never disagree: the packs by distance (`packsFor`), with any pack its camera
 *  cannot hold (`held` false) let go into a panel a rider (`drawnPacks`), each in its rectangle (`panelsFor`). */
export function drawnPanes(packs: readonly (readonly number[])[], held: readonly boolean[]): PackPane[] {
  const drawn = drawnPacks(packs, held), at = panelsFor(drawn.length);
  return drawn.slice(0, at.length).map((riders, k) => ({ ...at[k], riders }));
}
/** One word for a frame's panels: the same panels, the same word. */
export const panesKey = (panes: readonly PackPane[]): string => packsKey(panes.map((p) => p.riders));

/** How near the edge of a pack's picture a rider may come (1 is the edge itself) before that pack is drawn a panel
 *  a rider, and how far inside they must all be again before they share one. */
export const EDGE_OUT = 0.9, EDGE_IN = 0.7;
/** Does one camera hold every rider? `seen` is each rider through that camera (-1 to 1 across and down; `behind`
 *  when the camera has passed them). Sticky both ways, so a rider on the edge does not flicker the picture. */
export function holdsAll(seen: readonly { x: number; y: number; behind?: boolean }[], held: boolean): boolean {
  const edge = held ? EDGE_OUT : EDGE_IN;
  return seen.every((p) => !p.behind && Math.abs(p.x) <= edge && Math.abs(p.y) <= edge);
}
/** How much further back a pack's camera stands, in metres: enough to hold a pack `width` metres across (its
 *  middle `mid` metres off the centre line) with room at both edges, in a picture of this `aspect` (a panel is
 *  narrower than the whole picture). `lens` is the camera's narrowest angle of view in degrees, top to bottom.
 *  Nothing for a narrow pack; never more than `ROOM_MAX` (past that the pack is drawn a panel a rider). */
export const ROOM_MAX = 14;
export function chaseRoom(width: number, mid: number, spread: number, aspect: number, lens = 50): number {
  const need = Math.max(0, width) / 2 + Math.abs(mid) * 0.45 + 1.6;      // half the pack, the camera's own offset, a rider's width
  const across = Math.tan((lens * Math.PI) / 360) * Math.max(0.5, aspect); // half the picture's width a metre away, at the narrowest lens
  return Math.max(0, Math.min(ROOM_MAX, need / (0.8 * across) - (7.5 + 0.1 * Math.max(0, spread))));
}

/** A panel is narrower than the whole picture, and the course bends: its camera turns to keep its pack near the
 *  middle. `xs` is each of the pack's riders across the camera's picture (-1 to 1); the answer is how far to turn,
 *  in half-pictures (positive: to the right). Nothing while the middle of the pack is within `AIM_IN` of the
 *  centre, less the pack's own half-width: a wide pack is simply centred. */
export const AIM_IN = 0.4;
export function aimShift(xs: readonly number[]): number {
  if (!xs.length) return 0;
  const lo = Math.min(...xs), hi = Math.max(...xs), mid = (lo + hi) / 2, slack = Math.max(0, AIM_IN - (hi - lo) / 2);
  return mid - Math.max(-slack, Math.min(slack, mid));
}

/** A camera that would have a rider of its pack further out than `within` (across or up the picture, 1 is the
 *  edge; a panel: `FIT_IN`) stands further back instead of losing them: by this much (times its distance), and
 *  never by more than `FIT_MOST` in one step. `reach` is the furthest any of the pack is from the middle of the
 *  picture (not a number, or none: a rider the camera has passed). */
export const FIT_IN = 0.72, FIT_MOST = 1.6;
export function fitBack(reach: number, within = FIT_IN): number {
  return Number.isFinite(reach) ? Math.max(1, Math.min(FIT_MOST, reach / within)) : FIT_MOST;
}

/** The bib a lane wears for one heat of the knockout: what tells two team-mates apart on the hill, on the plates,
 *  on the course bar and round a panel. None is a side's colour (ui/teamColors.ts). `ink` is the type on it. */
export interface Bib { name: string; hex: string; ink: string }
export const BIBS: readonly Bib[] = [
  { name: 'gold', hex: '#ffc53d', ink: '#0d1018' },
  { name: 'blue', hex: '#38b6e6', ink: '#0d1018' },
  { name: 'violet', hex: '#8a7bff', ink: '#0d1018' },
  { name: 'ink', hex: '#0d1018', ink: '#ffffff' },
];
export const bibOf = (lane: number): Bib => BIBS[((Math.round(lane) % BIBS.length) + BIBS.length) % BIBS.length];
/** The bib of each rider on the hill: a rider keeps the bib of the lane they were called to (`called`, the heat as
 *  seeded), also when somebody called with them did not start and the lanes on the hill closed up. */
export function bibLanes(order: readonly string[], called: readonly string[]): number[] {
  return order.map((id, i) => { const at = called.indexOf(id); return at >= 0 ? at : i; });
}

/** Riders this near the rider ahead of them are level with them: the gap readout says "Level", the plates and the
 *  phones give them the same place. */
export const LEVEL_M = 1;
/** The place each rider's plate shows (and the phone's pill: one rule for both). Nothing (0) before the gate drops.
 *  Riders over the line are placed by their times, ahead of everyone still riding. On the hill a rider within
 *  `LEVEL_M` of the rider ahead shares that rider's place (so a line of riders each a stride behind the next are
 *  all level); anyone further back has as many ahead of them as there are. */
export function platePlaces(riders: readonly { s: number; done?: number }[], started: boolean): number[] {
  const places = riders.map(() => 0);
  if (!started) return places;
  const home = riders.map((_, i) => i).filter((i) => riders[i].done), out = riders.map((_, i) => i).filter((i) => !riders[i].done);
  for (const i of home) places[i] = 1 + home.filter((j) => riders[j].done! < riders[i].done!).length;
  out.sort((a, b) => riders[b].s - riders[a].s || a - b);
  out.forEach((i, k) => { places[i] = k > 0 && riders[out[k - 1]].s - riders[i].s < LEVEL_M ? places[out[k - 1]] : home.length + k + 1; });
  return places;
}
/** Is this rider in front by themselves? (Riders level for first share the place, and nobody is marked.) */
export const leadsAlone = (places: readonly number[], i: number): boolean => places[i] === 1 && places.filter((p) => p === 1).length === 1;

/** The teams before the start, on the shared screen: how many riders across and how many rows for a side of `n`
 *  (up to 8): one row up to four, two rows above. */
export function lineupGrid(n: number): { cols: number; rows: number } {
  const riders = Math.max(1, Math.round(n) || 1);
  return riders <= 4 ? { cols: riders, rows: 1 } : { cols: Math.ceil(riders / 2), rows: 2 };
}
/** The voice of each lane's sounds on the shared screen: four riders, four pitches. */
export const LANE_PITCH = [1, 0.86, 0.93, 0.8];

export const KIND_NAMES: Record<string, string> = { elf: 'Elf', polar_bear: 'Polar bear', penguin: 'Penguin', snowman: 'Snowman', gingerbread: 'Gingerbread', reindeer: 'Reindeer' };
export const JACKET_NAMES: Record<string, string> = { team: 'Team colour', gold: 'Gold', sky: 'Sky', plum: 'Plum', mint: 'Mint', navy: 'Navy' };
export const BOARD_NAMES: Record<string, string> = { stripe: 'Stripe', flame: 'Flame', star: 'Star', plain: 'Plain' };
export const HAT_NAMES: Record<string, string> = { auto: 'Their own', pom: 'Bobble hat', elf: 'Elf hat', santa: 'Santa hat', tophat: 'Top hat', earmuffs: 'Ear-muffs', helmet: 'Helmet', none: 'No hat' };
export const SCARF_NAMES: Record<string, string> = { auto: 'Their own', striped: 'Striped', plain: 'Plain', bandana: 'Bandana', none: 'No scarf' };
export const GOGGLE_NAMES: Record<string, string> = { auto: 'Their own', classic: 'Classic', visor: 'Visor', star: 'Stars', none: 'No goggles' };
export const JACKET_HEX: Record<string, string> = { gold: '#ffc21a', sky: '#3aa0ff', plum: '#8e44ad', mint: '#7be0c0', navy: '#24324f' };
/** The colour of a rider's jacket: their own pick, or their side's colour. */
export const jacketHex = (look: RiderLook, team: string) => JACKET_HEX[look.jacket] || team;
/** What each kind is made of, for the scene and for the phone's swatch. */
export const KIND_HEX: Record<string, { body: string; head: string }> = {
  elf: { body: '', head: '#f2c9a0' }, polar_bear: { body: '#f4f8fc', head: '#f4f8fc' }, penguin: { body: '#1d2a3a', head: '#1d2a3a' },
  snowman: { body: '#f4f8fc', head: '#f4f8fc' }, gingerbread: { body: '#b9722f', head: '#b9722f' }, reindeer: { body: '#8a5a33', head: '#8a5a33' },
};
/** The grade of a press of Jump, as the screens say it. */
export const POP_WORDS: Record<string, string> = { perfect: 'Perfect!', good: 'Good', early: 'Early', late: 'Late', miss: 'Miss' };
export const kmh = (v: number) => Math.round(v * 3.6);
