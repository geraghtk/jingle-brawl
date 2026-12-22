// The TV's main-game stage (host/TvStage.tsx): the sums behind a picture that never scrolls.
// Everything is in "u": one hundredth of the picture's height (the picture is 16:9, so 177.78u wide).
// Drawing only, no DOM: how big a name may be set so it fits its box without breaking a word, and how
// many columns and rows fill an area best with n tiles.

/** A 16:9 picture: its width in u. */
export const PIC_W = 177.78;

/** The average width of a letter, in ems, of the display face (bold Space Grotesk). */
const EM = 0.63, EM_UPPER = 0.72;
/** ...and of the body face set as a sentence (Manrope, with its spaces). */
const EM_BODY = 0.54;

export interface Fit { size: number; lines: number; /** it cannot fit even at the smallest size: the box may break the word */ tight: boolean }

/** The pieces a line may break between: at spaces, and after a hyphen (as a browser does). */
export function breakable(text: string): string[] {
  return text.trim().split(/\s+/).flatMap((w) => w.split(/(?<=-)(?=[^-])/)).filter(Boolean);
}

/** How many lines `text` takes in a box `width` u wide at `size` u (greedy, never inside a word); Infinity if a word is wider than the box. */
export function linesAt(text: string, width: number, size: number, upper = false, letter = upper ? EM_UPPER : EM): number {
  const em = letter * size;
  const perLine = width / em;
  let lines = 1, used = 0;
  const words = text.trim().split(/\s+/).filter(Boolean);
  for (const word of words) {
    const parts = breakable(word);
    parts.forEach((part, i) => {
      if (part.length > perLine) { lines = Infinity; return; }
      const gap = used > 0 && i === 0 ? 1 : 0;                  // a space before a new word, none inside a hyphenated one
      if (used + gap + part.length <= perLine) used += gap + part.length;
      else { lines += 1; used = part.length; }
    });
  }
  return lines;
}

/** The biggest size (u, in steps of a quarter) from `max` down to `min` at which `text` fits `width` on at most `maxLines` lines. */
export function fitText(text: string, o: { width: number; max: number; min: number; maxLines?: number; upper?: boolean }): Fit {
  const maxLines = o.maxLines ?? 1;
  for (let size = o.max; size >= o.min - 1e-9; size -= 0.25) {
    const lines = linesAt(text, o.width, size, o.upper);
    if (lines <= maxLines) return { size: Math.round(size * 100) / 100, lines, tight: false };
  }
  return { size: o.min, lines: maxLines, tight: true };
}

/** A paragraph in a box `width` by `height` u: the biggest size (in steps of a tenth, `max` down to `min`) at which every
 *  line of it is inside the box at that `leading`. `tight`: it does not fit even at the smallest (the box clips it). */
export function fitBlock(text: string, o: { width: number; height: number; max: number; min: number; leading: number; letter?: number }): Fit {
  const letter = o.letter ?? EM_BODY;
  for (let size = o.max; size >= o.min - 1e-9; size -= 0.1) {
    const lines = linesAt(text, o.width, size, false, letter);
    if (lines * size * o.leading <= o.height + 1e-9) return { size: Math.round(size * 100) / 100, lines, tight: false };
  }
  return { size: o.min, lines: linesAt(text, o.width, o.min, false, letter), tight: true };
}

export interface Grid { cols: number; rows: number; /** a tile's width, u */ tile: number }

/** n tiles, each `ratio` times as tall as wide, as big as fit into w x h (u) with `gap` between them; never wider than `maxTile`. */
export function bestGrid(n: number, w: number, h: number, o: { ratio?: number; gap?: number; maxTile?: number } = {}): Grid {
  const ratio = o.ratio ?? 1, gap = o.gap ?? 0, count = Math.max(1, n);
  let best: Grid = { cols: count, rows: 1, tile: 0 };
  for (let cols = 1; cols <= count; cols++) {
    const rows = Math.ceil(count / cols);
    const tile = Math.min((w - gap * (cols - 1)) / cols, (h - gap * (rows - 1)) / rows / ratio);
    if (tile > best.tile + 1e-9) best = { cols, rows, tile };
  }
  const tile = Math.max(0, Math.min(best.tile, o.maxTile ?? Infinity));
  return { ...best, tile: Math.floor(tile * 100) / 100 };
}

/** The rail's tiles, one width each (one row): a tile whose name would not fit at the row's size grows into the room the
 *  rail has spare, so "Bartholomew-Alexander" is set like everyone else instead of tiny (Kevin's TV review, 2026-11-27).
 *  `chrome` is a tile's width less its name's box; when there is not room enough, the long tiles share what there is. */
export function railWidths(names: string[], o: { width: number; tileW: number; chrome: number; size: number; gap: number }): number[] {
  const want = names.map((n) => n.length * EM * o.size + o.chrome + 0.5);
  const room = o.width - o.gap * (names.length - 1);
  // what each tile can give up: a short name's tile down to what its name needs (never under three quarters of a tile)
  const floor = want.map((w) => Math.min(o.tileW, Math.max(w, o.tileW * 0.75)));
  const grow = want.map((w) => Math.max(0, w - o.tileW));
  const need = grow.reduce((a, x) => a + x, 0);
  if (!need) return names.map(() => o.tileW);
  const spare = Math.max(0, room - o.tileW * names.length);
  const give = floor.reduce((a, f) => a + (o.tileW - f), 0);
  const fromSpare = Math.min(need, spare), fromShort = Math.min(need - fromSpare, give);
  const k = (fromSpare + fromShort) / need, take = give ? fromShort / give : 0;
  return names.map((_, i) => Math.floor((grow[i] ? o.tileW + grow[i] * k : o.tileW - (o.tileW - floor[i]) * take) * 100) / 100);
}

/** The players' rail along the bottom: one row while the tiles stay readable, then two rows of smaller ones. */
/** One size for a row of texts (the players along the rail, the names in the lobby, the sealed bids, under the reveal's
 *  bars): the size the longest ordinary name in it needs, so "Bot Sprinkle" and "Kevin" are set alike. A name longer than
 *  `LONG_NAME` letters does not set the row (it alone is smaller, by its own fit), so one "Bartholomew-Alexander" cannot
 *  make everybody tiny; nor can anything take the row below `ROW_FLOOR` of the most. (Kevin's TV review, 2026-11-24: each
 *  name at its own size read as a mistake, and so did a whole row shrunk for one name.) */
export const LONG_NAME = 14, ROW_FLOOR = 0.6;
export function fitRow(texts: string[], o: { width: number; max: number; min: number; maxLines?: number; upper?: boolean }): number {
  const ordinary = texts.filter((t) => t.length <= LONG_NAME);
  const setBy = ordinary.length ? ordinary : texts;
  const hardest = setBy.reduce((size, t) => Math.min(size, fitText(o.upper ? t.toUpperCase() : t, o).size), o.max);
  return Math.max(hardest, o.max * ROW_FLOOR);
}

export function railShape(n: number, width = PIC_W - 6): { rows: 1 | 2; cols: number; compact: boolean; tileW: number } {
  const gap = 1.2, count = Math.max(1, n);
  const one = (width - gap * (count - 1)) / count;
  if (one >= 17) return { rows: 1, cols: count, compact: false, tileW: Math.min(30, Math.floor(one * 100) / 100) };
  const cols = Math.ceil(count / 2);
  return { rows: 2, cols, compact: true, tileW: Math.floor(((width - gap * (cols - 1)) / cols) * 100) / 100 };
}
