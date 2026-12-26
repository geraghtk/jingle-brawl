/** The two sides' colours in every two-team mini-game (Some Assembly Required, Mecha Santa, Elf Snowball Chaos, Knockout): side 0 red, side 1 green. */
export const SIDE_COLORS: [string, string] = ['#ff3366', '#18b88a'];

/** A side's colour by seat (0 / 1) or by team letter (A / B). */
export function teamColor(side: number | string): string {
  return SIDE_COLORS[side === 'B' || side === 1 ? 1 : 0];
}
