// The recap's awards, worded from the room's own pick of a blurb (ui/quips/screenPools.ts `AWARD_BLURBS`).
// The pick is kept in the UI because the picker is (core never imports from ui): core/recap.ts says who
// earned what and `n`; this puts a blurb in the award's `detail`, the same on every screen for a room.
import { recapOf } from '../core/recap';
import type { Award, Recap } from '../core/recap';
import type { Game } from '../core/types';
import { fill, quip, roomSeedOf } from './quips/pick';
import { AWARD_BLURBS } from './quips/screenPools';

export function awardBlurb(game: Pick<Game, 'createdAt'>, a: Pick<Award, 'id' | 'n'>): string | null {
  const pool = AWARD_BLURBS[a.id];
  return pool?.length ? fill(quip(pool, `${roomSeedOf(game)}|award|${a.id}`, 0), { n: a.n }) : null;
}

/** `recapOf(game)` with each award's `detail` replaced by the room's blurb for it (the plain fact stays if no blurb exists). */
export function recapWithBlurbs(game: Game | null | undefined): Recap {
  const r = recapOf(game);
  return { ...r, awards: r.awards.map((a) => ({ ...a, detail: awardBlurb(game || {}, a) ?? a.detail })) };
}
