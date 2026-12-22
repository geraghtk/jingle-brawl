// Ring Toss's show, worked out from what every screen already has (the throws, the scores, the
// clock): runs of ringers, who's ahead, the last seconds, the one target a set still needs. Nothing
// here scores or decides anything: the room's numbers are ringtoss.ts's.

export interface FlairThrow { n: number; pid: string; stage: string; pegId: string | null }

/** `pid`'s ringers in a row (scored rings only), counting back from their throw `upTo` (their latest
 *  if left out). A miss ends the run; practice rings don't count either way. */
export function streakAt(throws: FlairThrow[], pid: string, upTo = Infinity): number {
  let run = 0;
  for (let i = throws.length - 1; i >= 0; i--) {
    const t = throws[i];
    if (t.pid !== pid || t.n > upTo || t.stage === 'practice') continue;
    if (!t.pegId) break;
    run++;
  }
  return run;
}

/** A run worth shouting about starts at this many. */
export const STREAK_MIN = 3;

/** What the TV says about a run ('' below STREAK_MIN). */
export function streakCall(run: number): string {
  if (run < STREAK_MIN) return '';
  return run >= 5 ? `On fire! ${run} in a row!` : `${run} in a row!`;
}

/** A ringer's chime climbs with the run: a whole tone a ring, an octave and a bit at most. */
export function streakPitch(run: number): number {
  return 2 ** ((Math.min(Math.max(run, 1), 8) - 1) / 6);
}

/** The one player ahead of everyone (nobody while it's level, or before anyone scores). */
export function leaderOf(scores: Record<string, number>, ids: string[]): string | null {
  const best = Math.max(0, ...ids.map((id) => scores[id] || 0));
  const top = ids.filter((id) => (scores[id] || 0) === best);
  return best > 0 && top.length === 1 ? top[0] : null;
}

/** The scored round's last seconds, counted out loud: 5, 4, 3, 2, 1 (else null). */
export function finalCount(stage: string, endsAt: number, now: number): number | null {
  if (stage !== 'throwing') return null;
  const secs = Math.ceil((endsAt - now) / 1000);
  return secs >= 1 && secs <= 5 ? secs : null;
}

/** The targets in words. */
export const PEG_NAMES: Record<string, string> = {
  'left-outer': 'the far left tip', 'left-inner': 'the tall left tip', golden: 'the hat',
  'right-inner': 'the tall right tip', 'right-outer': 'the far right tip',
};

/** One target short of a full set: which one (else null). */
export function lastNeeded(pegs: { id: string }[], got: string[]): string | null {
  const need = pegs.filter((p) => !got.includes(p.id));
  return pegs.length > 1 && need.length === 1 ? need[0].id : null;
}

/** A ringer the TV could say something about: when it landed and how much it matters
 *  (0 an ordinary ringer, 1 a run worth calling, 2 a full set). */
export interface Call { n: number; at: number; weight: number }
/** A bigger call-out keeps the screen this long against lesser ones that land after it. */
export const CALL_HOLD_MS = 900;

/** The ONE ringer whose call-out is on the TV now (its name, its run, "Full set!"): the newest, unless a
 *  bigger one landed less than CALL_HOLD_MS ago. The words used to be drawn for every ringer at once, one
 *  over the other when a table throws fast. Null: nothing to say. */
export function callOf(calls: Call[], now: number): number | null {
  let best: Call | null = null;
  const holds = (c: Call) => now - c.at < CALL_HOLD_MS;
  for (const c of calls) {
    if (!best) { best = c; continue; }
    const newer = c.at > best.at || (c.at === best.at && c.n > best.n);
    if (c.weight === best.weight ? newer
      : c.weight > best.weight ? newer || holds(c)
      : newer && !holds(best)) best = c;
  }
  return best ? best.n : null;
}

/** What a thrower's phone says about their last ring. Only what is worth a glance: a ringer, a run, a full set.
 *  A miss says nothing of where it went ("a bit long and right" kept people reading their phones: the shared screen
 *  shows where every ring lands, and watching it is how the throw is learnt). */
export const WATCH_WORD = 'Eyes on the shared screen';
export function phoneWord(o: { stage: string; last?: { stage: string; pegId: string | null; points: number; bonus?: number } | null; landed: boolean; pegPoints?: number; run?: number }): string {
  const { last } = o;
  if (o.stage === 'practice' && !last) return 'Watch the shared screen and flick up anywhere: the direction aims, faster goes further.';
  if (!last) return 'Flick up to throw!';
  if (!o.landed || !last.pegId) return WATCH_WORD;
  if (last.stage === 'practice') return `Ringer! (${o.pegPoints ?? last.points} in a scored round)`;
  const run = o.run || 0;
  return last.bonus ? `Full set! +${last.points + last.bonus}` : run >= STREAK_MIN ? `Ringer! +${last.points} · ${run} in a row!` : `Ringer! +${last.points}`;
}
