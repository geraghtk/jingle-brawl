// Which jobs a Mecha Santa needs now (mecha/view.ts dueJobs): what the shared screen lights in each job's colour.
import { describe, expect, it } from 'vitest';
import { DEFAULT_WALK, NO_LEG } from '../engines/walker';
import type { Walker } from '../engines/walker';
import { dueJobs, JOBS } from './view';

const NOW = 100_000;
const walker = (o: Partial<Walker> = {}): Walker => ({ pos: 10, last: NO_LEG, landedAt: 0, lean: 0, leanAsOf: NOW, pushedAt: 0, busyUntil: 0, fell: 0, hits: {}, hitAt: 0, taken: [], finishedAt: 0, steps: 0, events: [], n: 0, ...o } as Walker);
/** What is due with `ahead` standing `off` course units in front of the robot (0: right there). */
const due = (w: Partial<Walker>, ahead?: string, done = false, off = 0) => dueJobs({ walker: walker(w), walk: DEFAULT_WALK, ahead: ahead ? { id: 'x', kind: ahead as never } : null }, NOW, done,
  { obstacles: ahead ? [{ id: 'x', kind: ahead as never, at: (w.pos ?? 10) + off }] : [] }).map((k) => JOBS[k]);

describe('whose move it is', () => {
  it('walking: either leg at the start, then the leg that did not step last', () => {
    expect(due({})).toEqual(['left', 'right']);
    expect(due({ last: 0 })).toEqual(['right']);
    expect(due({ last: 1 })).toEqual(['left']);
  });
  it('what is ahead lights the jobs it takes: arms for a wall, both legs for a gap, balance on ice', () => {
    expect(due({ last: 0 }, 'wall')).toEqual(['arms']);
    expect(due({ last: 0 }, 'gap')).toEqual(['left', 'right']);
    expect(due({ last: 0 }, 'climb')).toEqual(['arms']);
    expect(due({ last: 0 }, 'rope')).toEqual(['arms']);
    expect(due({ last: 0 }, 'boost')).toEqual(['right', 'arms']);           // (keep walking, and grab it on the way past)
    expect(due({ last: 1 }, 'ice')).toEqual(['left', 'balance']);
  });
  it('what is ahead lights its jobs only once it is in reach: until then the legs walk up to it', () => {
    expect(due({ last: 0 }, 'wall', false, 6)).toEqual(['right']);            // a wall in sight, out of the arms' reach
    expect(due({ last: 0 }, 'wall', false, DEFAULT_WALK.reach)).toEqual(['arms']);
    expect(due({ last: 1 }, 'gap', false, 5)).toEqual(['left']);              // not at the edge yet
    expect(due({ last: 1 }, 'gap', false, DEFAULT_WALK.stride * 0.5)).toEqual(['left', 'right']);
    expect(due({ last: 0 }, 'boost', false, 6)).toEqual(['right']);
  });
  it('one leg crouched to jump: the other leg; holding a climb: the legs in turn; on a rope: both legs and a push', () => {
    expect(due({ crouch: { leg: 0, at: NOW } }, 'gap')).toEqual(['right']);
    expect(due({ last: 1, grip: { id: 'c', kind: 'climb', at: NOW, rung: 1 } }, 'climb')).toEqual(['left']);
    expect(due({ grip: { id: 'r', kind: 'rope', at: NOW, rung: 0 } }, 'rope')).toEqual(['left', 'right', 'balance']);
  });
  it('leaning: Balance too; nothing while it can do nothing, when it has finished, or when the game is over', () => {
    expect(due({ last: 0, lean: 0.7 })).toEqual(['right', 'balance']);
    expect(due({ last: 0, lean: -0.7 })).toEqual(['right', 'balance']);
    expect(due({ last: 0, lean: 0.2 })).toEqual(['right']);
    expect(due({ busy: 'topple', busyUntil: NOW + 1000 })).toEqual([]);
    expect(due({ finishedAt: NOW - 5 })).toEqual([]);
    expect(due({ last: 0 }, undefined, true)).toEqual([]);
  });
});
