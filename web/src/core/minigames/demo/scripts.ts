// The demonstrations (demo/runner.ts), one script a game: who presses what and when, and the beats where the picture
// stands still or runs slow under a caption. A script is data: the game's own engine plays it.
import { leanAt } from '../engines/walker';
import { dueJobs, LEAN_DUE, mechaView } from '../mecha/view';
import { conveyorView } from '../conveyor/view';
import { pathFor } from '../engines/gesture';
import type { Launch } from '../engines/gesture';
import { bigTargets, charged, CLASH_PATHS, stunned, targetsOf } from '../engines/paths';
import { DEFAULT_FLIGHT } from '../engines/projectile';
import type { GremlinView } from '../gremlin/view';
import { PEGS } from '../ringtoss/ringtoss';
import { ringView } from '../ringtoss/view';
import { snowcrossView } from '../snowcross/view';
import { protoView } from '../towerproto/view';
import { KIND_NAMES } from '../conveyor/words';
import { KINDS } from '../conveyor/conveyor';
import { PLAN, SHELF_AT, STAND } from '../workshop/plan';
import { floorAt, holder, jobOf, orderOf, workshopView } from '../workshop/workshop';
import { bake } from './runner';
import type { DemoScript } from './runner';

const DUO = [{ id: 'red', name: 'Red', avatar: 'fox' }, { id: 'green', name: 'Green', avatar: 'owl' }];

/** Nutcracker Knockout: a jab, a block, and the one to learn: a haymaker dodged (Kevin's own example). */
const knockout: DemoScript = {
  gameId: 'nutcracker_knockout', mode: 'direct_duel', players: DUO, duelists: ['red', 'green'],
  config: { introMs: 700 },
  length: 8200,
  presses: [
    { at: 1100, who: 'red', action: { kind: 'punch', punch: 'jab' } },
    { at: 2300, who: 'green', action: { kind: 'guard', on: true } },
    { at: 2500, who: 'red', action: { kind: 'punch', punch: 'jab' } },
    { at: 3300, who: 'green', action: { kind: 'guard', on: false } },
    { at: 4300, who: 'red', action: { kind: 'punch', punch: 'heavy' } },
    { at: 4700, who: 'green', action: { kind: 'dodge' } },
    { at: 5550, who: 'green', action: { kind: 'punch', punch: 'heavy' } },
  ],
  beats: [
    { at: 0, caption: 'Two robots. Knock the parts off the other one.' },
    { at: 1100, caption: 'Red JABS: quick, and it stings.' },
    { at: 2350, caption: 'Green holds BLOCK. A jab bounces off.', hold: 1300, slow: 0.5, until: 2900 },
    { at: 4350, caption: 'Red winds up a HAYMAKER: slow, and it hits hard.', hold: 1600, slow: 0.3, until: 4700 },
    { at: 4720, caption: 'Green DODGES. The haymaker misses, and Red is wide open.', hold: 1600, slow: 0.3, until: 5300 },
    { at: 5600, caption: 'Green answers with a haymaker of their own.', slow: 0.5, until: 6350 },
    { at: 6400, caption: 'Three blows knock a part off. Lose them all and you are out.', hold: 1400 },
  ],
};

/** Mecha Santa Mayhem: four jobs, a colour each, and whose move it is. Team A walks, smashes a wall, jumps a gap and
 *  is pushed upright, pressing what the game says is due (`dueJobs`: the very thing the shared screen lights), so the
 *  script holds whatever the walker's numbers are. Team B dawdles behind. */
const A = ['a-left', 'a-right', 'a-balance', 'a-arms'], B = ['b-left', 'b-right', 'b-balance', 'b-arms'];
const mechaPlayers = [
  { id: A[0], name: 'Holly', avatar: 'fox' }, { id: A[1], name: 'Sam', avatar: 'owl' }, { id: A[2], name: 'Nico', avatar: 'penguin' }, { id: A[3], name: 'Priya', avatar: 'gnome' },
  { id: B[0], name: 'Ray', avatar: 'elf' }, { id: B[1], name: 'Mari', avatar: 'bear' }, { id: B[2], name: 'Jo', avatar: 'cat' }, { id: B[3], name: 'Max', avatar: 'dog' },
];
function mecha(): DemoScript {
  const last: Record<string, number> = {};
  const every = (key: string, t: number, ms: number) => { if (t - (last[key] ?? -1e9) < ms) return false; last[key] = t; return true; };
  return bake({
    gameId: 'mecha_santa', mode: 'captain_teams', players: mechaPlayers, duelists: [A[0], B[0]], length: 15000, seed: 11,
    config: {
      generate: false, length: 60, obstacles: [{ id: 'w1', kind: 'wall', at: 9 }, { id: 'g1', kind: 'gap', at: 20, width: 4 }],
      teams: { policy: 'balanced_random', version: '1', teams: [{ teamId: 'A', captainId: A[0], memberIds: A }, { teamId: 'B', captainId: B[0], memberIds: B }] },
    },
    beats: [{ at: 0, caption: 'One robot a team. Four jobs, a colour each.' }],
  }, {
    pilot: (av, t) => {
      const v = mechaView(av.view), now = av.pausedAt ?? 0, out: { who: string; action: unknown }[] = [];
      v.teams.slice(0, 2).forEach((team, i) => {
        const crew = i === 0 ? A : B, pace = i === 0 ? 1 : 2.2;                    // team B is in no hurry
        const w = team.walker;
        const inAir = !!w.move && now < w.move.lands;
        for (const job of dueJobs(team, now, false, v.course)) {
          if (job <= 1) {
            if (inAir) continue;
            const both = dueJobs(team, now, false, v.course).filter((k) => k <= 1).length === 2 && w.last !== -1;   // both legs lit: the edge of a gap
            const kind = both || w.crouch ? 'jump' : 'step';
            if (every(`${i}leg`, t, (kind === 'jump' ? 160 : 600) * pace)) out.push({ who: crew[job], action: { kind, leg: job } });
          } else if (job === 2) {
            if (every(`${i}lean`, t, 420 * pace)) out.push({ who: crew[2], action: { kind: 'lean', dir: leanAt(w, now, team.walk) > 0 ? -1 : 1 } });
          } else if (every(`${i}arm`, t, 330 * pace)) out.push({ who: crew[3], action: { kind: team.ahead?.kind === 'wall' ? 'smash' : 'grab' } });
        }
      });
      return out;
    },
    cue: (av, t) => {
      const a = mechaView(av.view).teams[0], now = av.pausedAt ?? 0;
      if (!a) return null;
      if (t >= 700 && t < 1200) return { key: 'legs', caption: 'The LEGS step in turn: left, right, left, right.', hold: 1400, slow: 0.5, slowFor: 900 };
      const lit = dueJobs(a, now, false, mechaView(av.view).course);
      if (a.ahead?.kind === 'wall' && lit.includes(3)) return { key: 'wall', caption: 'A wall. The ARMS light up: smash it down.', hold: 1600, slow: 0.5, slowFor: 900 };
      if (Math.abs(leanAt(a.walker, now, a.walk)) > LEAN_DUE) return { key: 'lean', caption: 'It is tipping. BALANCE lights up: push it back.', hold: 1500, slow: 0.5, slowFor: 600 };
      if (a.ahead?.kind === 'gap' && lit.includes(0) && lit.includes(1) && a.walker.last !== -1) return { key: 'gap', caption: 'A gap. BOTH legs light up: jump together.', hold: 1600, slow: 0.4, slowFor: 800 };
      if (a.walker.pos > 26) return { key: 'rule', caption: 'When your colour lights up on the robot, press.', hold: 1800 };
      return null;
    },
  });
}

// --- the other five, each staged: somebody does the thing to learn, the picture holds on it, and the caption says what it was.
//     Who presses what is decided as the game goes (a pilot reading the game's own view), so the story holds whatever
//     the game's numbers are; what they pressed is kept as the script.

const TEAMS = { policy: 'balanced_random' as const, version: '1', teams: [{ teamId: 'A' as const, captainId: A[0], memberIds: A.slice(0, 2) }, { teamId: 'B' as const, captainId: B[0], memberIds: B.slice(0, 2) }] };
const four = [mechaPlayers[0], mechaPlayers[1], mechaPlayers[4], mechaPlayers[5]];
const nameOf = (id: string) => mechaPlayers.find((p) => p.id === id)?.name ?? DUO.find((p) => p.id === id)?.name ?? 'Someone';
type Press = { who: string; action: unknown };
type Cue = ReturnType<Parameters<typeof bake>[1]['cue']>;

/** Reindeer Ring Toss: Holly throws short, then wide, then finds the hat; Sam rings all five for a full set. */
function ringToss(): DemoScript {
  const told = new Set<string>();   // (each caption once: a moment that has been said does not hide the next)
  const peg = (id: string) => PEGS.find((x) => x.id === id)!;
  const at = (id: string, off = 0): Launch => { const q = peg(id); return { angle: Math.atan2(q.x, q.z) + off, power: (Math.hypot(q.x, q.z) - DEFAULT_FLIGHT.baseRange) / DEFAULT_FLIGHT.rangePerPower }; };
  const toss = (l: Launch) => ({ kind: 'throw', path: pathFor(l) });
  const plan: [number, string, Launch][] = [
    [900, A[0], { angle: -0.14, power: 0.5 }],                                       // too gently: short
    [4300, A[0], at('golden', 0.26)],                                           // hard enough, wide to the right
    [7600, A[0], at('golden')],                                                 // on the hat
    [11200, A[1], at('left-outer')], [11900, A[1], at('left-inner')], [12600, A[1], at('golden')], [13300, A[1], at('right-inner')], [14000, A[1], at('right-outer')],
  ];
  let next = 0;
  return bake({ gameId: 'reindeer_ring_toss', mode: 'free_for_all', players: mechaPlayers.slice(0, 3), length: 18500, seed: 5, config: { practiceThrows: 0, cooldownMs: 0, batch: 99 } }, {
    pilot: (_av, t) => { const out: Press[] = []; while (next < plan.length && plan[next][0] <= t) { out.push({ who: plan[next][1], action: toss(plan[next][2]) }); next++; } return out; },
    cue: (av, t): Cue => {
      const v = ringView(av.view), now = av.pausedAt ?? 0;
      const of = (who: string, k: number) => v.throws.filter((x) => x.pid === who)[k];
      const landed = (x?: { at: number; ms: number }) => !!x && now >= x.at + x.ms + 120;
      const h1 = of(A[0], 0), h2 = of(A[0], 1), h3 = of(A[0], 2), s5 = of(A[1], 4);
      if (!told.has('start') && (t < 100)) { told.add('start'); return { key: 'start', caption: 'Flick up on your phone to throw a ring.' }; }
      if (!told.has('h1air') && (h1 && !h2 && now >= h1.at + 250 && !landed(h1))) { told.add('h1air'); return { key: 'h1air', caption: 'Holly flicks, but gently.', slow: 0.5, slowFor: 500 }; }
      if (!told.has('h1') && (landed(h1) && !h2)) { told.add('h1'); return { key: 'h1', caption: 'Short. A faster flick throws further.', hold: 1600 }; }
      if (!told.has('h2') && (landed(h2) && !h3)) { told.add('h2'); return { key: 'h2', caption: 'Far enough, but wide. The way you flick is where it goes.', hold: 1700 }; }
      if (!told.has('h3air') && (h3 && now >= h3.at + h3.ms - 260 && !landed(h3))) { told.add('h3air'); return { key: 'h3air', caption: 'Straight this time...', slow: 0.3, slowFor: 300 }; }
      if (!told.has('h3') && (landed(h3) && !of(A[1], 0))) { told.add('h3'); return { key: 'h3', caption: 'On the hat: 1 point. Every antler tip scores 1 too.', hold: 1700 }; }
      if (!told.has('sam') && (of(A[1], 0) && !s5)) { told.add('sam'); return { key: 'sam', caption: 'Sam goes for all five.' }; }
      if (!told.has('set') && (landed(s5))) { told.add('set'); return { key: 'set', caption: 'A full set: 5 more. Then round again.', hold: 1800 }; }
      return null;
    },
  });
}

/** Where a toy is on its belt now: a view has it as of the belt's last change, and how fast the belt runs. */
const posNow = (team: { speed: number; asOf: number }, toy: { pos: number }, now: number) => toy.pos + (team.speed * Math.max(0, now - team.asOf)) / 1000;

/** Some Assembly Required: Team A fits every piece right and a toy lands on the sleigh; Team B gets one wrong and makes a creature. */
function conveyor(): DemoScript {
  const told = new Set<string>();   // (each caption once: a moment that has been said does not hide the next)
  const done = new Set<string>();
  return bake({ gameId: 'gift_conveyor', mode: 'captain_teams', players: four, duelists: [A[0], B[0]], length: 24000, seed: 9, config: { teams: TEAMS } }, {
    pilot: (av) => {
      const v = conveyorView(av.view), out: Press[] = [], now = av.pausedAt ?? 0;
      v.teams.forEach((team, ti) => {
        for (const toy of team.toys) {
          if (toy.stowaway) continue;
          const pos = posNow(team, toy, now);
          const k = v.zones.findIndex((z) => pos >= z.from + 0.03 && pos <= z.to - 0.03);
          if (k < 0 || (toy.fitted[k] ?? -1) >= 0 || done.has(`${ti}|${toy.id}|${k}`)) continue;
          done.add(`${ti}|${toy.id}|${k}`);
          // Team B's first toy gets the wrong piece at its second station; everything else is right
          const wrong = ti === 1 && k === 1 && toy.id === team.toys[0]?.id && !team.made && !team.delivered;
          const variant = wrong ? toy.choices[k].find((c) => c !== toy.want[k]) ?? toy.want[k] : toy.want[k];
          out.push({ who: team.crew[k]?.[0] ?? team.members[0], action: { kind: 'fit', toy: toy.id, variant } });
        }
      });
      return out;
    },
    cue: (av, t): Cue => {
      const v = conveyorView(av.view), a = v.teams[0], b = v.teams[1], now = av.pausedAt ?? 0;
      if (!a || !b) return null;
      const first = a.toys[0];
      if (!told.has('start') && (t < 100)) { told.add('start'); return { key: 'start', caption: 'A belt a team. Toys roll past four stations.' }; }
      if (!told.has('fit') && (first && v.zones[0] && posNow(a, first, now) >= v.zones[0].from + 0.01 && (first.fitted[0] ?? -1) < 0 && !a.delivered && !a.rejected)) { told.add('fit'); return { key: 'fit', caption: `A toy is at ${nameOf(a.crew[0]?.[0] ?? '')}'s station: tap the piece it asks for.`, hold: 1800, slow: 0.5, slowFor: 700 }; }
      if (!told.has('wrong') && (b.toys[0] && (b.toys[0].fitted[1] ?? -1) >= 0 && b.toys[0].fitted[1] !== b.toys[0].want[1])) { told.add('wrong'); return { key: 'wrong', caption: `Oops. ${nameOf(b.crew[1]?.[0] ?? '')} fits the wrong piece.`, hold: 1500 }; }
      if (!told.has('sleigh') && (a.delivered >= 1)) { told.add('sleigh'); return { key: 'sleigh', caption: 'Every piece right: the toy lands on the sleigh.', hold: 1600 }; }
      if (!told.has('creature') && (b.made >= 1)) { told.add('creature'); return { key: 'creature', caption: 'A wrong piece makes a creature. It gets a parade at the end.', hold: 1700 }; }
      if (!told.has('win') && (a.delivered >= 2)) { told.add('win'); return { key: 'win', caption: 'The first team to fill its sleigh wins.', hold: 1400 }; }
      return null;
    },
  });
}

/** The Toy Workshop: Holly and Sam make a toy from order to sleigh as the game's own simulated hands would (a throw caught
 *  over the gap, a big part carried in a pair, one holding while the other hammers); Ray fits a wrong part, and a silly toy walks. */
function workshop(): DemoScript {
  const told = new Set<string>(), asked: Record<string, number> = {};
  let ray = 0, holly = 0;
  return bake({ gameId: 'toy_workshop', mode: 'captain_teams', players: four, duelists: [A[0], B[0]], length: 26500, seed: 5, config: { teams: TEAMS, bigEvery: 1, quota: 4 } }, {
    pilot: (av, t, hand) => {
      const v = workshopView(av.view), now = av.pausedAt ?? 0, out: Press[] = [];
      for (const who of [A[0], A[1], B[0], B[1]]) {
        if (t < 1200 || t - (asked[who] ?? -1e9) < 240) continue;
        asked[who] = t;
        if (who === B[0] && ray < 4) {
          // the wrong shelf, over the bridge with it, and in it goes
          const team = v.teams[1], job = jobOf(v, { ...team, floor: floorAt(v, team, now) }, who), mine = orderOf(v, team.benches[0]).kind, wrong = STAND[SHELF_AT[KINDS.findIndex((_, k) => team.benches.every((b) => orderOf(v, b).kind !== k))]][0];
          if (ray === 0) { ray = 1; out.push({ who, action: { kind: 'go', ...wrong } }); }
          else if (ray === 1 && job.kind === 'part' && job.shelf !== mine) { ray = 2; out.push({ who, action: { kind: 'use' } }); }
          else if (ray === 2) { ray = 3; out.push({ who, action: { kind: 'go', ...STAND.bench0[0] } }); }
          else if (ray === 3 && job.kind === 'fit') { ray = 4; out.push({ who, action: { kind: 'use' } }); }
          continue;
        }
        if (who === A[0] && holly < 4) {
          // Holly's first part goes over the gap to Sam, who waits for it
          const team = v.teams[0], f = floorAt(v, team, now), job = jobOf(v, { ...team, floor: f }, who), me = f.walkers.find((w) => w.id === who)!;
          if (holly === 0) { holly = 1; out.push({ who, action: { kind: 'go', ...STAND[SHELF_AT[orderOf(v, team.benches[0]).kind]][0] } }, { who: A[1], action: { kind: 'go', x: PLAN.pit.x + 15, y: 46 } }); }
          else if (holly === 1 && !me.goal && job.kind === 'part') { holly = 2; out.push({ who, action: { kind: 'use' } }); }
          else if (holly === 2) { holly = 3; out.push({ who, action: { kind: 'go', x: PLAN.pit.x - 4, y: 46 } }); }
          else if (holly === 3 && !me.goal && job.kind === 'throw') { holly = 4; out.push({ who, action: { kind: 'use', to: A[1] } }); }
          continue;
        }
        if (who === A[1] && (holly < 4 || !told.has('catch'))) continue;
        for (const action of hand(who).slice(0, 1)) out.push({ who, action });
      }
      return out;
    },
    cue: (av, t): Cue => {
      const v = workshopView(av.view), now = av.pausedAt ?? 0, a = v.teams[0], b = v.teams[1], f = floorAt(v, a, now), did = (k: string) => a.did.some((d) => d.kind === k);
      const cue = (key: string, caption: string, more: Record<string, number> = {}) => { told.add(key); return { key, caption, ...more }; };
      if (!told.has('start') && t < 100) return cue('start', `Two orders: a ${KIND_NAMES[KINDS[orderOf(v, a.benches[0]).kind]].toLowerCase()} and a ${KIND_NAMES[KINDS[orderOf(v, a.benches[1]).kind]].toLowerCase()}. Each takes three parts: fetch them.`, { hold: 1500 });
      const thrown = f.events.find((e) => e.kind === 'throw');
      if (!told.has('throw') && thrown) return cue('throw', `${nameOf(thrown.who ?? '')} throws a part over the gap...`, { slow: 0.45, slowFor: 700 });
      if (!told.has('catch') && f.events.some((e) => e.kind === 'catch')) return cue('catch', 'Caught! Much quicker than walking round.', { hold: 1300 });
      if (!told.has('pair') && f.things.some((x) => x.heavy && x.by.length === 2)) return cue('pair', 'A big part crawls with one. With two it moves.', { hold: 1300 });
      if (!told.has('hold') && a.benches.some((b, k) => b.hits > 0 && !b.toy && f.walkers.filter((w) => holder({ ...a, floor: f }, k, w.id, v.cfg.floor)).length > 1)) return cue('hold', 'One holds, one hammers: three times as fast.', { hold: 1300 });
      if (!told.has('wrap') && did('wrap')) return cue('wrap', 'Toy done. Wrap it...');
      if (!told.has('load') && a.loaded > 0) return cue('load', '...and load it. The first full sleigh wins.', { hold: 1600 });
      if (!told.has('silly') && b.silly.length > 0) return cue('silly', 'Ray fitted a wrong part. A silly toy, and it does not count.', { hold: 1600 });
      return null;
    },
  });
}

/** Elf Snowball Chaos: Holly runs to meet the toys, everyone throws by themselves, two teammates land a Big One together on
 *  the same toys, and somebody sends a bear. */
function towers(): DemoScript {
  const told = new Set<string>();   // (each caption once: a moment that has been said does not hide the next)
  const once = new Set<string>();
  const first = (k: string) => { if (once.has(k)) return false; once.add(k); return true; };
  let one = 0, thrown = 0, frosty = 0;
  // (a bear in the first wave and charges that fill fast, so all of it is seen in half a minute; the rest is the game's own)
  const rules = { map: 0, full: 2, firstWaveMs: 1200, waveMs: 9000, wave: [{ kind: 'soldier', from: 1, base: 2 }, { kind: 'brute', from: 1, until: 1, base: 1 }] };
  return bake({ gameId: 'elf_tower_wars', mode: 'captain_teams', players: four, duelists: [A[0], B[0]], length: 30000, seed: 4, config: { teams: TEAMS, rules } }, {
    pilot: (av, t) => {
      const v = protoView(av.view), f = v.field, now = av.pausedAt ?? 0, out: Press[] = [];
      const elf = (id: string) => f.shooters.find((s) => s.id === id)!;
      if (t >= 1800 && first('meet')) out.push({ who: A[0], action: { kind: 'move', to: 0.36, lane: 0 } }, { who: A[1], action: { kind: 'move', to: 0.39, lane: 0 } });
      if (t >= 2600 && first('mari')) out.push({ who: B[0], action: { kind: 'move', to: 0.45, lane: 0 } });
      const [holly, sam] = [elf(A[0]), elf(A[1])];
      const near = (s: typeof holly) => bigTargets(f, s, v.rules);
      // each launcher in turn, on toys in reach, before anything is spent
      if (told.has('throw') && t >= thrown + 1500 && near(sam).length && first('cannon')) out.push({ who: A[1], action: { kind: 'switch', to: 'cannon' } });
      if (told.has('cannon') && t >= thrown + 3600 && near(holly).length && first('frost')) out.push({ who: A[0], action: { kind: 'switch', to: 'frost' } });
      if (!one && told.has('frost') && t >= frosty + 1000 && charged(holly, v.rules) && charged(sam, v.rules) && near(holly).some((u) => u.kind === 'brute') && near(sam).some((u) => u.kind === 'brute')) { one = t; out.push({ who: A[0], action: { kind: 'big' } }); }
      else if (one && t >= one + 700 && !once.has('two') && near(sam).some((u) => stunned(u, now)) && first('two')) out.push({ who: A[1], action: { kind: 'big' } });
      if (once.has('two') && t >= one + 2500 && charged(holly, v.rules) && first('bear')) out.push({ who: A[0], action: { kind: 'send' } });
      return out;
    },
    cue: (av, t): Cue => {
      const f = protoView(av.view).field;
      const cue = (key: string, caption: string, more: Record<string, number>) => { told.add(key); return { key, caption, ...more }; };
      if (!told.has('start') && t < 100) return cue('start', 'Toy soldiers want the presents under your tree.', {});
      if (!told.has('move') && t >= 2300) return cue('move', 'Holly and Sam push their pads and run to meet them.', { hold: 1300 });
      if (!told.has('throw') && f.shooters.some((s) => s.side === 0 && targetsOf(f, s, CLASH_PATHS).length > 0)) { thrown = t; return cue('throw', 'They throw by themselves. SNOWBALL hits one toy hard.', { hold: 1700 }); }
      if (!told.has('cannon') && f.shooters.some((s) => s.id === A[1] && s.weapon === 'cannon') && t >= thrown + 2300) return cue('cannon', 'Sam picks CANNON: softer, but it hits the whole group.', { hold: 1900 });
      if (!told.has('frost') && f.units.some((u) => u.foe === 0 && u.cold)) { frosty = t; return cue('frost', 'Holly picks FROST. No damage: slow toys take more throws.', { hold: 1900 }); }
      if (!told.has('one') && one && t >= one + 250) return cue('one', 'Toys stopped fill a charge. Holly spends it on a BIG ONE.', { hold: 1600 });
      if (!told.has('two') && f.events.some((e) => e.kind === 'big' && e.pair)) return cue('two', 'Sam hits them with another: three times as hard. Together!', { hold: 1700 });
      if (!told.has('bear') && f.events.some((e) => e.kind === 'sent' && e.who === A[0])) return cue('bear', 'Or send a bear at the other tree. It steals two presents.', { hold: 1500 });
      if (!told.has('end') && told.has('bear') && t >= 25000) return cue('end', 'Soldiers and mice steal one, bears two. The first bare tree loses.', { hold: 1800 });
      return null;
    },
  });
}

/** Pass the Gremlin: it goes round, each holder does the task and passes; the last one dawdles and is caught holding it. */
function gremlin(): DemoScript {
  const told = new Set<string>();   // (each caption once: a moment that has been said does not hide the next)
  const ids = four.map((p) => p.id);
  let since = 0, holder = '', passes = 0;
  return bake({ gameId: 'pass_the_gremlin', mode: 'free_for_all', players: four, length: 15500, seed: 3, config: { doomMinMs: 12500, doomMaxMs: 12500, minHoldMs: 700 } }, {
    pilot: (av, t, hand) => {
      const v = (av.view || {}) as GremlinView;
      if (v.stage === 'doomed') return [];
      if (v.holder !== holder) { holder = v.holder; since = t; if (holder) passes++; }
      // each holder takes a moment, does the task and passes it on; the fourth freezes with it
      if (passes >= 4 || t - since < 1500) return [];
      const [action] = hand(v.holder);
      if (action === undefined) return [];
      since = t;
      return [{ who: v.holder, action }];
    },
    cue: (av, t): Cue => {
      const v = (av.view || {}) as GremlinView;
      if (!told.has('start') && (t < 100)) { told.add('start'); return { key: 'start', caption: `${nameOf(v.holder)} has the Gremlin, and a task on their phone.`, hold: 1500 }; }
      if (!told.has('solved') && (v.stage === 'pass_ready' && !v.prevHolder)) { told.add('solved'); return { key: 'solved', caption: 'Task done: now they may pass it on.', hold: 1500 }; }
      if (!told.has('passed') && (v.prevHolder && passes === 2)) { told.add('passed'); return { key: 'passed', caption: `Passed! It is ${nameOf(v.holder)}'s problem now.`, hold: 1500 }; }
      if (!told.has('slow') && (passes >= 4 && v.stage !== 'doomed' && t - since > 600)) { told.add('slow'); return { key: 'slow', caption: `${nameOf(v.holder)} is taking too long...`, slow: 0.6, slowFor: 2500 }; }
      if (!told.has('doom') && (v.stage === 'doomed')) { told.add('doom'); return { key: 'doom', caption: `It went berserk. ${nameOf(v.doomed ?? v.holder)} was holding it.`, hold: 2200 }; }
      return null;
    },
  });
  void ids;
}

/** North Pole Snowboard Cross: both steer down the hill; Red hits Jump at the lip, Green sails past it. */
function snowcross(): DemoScript {
  const told = new Set<string>();   // (each caption once: a moment that has been said does not hide the next)
  const lastSteer: Record<string, number> = {};
  let redJumps = 0, greenMissed = 0, turned = false;
  return bake({ gameId: 'north_pole_snowboard_cross', mode: 'direct_duel', players: DUO, duelists: ['red', 'green'], length: 26000, seed: 6, config: { gateMs: 1500 } }, {
    pilot: (_av, t, hand) => {
      const out: Press[] = [];
      for (const who of ['red', 'green']) {
        const [action] = hand(who) as ({ kind: string; level?: number } | undefined)[];
        if (!action) continue;
        if (action.kind === 'jump') {
          if (who === 'red') { redJumps++; out.push({ who, action }); }
          else greenMissed = greenMissed || t;                                  // Green never presses Jump
          continue;
        }
        if (t - (lastSteer[who] ?? -1e9) < (who === 'red' ? 110 : 150)) continue;
        lastSteer[who] = t;
        if (t > 6000 && Math.abs(action.level ?? 0) > 0.45) turned = true;
        out.push({ who, action });
      }
      return out;
    },
    cue: (av, t): Cue => {
      const v = snowcrossView(av.view);
      if (!told.has('start') && (t < 100)) { told.add('start'); return { key: 'start', caption: 'Two riders, one hill. First over the line wins.' }; }
      if (v.stage === 'racing' && t > 2200) {
        if (!told.has('steer') && (t < 2500)) { told.add('steer'); return { key: 'steer', caption: 'Slide your thumb to steer.' }; }
        if (!told.has('turn') && (turned)) { told.add('turn'); return { key: 'turn', caption: 'A turn: lean into it. Too far and the board skids.', hold: 1600, slow: 0.5, slowFor: 1200 }; }
      }
      if (!told.has('jump') && (redJumps >= 1)) { told.add('jump'); return { key: 'jump', caption: 'Red presses JUMP right at the lip, and flies.', hold: 1700, slow: 0.35, slowFor: 900 }; }
      if (!told.has('miss') && (greenMissed && t > greenMissed + 500)) { told.add('miss'); return { key: 'miss', caption: 'Green did not press: a short hop, and time lost.', hold: 1600 }; }
      return null;
    },
  });
}

/** A game's demonstration, made the first time it is asked for (one that is played out to be written takes a moment). */
const MADE: Record<string, DemoScript> = {};
const MAKERS: Record<string, () => DemoScript> = {
  [knockout.gameId]: () => knockout, mecha_santa: mecha, reindeer_ring_toss: ringToss, gift_conveyor: conveyor, toy_workshop: workshop, elf_tower_wars: towers,
  pass_the_gremlin: gremlin, north_pole_snowboard_cross: snowcross,
};
export const hasDemo = (gameId: string | undefined): boolean => !!gameId && gameId in MAKERS;
export function demoFor(gameId: string): DemoScript | null {
  if (!(gameId in MAKERS)) return null;
  return (MADE[gameId] ||= MAKERS[gameId]());
}

