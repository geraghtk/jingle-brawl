// The sound of each moment in the party and in the games: a recorded take where one has been picked
// (`TAKES`, files under web/public/sfx/, made by tools/sound/import.mjs), else the synth cue it always had
// (`MOMENTS`), so nothing is ever silent while a file loads, fails, or has not been chosen yet.
//
// Screens name the moment (`hear('knockout.hit')`), never a cue: a robot's punch and a missed ring used to be
// the same `thud`, and each needs a sound of its own.
//
// Files are fetched and decoded once, after the page has been touched (browsers allow no sound before), and
// only for the screen that plays them: the shared screen loads its moments, a phone its own.
import { getRig, muted, play, playSampleOn, wake } from './sound';
import type { Cue } from './sound';

/** Who hears a moment: the shared screen, a phone (its own player's), or both. */
export type Where = 'tv' | 'phone' | 'both';
/** A synth cue played for a moment: cue, pitch (times the caller's), level (0 to 1), and `fixed` when the caller's pitch does not apply. */
export type Synth = [Cue, number?, number?, 'fixed'?];
export interface Moment { where: Where; synth: Synth[] }

const tv = (...synth: Synth[]): Moment => ({ where: 'tv', synth });
const phone = (...synth: Synth[]): Moment => ({ where: 'phone', synth });
const both = (...synth: Synth[]): Moment => ({ where: 'both', synth });

/** Every moment that makes a sound, and what it plays until a recording is picked (an empty list: silent until then). */
export const MOMENTS = {
  // ---- the party
  'party.countdown': both(['tick']),            // the last seconds of a clock (pitch 1.5 on the last one)
  'party.unwrap': tv(['ding']),
  'party.wheelPeg': both(['peg']),
  'party.wheelLand': both(['land']),
  'party.pointsLand': tv(['ding']),             // a mini-game's ending card: the points land
  'party.award': tv(['ding']),
  'party.podiumStep': tv(['thud']),            // pitch climbs with each place shown
  'party.podiumTop': tv(['fanfare']),
  'party.mvp': tv(['bell']),
  'party.join': tv(),
  'party.gameStart': tv(),
  'party.bidsOpen': tv(),
  'party.bidPlaced': phone(),
  'party.outbid': phone(),
  'party.bidsRevealed': tv(),
  'party.duelCalled': tv(),
  'party.callIn': tv(),
  'party.callsClose': tv(),
  'party.duelWon': tv(),
  'party.callRight': phone(),
  'party.callWrong': phone(),
  'party.yield': tv(),
  'party.gambit': tv(),
  'party.reprisal': tv(),
  'party.stolen': tv(),
  'party.standingsMove': tv(),
  'party.board': tv(['ding']),                 // the standings go up between turns
  'party.leader': tv(['fanfare']),             // ...with somebody new at the top of them
  'party.misfit': tv(['thud']),                // a gift lands on the Misfit pile
  'party.loser': tv(),                         // the verdict: what the duel cost the one who lost it
  'party.keep': tv(),                          // the loser of a duel is choosing which gift to keep
  'party.lotterySpin': tv(),
  'party.lotteryResult': tv(),
  'party.hostTap': tv(),
  'party.phoneTap': phone(),

  // ---- every game
  'game.go': both(['go']),
  'game.end': tv(['horn']),
  'game.win': tv(['fanfare']),
  'game.overtime': tv(['bell']),

  // ---- Nutcracker Knockout
  'knockout.fight': tv(['bell']),
  'knockout.hit': tv(['clank', 1.15]),
  'knockout.heavyHit': tv(['clank', 0.7], ['thud', 0.8]),
  'knockout.counter': tv(['clank', 0.8], ['thud', 0.7]),
  'knockout.blocked': tv(['tick', 0.5]),
  'knockout.smash': tv(['clank', 0.55], ['pass', 0.7]),
  'knockout.dodged': tv(['whoosh']),
  'knockout.guardBreak': tv(['pass', 0.7]),
  'knockout.ko': tv(['doom']),
  'knockout.decision': tv(['horn']),
  'knockout.hurt': phone(['thud']),

  // ---- Mecha Santa Mayhem (the caller's pitch: the second robot a little lower)
  'mecha.step': tv(['tick', 0.45]),
  'mecha.stumble': tv(['wrong']),
  'mecha.topple': tv(['clank', 0.6], ['thud', 0.7]),
  'mecha.hit': tv(['thud', 1.2]),
  'mecha.whiff': tv(['whoosh', 1.2]),
  'mecha.smashed': tv(['clank', 0.8], ['pass', 0.7, 1, 'fixed']),
  'mecha.jump': tv(['jump']),
  'mecha.boost': tv(['whoosh']),
  'mecha.saved': tv(['right']),
  'mecha.grab': tv(['tick', 0.7]),
  'mecha.slip': tv(['wrong']),
  'mecha.pump': tv(['whoosh', 0.8]),
  'mecha.youToppled': phone(['thud']),
  'mecha.youSlipped': phone(['wrong']),

  // ---- Reindeer Ring Toss
  'ringtoss.throw': phone(['pass']),
  'ringtoss.ringer': both(['ding']),            // pitch climbs with the streak
  'ringtoss.miss': both(['thud']),
  'ringtoss.bonus': both(['fanfare']),
  'ringtoss.throwing': tv(['go']),
  'ringtoss.tiebreak': tv(['jump']),

  // ---- Whack-an-Elf
  'whack.elf': phone(['thud', 1.4]),
  'whack.streak': phone(['ding']),              // pitch climbs with the streak
  'whack.grump': phone(['wrong']),
  'whack.gold': phone(['ding', 1.2]),

  // ---- Pass the Gremlin
  'gremlin.toYou': phone(['jump']),
  'gremlin.pass': both(['pass']),
  'gremlin.ready': phone(['right']),
  'gremlin.cooldown': phone(['wrong']),
  'gremlin.doom': both(['doom']),

  // ---- Some Assembly Required
  'conveyor.made': tv(['clank']),
  'conveyor.rejected': tv(['thud']),
  'conveyor.delivered': both(['ding']),         // pitch climbs with the count
  'conveyor.stolen': both(['wrong']),
  'conveyor.level': tv(['jump']),
  'conveyor.parade': tv(['whoosh']),
  'conveyor.paradeStep': tv(['peg']),
  'conveyor.shoo': phone(['pass']),
  'conveyor.fitRight': phone(['right']),
  'conveyor.fitWrong': phone(['wrong']),

  // ---- The Toy Workshop
  'workshop.take': tv(['tick', 0.8, 0.6]),
  'workshop.throw': tv(['whoosh', 1.2, 0.7]),
  'workshop.catch': tv(['pass']),
  'workshop.drop': tv(['thud', 1.1, 0.7]),
  'workshop.lost': tv(['wrong', 0.8]),
  'workshop.bonk': tv(['jump', 0.8]),
  'workshop.hammer': tv(['clank', 1.2, 0.6]),
  'workshop.built': tv(['right']),
  'workshop.silly': tv(['wrong', 1.2]),
  'workshop.wrap': tv(['tick', 0.6, 0.6]),
  'workshop.wrapped': tv(['ding', 0.9]),
  'workshop.loaded': tv(['ding']),              // pitch climbs with the count
  'workshop.thief': tv(['peg', 0.7]),
  'workshop.shoo': tv(['pass', 1.3]),
  'workshop.stolen': tv(['wrong', 0.7]),
  'workshop.away': tv(['fanfare', 1.1]),

  // ---- Elf Snowball Chaos (the caller's pitch: the Green side a little lower)
  'towers.wave': tv(['horn', 1, 0.7, 'fixed']),
  'towers.leak': tv(['thud', 0.7], ['clank', 0.7]),
  'towers.died': tv(['tick', 0.6, 0.6]),
  'towers.big': tv(['whoosh', 0.7], ['thud', 0.9, 0.7]),
  'towers.sent': tv(['pass', 1.2]),

  // ---- North Pole Snowboard Cross (the caller's pitch: one per lane)
  'snowcross.perfect': tv(['right']),
  'snowcross.pop': tv(['tick']),
  'snowcross.takeoff': tv(['jump']),
  'snowcross.land': tv(['thud', 0.7]),
  'snowcross.bump': tv(['clank', 0.5, 1, 'fixed']),
  'snowcross.off': tv(['whoosh', 0.7]),
  'snowcross.finish': tv(['pass']),
  'snowcross.board': tv(['ding']),
  'snowcross.result': tv(['bell']),
} satisfies Record<string, Moment>;

export type MomentId = keyof typeof MOMENTS;
export const MOMENT_IDS = Object.keys(MOMENTS) as MomentId[];

/** The licences a shipped file may carry (web/public/sfx/SOURCES.md says which library each came from). */
export type Licence = 'CC0' | 'Sonniss GDC' | 'Gamemaster Audio';
/** A picked recording: its file under web/public/sfx/, the library it came from, and the licence. */
export interface Take { file: string; from: string; licence: Licence }

/** The recordings picked for each moment: one to three, chosen at random each time so a repeat never sounds stamped. */
export const TAKES: Partial<Record<MomentId, Take[]>> = {
  'party.countdown': [{ file: 'party/countdown.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'party.unwrap': [{ file: 'party/unwrap.mp3', from: 'Sonniss GDC 2026 Game Audio Bundle', licence: 'Sonniss GDC' }],
  'party.wheelPeg': [{ file: 'party/wheel-peg.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'party.wheelLand': [{ file: 'party/wheel-land.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'party.pointsLand': [{ file: 'party/points-land.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'party.award': [{ file: 'party/award.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'party.podiumStep': [{ file: 'party/podium-step.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'party.podiumTop': [{ file: 'party/podium-top.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'party.mvp': [{ file: 'party/mvp.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'party.join': [{ file: 'party/join.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'party.gameStart': [{ file: 'party/game-start.mp3', from: 'Sonniss GDC 2026 Game Audio Bundle', licence: 'Sonniss GDC' }],
  'party.bidsOpen': [{ file: 'party/bids-open.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'party.bidPlaced': [{ file: 'party/bid-placed.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'party.outbid': [{ file: 'party/outbid.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'party.bidsRevealed': [{ file: 'party/bids-revealed.mp3', from: 'Sonniss GDC 2026 Game Audio Bundle', licence: 'Sonniss GDC' }],
  'party.duelCalled': [{ file: 'party/duel-called.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'party.callIn': [{ file: 'party/call-in.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'party.callsClose': [{ file: 'party/calls-close.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'party.duelWon': [{ file: 'party/duel-won.mp3', from: 'Sonniss GDC 2026 Game Audio Bundle', licence: 'Sonniss GDC' }],
  'party.callRight': [{ file: 'party/call-right.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'party.callWrong': [{ file: 'party/call-wrong.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'party.yield': [{ file: 'party/yield.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'party.gambit': [{ file: 'party/gambit.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'party.reprisal': [{ file: 'party/reprisal.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'party.stolen': [{ file: 'party/stolen.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'party.standingsMove': [{ file: 'party/standings-move.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'party.board': [{ file: 'party/board.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'party.leader': [{ file: 'party/leader.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'party.misfit': [{ file: 'party/misfit.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'party.lotterySpin': [{ file: 'party/lottery-spin.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'party.lotteryResult': [{ file: 'party/lottery-result.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'party.hostTap': [{ file: 'party/host-tap.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'party.phoneTap': [{ file: 'party/phone-tap.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'game.go': [{ file: 'game/go.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'game.end': [{ file: 'game/end.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'game.win': [{ file: 'game/win.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'game.overtime': [{ file: 'game/overtime.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'knockout.fight': [{ file: 'knockout/fight.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'knockout.hit': [{ file: 'knockout/hit.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'knockout.heavyHit': [{ file: 'knockout/heavy-hit.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'knockout.counter': [{ file: 'knockout/counter.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'knockout.blocked': [{ file: 'knockout/blocked.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'knockout.smash': [{ file: 'knockout/smash.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'knockout.dodged': [{ file: 'knockout/dodged.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'knockout.guardBreak': [{ file: 'knockout/guard-break.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'knockout.ko': [{ file: 'knockout/ko.mp3', from: 'Sonniss GDC 2026 Game Audio Bundle', licence: 'Sonniss GDC' }],
  'knockout.decision': [{ file: 'knockout/decision.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'knockout.hurt': [{ file: 'knockout/hurt.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'mecha.step': [{ file: 'mecha/step.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'mecha.stumble': [{ file: 'mecha/stumble.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'mecha.topple': [{ file: 'mecha/topple.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'mecha.hit': [{ file: 'mecha/hit.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'mecha.whiff': [{ file: 'mecha/whiff.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'mecha.smashed': [{ file: 'mecha/smashed.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'mecha.jump': [{ file: 'mecha/jump.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'mecha.boost': [{ file: 'mecha/boost.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'mecha.saved': [{ file: 'mecha/saved.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'mecha.grab': [{ file: 'mecha/grab.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'mecha.slip': [{ file: 'mecha/slip.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'mecha.pump': [{ file: 'mecha/pump.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'mecha.youToppled': [{ file: 'mecha/you-toppled.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'mecha.youSlipped': [{ file: 'mecha/you-slipped.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'ringtoss.throw': [{ file: 'ringtoss/throw.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'ringtoss.ringer': [{ file: 'ringtoss/ringer.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'ringtoss.miss': [{ file: 'ringtoss/miss.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'ringtoss.bonus': [{ file: 'ringtoss/bonus.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'ringtoss.throwing': [{ file: 'ringtoss/throwing.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'ringtoss.tiebreak': [{ file: 'ringtoss/tiebreak.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'whack.elf': [{ file: 'whack/elf.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'whack.streak': [{ file: 'whack/streak.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'whack.grump': [{ file: 'whack/grump.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'whack.gold': [{ file: 'whack/gold.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'gremlin.toYou': [{ file: 'gremlin/to-you.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'gremlin.pass': [{ file: 'gremlin/pass.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'gremlin.ready': [{ file: 'gremlin/ready.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'gremlin.cooldown': [{ file: 'gremlin/cooldown.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'gremlin.doom': [{ file: 'gremlin/doom.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'conveyor.made': [{ file: 'conveyor/made.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'conveyor.rejected': [{ file: 'conveyor/rejected.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'conveyor.delivered': [{ file: 'conveyor/delivered.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'conveyor.stolen': [{ file: 'conveyor/stolen.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'conveyor.level': [{ file: 'conveyor/level.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'conveyor.parade': [{ file: 'conveyor/parade.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'conveyor.paradeStep': [{ file: 'conveyor/parade-step.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'conveyor.shoo': [{ file: 'conveyor/shoo.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'conveyor.fitRight': [{ file: 'conveyor/fit-right.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'conveyor.fitWrong': [{ file: 'conveyor/fit-wrong.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'workshop.hammer': [{ file: 'workshop/hammer-a.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }, { file: 'workshop/hammer-b.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }, { file: 'workshop/hammer-c.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'workshop.take': [{ file: 'workshop/take.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'workshop.throw': [{ file: 'workshop/throw.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'workshop.catch': [{ file: 'workshop/catch.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'workshop.drop': [{ file: 'workshop/drop.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'workshop.lost': [{ file: 'workshop/lost.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'workshop.bonk': [{ file: 'workshop/bonk.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'workshop.built': [{ file: 'workshop/built.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'workshop.silly': [{ file: 'workshop/silly.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'workshop.wrapped': [{ file: 'workshop/wrapped.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'workshop.loaded': [{ file: 'workshop/loaded.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'workshop.thief': [{ file: 'workshop/thief.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'workshop.shoo': [{ file: 'workshop/shoo.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'workshop.stolen': [{ file: 'workshop/stolen.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'workshop.wrap': [{ file: 'workshop/wrap-a.mp3', from: 'Sonniss GDC 2026 Game Audio Bundle', licence: 'Sonniss GDC' }, { file: 'workshop/wrap-b.mp3', from: 'Sonniss GDC 2026 Game Audio Bundle', licence: 'Sonniss GDC' }, { file: 'workshop/wrap-c.mp3', from: 'Sonniss GDC 2026 Game Audio Bundle', licence: 'Sonniss GDC' }],
  'workshop.away': [{ file: 'workshop/away.mp3', from: 'Sonniss GDC 2026 Game Audio Bundle', licence: 'Sonniss GDC' }],
  'towers.wave': [{ file: 'towers/wave.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'towers.leak': [{ file: 'towers/leak.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'towers.died': [{ file: 'towers/died.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'towers.big': [{ file: 'towers/big.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'towers.sent': [{ file: 'towers/sent.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'snowcross.perfect': [{ file: 'snowcross/perfect.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'snowcross.pop': [{ file: 'snowcross/pop.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'snowcross.takeoff': [{ file: 'snowcross/takeoff.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'snowcross.land': [{ file: 'snowcross/land.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'snowcross.bump': [{ file: 'snowcross/bump.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'snowcross.off': [{ file: 'snowcross/off.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'snowcross.finish': [{ file: 'snowcross/finish.mp3', from: 'Sonniss GDC 2026 Game Audio Bundle', licence: 'Sonniss GDC' }],
  'snowcross.board': [{ file: 'snowcross/board.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
  'snowcross.result': [{ file: 'snowcross/result.mp3', from: 'Gamemaster Audio Pro Sound Collection', licence: 'Gamemaster Audio' }],
};

// ---- loading ------------------------------------------------------------------------------------------------
type Decoded = AudioBuffer | 'loading' | 'failed';
const decoded = new Map<string, Decoded>();
let loader: (file: string) => Promise<AudioBuffer> = async (file) => {
  const r = getRig();
  if (!r) throw new Error('no audio');
  const res = await fetch(`/sfx/${file}`);
  if (!res.ok) throw new Error(`${res.status} ${file}`);
  return r.ctx.decodeAudioData(await res.arrayBuffer());
};
/** Tests: how a file becomes a buffer (and forget what was loaded). */
export function setSfxLoader(fn?: (file: string) => Promise<AudioBuffer>, takes?: Partial<Record<MomentId, Take[]>>): void {
  if (fn) loader = fn;
  decoded.clear();
  warmed.clear();
  picked = takes ?? TAKES;
}
let picked: Partial<Record<MomentId, Take[]>> = TAKES;

function load(file: string): void {
  if (decoded.has(file)) return;
  decoded.set(file, 'loading');
  loader(file).then((b) => decoded.set(file, b), () => decoded.set(file, 'failed'));
}

const reaches = (m: Where, side: 'tv' | 'phone') => m === 'both' || m === side;
const warmed = new Set<'tv' | 'phone'>();
/** Fetch every recording one side plays (once): the first moment heard there starts it. */
export function warmSfx(side: 'tv' | 'phone'): void {
  if (warmed.has(side)) return;
  warmed.add(side);
  for (const id of MOMENT_IDS) if (reaches(MOMENTS[id].where, side)) for (const t of picked[id] ?? []) load(t.file);
}

/** The loaded recordings of a moment (none until picked and decoded). */
export function buffersOf(id: MomentId): AudioBuffer[] {
  return (picked[id] ?? []).map((t) => decoded.get(t.file)).filter((b): b is AudioBuffer => b != null && typeof b === 'object');
}

let rand: () => number = Math.random;
/** Tests: a steady choice of take. */
export function setSfxRandom(fn: () => number = Math.random): void { rand = fn; }

/** What a moment will play now: a recording, or its synth cues (each `[cue, pitch, level]`). */
export function plan(id: MomentId, pitch = 1, level = 1): { buffer: AudioBuffer; pitch: number; level: number } | { synth: [Cue, number, number][] } {
  const bufs = buffersOf(id);
  if (bufs.length) return { buffer: bufs[Math.min(bufs.length - 1, Math.floor(rand() * bufs.length))], pitch, level };
  return { synth: MOMENTS[id].synth.map(([cue, p = 1, l = 1, fixed]) => [cue, fixed ? p : p * pitch, l * level]) };
}

/** Sound a moment: `pitch` multiplies it (a streak climbs, a second team is lower), `level` (0 to 1) plays it softer. */
export function hear(id: MomentId, pitch = 1, level = 1): void {
  if (muted() || typeof window === 'undefined') return;
  warmSfx(/player/.test(location.pathname) ? 'phone' : 'tv');
  const p = plan(id, pitch, level);
  if ('synth' in p) { for (const [cue, cp, cl] of p.synth) play(cue, cp, cl); return; }
  try {
    const r = getRig();
    if (!r) return;
    wake(r.ctx);
    playSampleOn(r.ctx, p.buffer, p.pitch, Math.random, p.level);
  } catch { /* no sound is fine */ }
}
