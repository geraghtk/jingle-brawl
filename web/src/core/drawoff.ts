// AI Art Critic, an in-app duel game: the two duelists draw the same prompt on their phones, the
// room watches on the TV, and the AI Art Critic scores both drawings; the higher score wins the
// duel. The critic is called by the room server (with the room's own key, never stored); this
// module is the pure part. If the critic fails (a key that stopped working, no answer), the drawings are kept
// while the host brings it back or gives up on it (`stuck`). With no critic at all, or a tie, nobody wins by
// default: the duel goes back to the host, who picks the winner (marked as a host decision).
//
// When the critic is another company's (OpenAI, Google), each duellist is asked first, on their phone,
// before the prompt and the clock: a drawing leaves the room only with its artist's yes. A no calls the
// Draw Off off without a winner, and the wheel picks the duel again from the room's other games (or,
// with none, the host picks the winner). With the local critic nothing leaves the server, so nobody
// is asked.
import { CRITIC_IDS, criticCompanyName, criticIdOf, criticInfo, criticLeaves, CUSTOM_CRITIC_NAME, isCriticId } from './critics';
import type { CriticId } from './critics';
import { botDuel, COIN_TOSS, duelOptions } from './duelgame';
import { DRAW_PROMPTS_MORE } from './botPools';
import type { DuelGameChoice, WheelSpin } from './duelgame';
import { nameList, nameOf } from './names';
import { config } from './settings';
import type { Rng } from './rng';
import { pick } from './rng';
import { refuse, Tx } from './tx';
import type { Game, Plan, PlayerId, Settings } from './types';

export const PROMPT_REVEAL_MS = 6 * 1000;
export const DRAW_OFF_MS = 90 * 1000;
/** On paper: longer to draw, then as long as it should ever take to photograph a page and send it. */
export const PAPER_DRAW_MS = 120 * 1000;
export const PHOTO_MS = 3 * 60 * 1000;
export const RESULTS_MS = 15 * 1000;
/** With a winner, the critic's review stays up until the host or a duellist presses Continue: it is long, and read
 *  aloud. This is only the longest it waits when nobody does. */
export const RESULTS_READ_MS = 3 * 60 * 1000;
/** The critic could not judge: how long the drawings wait for the host to bring it back, before the host picks. */
export const STUCK_MS = 3 * 60 * 1000;
export const DRAW_GRACE_MS = 1500;       // a drawing sent at the bell still lands

export const DRAW_OFF_PROMPTS = [
  'A young cow eating grass and admiring the view. Bonus points for adding the farmer.',
  'A sleepy cat curled up on a windowsill watching it rain.',
  'A robot making a sandwich, looking confused about the lettuce.',
  'A penguin wearing a tiny top hat, standing next to an iceberg.',
  'A dragon accidentally setting its own birthday cake on fire.',
  'A squirrel having a heated argument with a bird over an acorn.',
  'A chef slipping on a banana peel while carrying a giant pizza.',
  'A wizard casting a spell that goes hilariously wrong.',
  'A unicorn at a disco, showing off its dance moves.',
  'A detective examining footprints that lead in circles.',
  'A cat pretending to read a newspaper to impress other cats.',
  'A bear trying to fit into a too-small kayak.',
  'An astronaut waving at Earth while floating near the moon.',
  'A pirate ship with a very nervous parrot on the shoulder.',
  'A monster under the bed who is actually scared of the child.',
  'A snowman slowly melting in the sun, looking worried.',
  'A fish wearing tiny sunglasses, lounging in a coral chair.',
  'A snail winning a race by crossing the finish line first.',
  'A giraffe trying to use a vending machine.',
  'A group of ghosts having a tea party in a haunted mansion.',
  'A reindeer trying on Christmas sweaters in front of a mirror.',
  'An elf buried under a mountain of wrapping paper, waving for help.',
  'Santa stuck in a chimney while a cat watches, unimpressed.',
  'A snowman building a tiny person out of snow.',
  'A penguin and a polar bear arguing over the last cookie.',
  'A family photo where the dog is the only one smiling.',
  'A Christmas tree tiptoeing out of the front door.',
  'A gift box with legs sneaking away from the party.',
  'The Grump secretly enjoying a mug of hot cocoa.',
  'Grandpa asleep in an armchair, wearing a paper crown.',
  'A gingerbread man running from a very hungry fox.',
  'A sleigh with a flat tyre and three annoyed reindeer.',
  'A stocking so full it has burst at the seams.',
  'An elf on roller skates delivering a stack of presents.',
  'A snowball fight where one side brought a catapult.',
  'A cat sitting in the empty box, ignoring the present.',
  'A turkey in sunglasses escaping on a sled.',
  'Carolers singing to a house where everyone is hiding.',
  'A reindeer at the gym lifting candy cane dumbbells.',
  'A scented candle so strong the houseplants are fainting.',
  'Mrs Claus fixing the sleigh engine while Santa reads the manual.',
  'An octopus wrapping eight presents at once.',
  'A hedgehog trying to hug a balloon.',
  'A child unwrapping a pair of socks, reacting dramatically.',
  'A dog that ate the tinsel and looks very proud.',
  'A snowman in a sauna, deeply regretting it.',
  'Two elves fighting over the last roll of tape.',
  'A goldfish wearing a tiny Santa hat in its bowl.',
  'A lighthouse covered in far too many fairy lights.',
  'A gift exchange where everyone brought the same mug.',
  ...DRAW_PROMPTS_MORE,
];

export interface DrawOffScore { rating: number; description?: string; critique?: string; backend?: string; model?: string }

/** The critics a drawing leaves the server for (core/critics.ts), as players read their names. */
export type CriticCompany = Exclude<CriticId, 'local'>;
export const COMPANY_NAME: Record<CriticCompany, string> = Object.fromEntries(
  CRITIC_IDS.filter((id): id is CriticCompany => id !== 'local').map((id) => [id, criticCompanyName(id)])) as Record<CriticCompany, string>;

/** Which company this room's critic belongs to (from the host's setting), or null: the local critic, the operator's
 *  endpoint on this machine, or none. */
export function criticCompany(settings: Settings | undefined): CriticCompany | null {
  const id = criticIdOf(settings?.aiCriticBackend);
  return id && id !== 'local' && criticLeaves(id, settings?.aiCriticCustom) ? id : null;
}

/** Where the drawings are judged, in words for a screen: "OpenAI", "Google", the operator's name for their own
 *  endpoint, or "this computer". */
export const criticPlace = (mg: Pick<DrawOff, 'sentTo' | 'sentToName'>): string =>
  (mg.sentTo === 'custom' ? mg.sentToName || CUSTOM_CRITIC_NAME : mg.sentTo ? COMPANY_NAME[mg.sentTo] ?? CUSTOM_CRITIC_NAME : 'this computer');

/** The duellist's question on their phone: who will look at the drawing (a router says it passes it on). */
/** Who judges, as the shared screen says it while the duellists are asked (the same three cases as `consentAsk`). */
export function judgedBy(mg: Pick<DrawOff, 'sentTo' | 'sentToName'>): string {
  const place = criticPlace(mg);
  if (mg.sentTo === 'custom') return `Judged by ${place}`;
  if (mg.sentTo && isCriticId(mg.sentTo) && criticInfo(mg.sentTo).passesOn) return `Judged by an AI reached through ${place}`;
  return `Judged by an AI at ${place}`;
}

export function consentAsk(mg: Pick<DrawOff, 'sentTo' | 'sentToName' | 'paper'>): string {
  const ask = consentWords(mg);
  return mg.paper ? ask.replace('look at your drawing', 'look at the photo of your drawing') : ask;
}
function consentWords(mg: Pick<DrawOff, 'sentTo' | 'sentToName'>): string {
  const place = criticPlace(mg);
  if (mg.sentTo === 'custom') return `${place.charAt(0).toUpperCase()}${place.slice(1)} will look at your drawing to judge this duel.`;
  if (mg.sentTo && isCriticId(mg.sentTo) && criticInfo(mg.sentTo).passesOn) {
    return `An AI reached through ${place} will look at your drawing to judge this duel: ${place} passes it to the model's maker.`;
  }
  return `An AI at ${place} will look at your drawing to judge this duel.`;
}

export interface DrawOff {
  type: 'draw_off';
  /** consent: the duellists are asked whether their drawing may go to the critic's company (only when it is one), and
   *  on paper whether they have some. photo: on paper only, pens down and the photographs still to come.
   *  stuck: the critic could not judge (its key stopped working, its company did not answer): the drawings are kept
   *  while the host gives it a new key, tries again, or picks the winner. */
  phase: 'consent' | 'prompt_reveal' | 'drawing' | 'photo' | 'judging' | 'stuck' | 'results';
  /** They draw on paper and photograph it (settings.criticDraw; never with a bot in the duel). */
  paper?: true;
  prompt: string;
  participants: PlayerId[];                // the two duelists
  /** The company the drawings go to, fixed when the Draw Off starts (absent: they stay on the server). The room
   *  server sends nothing if the room's critic has changed since: the duellists agreed to this one. */
  sentTo?: CriticCompany;
  /** For the operator's own endpoint: the name the duellists were given for it (from the room's settings). */
  sentToName?: string;
  /** Who has said yes (a bot always has). Only a drawing whose artist said yes is sent. */
  consent?: Record<PlayerId, true>;
  submissions?: Record<PlayerId, string>;
  /** Each duellist's drawing so far, while they draw: for the shared screen and the console only (the projection). */
  live?: Record<PlayerId, string>;
  scores?: Record<PlayerId, DrawOffScore>;
  rankings?: PlayerId[];
  winners?: PlayerId[];                    // one winner, or none when the critic couldn't decide
  failed?: string | null;                  // why the critic couldn't decide
  /** Stuck: what went wrong, in the company's own words. For the console only (the projection). */
  trouble?: string | null;
  stuckUntil?: number;
  /** How many times the host has sent the drawings to the critic again. */
  tries?: number;
  wittyVerdict?: string | null;
  promptRevealEndTime: number;             // (0 while the duellists are still being asked)
  drawingStartTime?: number;
  drawingEndTime?: number;
  /** On paper: how long the room waits for the photographs. */
  photoEndTime?: number;
  /** When the drawings went to the critic: what the screens say while everyone waits goes by it (ui/quips/pick.ts `criticLine`). */
  judgingStartedAt?: number;
  resultsEndTime?: number;
  startedAt: number;
  claims?: Record<string, true>;
  /** The review, read aloud (core/criticVoice.ts); absent: a player reads it. */
  voice?: import('./criticVoice').ReviewVoice | null;
  /** With the results in and a winner: what they take (core/stakes.ts, added by the projection). */
  stakes?: import('./stakes').DuelStakes;
}

export const isDrawOff = (mg: unknown): mg is DrawOff => !!mg && (mg as DrawOff).type === 'draw_off';
const drawOffOf = (game: Game) => (isDrawOff(game.minigame) ? game.minigame : undefined);

/** Is there anything to ask before the prompt: a company to agree to, or paper to find? */
const asks = (mg: DrawOff) => !!mg.sentTo || !!mg.paper;
/** Drawing, or (on paper) photographing: a drawing can be handed in. */
export const mayHandIn = (mg: DrawOff) => mg.phase === 'drawing' || mg.phase === 'photo';

/** The duellists the room still waits on to answer: not asked yet, not a bot, their phone still here. */
export function consentAwaited(game: Game, mg = drawOffOf(game)): PlayerId[] {
  if (!mg || !asks(mg) || mg.phase !== 'consent') return [];
  return mg.participants.filter((p) => !mg.consent?.[p] && !game.players?.[p]?.isBot && game.players?.[p]?.connected !== false);
}

/** May `me` still say yes or no? Until their drawing is in: a duellist whose phone was away when the other answered
 *  is asked when it comes back, and cannot draw until they have said yes. */
export function mayConsent(mg: DrawOff, me: PlayerId): boolean {
  return asks(mg) && mg.participants.includes(me) && !mg.consent?.[me] && !mg.submissions?.[me]
    && (mg.phase === 'consent' || mg.phase === 'prompt_reveal' || mayHandIn(mg));
}

/** What the shared screen and the console say while the duellists are asked: "Waiting for Ada to agree". */
export function consentLine(game: Game, mg: DrawOff): string {
  const waiting = mg.participants.filter((p) => !mg.consent?.[p]).map((p) => nameOf(game, p, 'a duellist'));
  return waiting.length ? `Waiting for ${nameList(waiting)} to ${mg.paper ? 'find paper and a pen' : 'agree'}` : mg.paper ? 'Both have paper' : 'Both agreed';
}

/** May this duellist's drawing go to the critic? (Always, when it stays on the server.) */
export const mayBeJudged = (mg: DrawOff, pid: PlayerId) => !mg.sentTo || !!mg.consent?.[pid];

/** The Game Lab's test of the critic (minigames/lab.ts): no duel behind it, so it ends on its own results. */
const practising = (game: Game) => !!game.currentTurn?.lab;
const thenHost = (game: Game) => (practising(game) ? '' : ' The host picks the winner.');

/** Start it (inside the duel's own transaction): the turn waits in minigame_draw_off. `paper` (the Game Lab): how
 *  they draw this time; a bot may be the other artist then, and its doodle stands in for a photograph. */
export function startDrawOff(tx: Tx, duelists: [PlayerId, PlayerId], ctx: { now: number; rng: Rng }, paper?: boolean) {
  const prompt = pick(DRAW_OFF_PROMPTS, ctx.rng);
  const game = tx.game;
  const sentTo = criticCompany(game.settings);
  const mg: DrawOff = { type: 'draw_off', prompt, participants: duelists, phase: 'prompt_reveal', promptRevealEndTime: ctx.now + PROMPT_REVEAL_MS, startedAt: ctx.now };
  const bots = duelists.filter((p) => game.players?.[p]?.isBot);
  if (paper ?? (config(game.settings).criticDraw === 'paper' && !bots.length)) mg.paper = true;   // (a bot has no paper: its duel is on the phones)
  if (sentTo) mg.sentTo = sentTo;
  if (asks(mg)) {
    if (sentTo === 'custom') mg.sentToName = criticCompanyName('custom', game.settings?.aiCriticCustom);
    if (bots.length) mg.consent = Object.fromEntries(bots.map((p) => [p, true as const]));
    // nobody here to ask (bots, phones away): straight to the prompt; an away duellist is asked when they come back
    if (consentAwaited(game, { ...mg, phase: 'consent' }).length) { mg.phase = 'consent'; mg.promptRevealEndTime = 0; }
  }
  tx.set('minigame', mg).set('currentTurn/phase', 'minigame_draw_off');
  if (mg.phase === 'consent' && mg.paper) tx.event('🎨 AI Art Critic, on paper: the duellists are finding something to draw with', 'duel');
  else if (mg.phase === 'consent') tx.event(`🎨 AI Art Critic: first the duellists are asked, as their drawings would go to ${criticPlace(mg)}`, 'duel');
  else tx.event(`🎨 AI Art Critic: draw "${prompt}"!`, 'duel');
}

/** A duellist's answer. Yes: once nobody is left to ask, the prompt comes up and the clock starts after it. No: the
 *  Draw Off is off for this duel (`callOff`). */
export function drawOffConsent(game: Game, pid: PlayerId, ok: boolean, ctx: { now: number; rng: Rng }): Plan {
  const mg = drawOffOf(game);
  if (!mg || !mayConsent(mg, pid)) return refuse('Nothing to agree to');
  if (!ok) return callOff(game, mg, pid, ctx);
  const tx = new Tx(game).claim(`minigame/consent/${pid}`, true).event(mg.paper ? `📝 ${nameOf(game, pid, 'A duellist')} has paper and is ready to draw` : `👍 ${nameOf(game, pid, 'A duellist')} agrees to the AI critic`, 'duel');
  const after: DrawOff = { ...mg, consent: { ...(mg.consent || {}), [pid]: true } };
  if (mg.phase === 'consent' && !consentAwaited(game, after).length) begin(tx, mg, ctx.now);
  return tx.plan();
}

/** The host's "Start without waiting" (a duellist's phone has gone quiet): the prompt comes up now. Whoever has not
 *  answered is still asked on their phone, and cannot draw until they say yes. */
export function drawOffGo(game: Game, now: number): Plan {
  const mg = drawOffOf(game);
  if (mg?.phase !== 'consent') return refuse('Nobody is being asked');
  const tx = new Tx(game).claim('minigame/claims/consent', true);
  begin(tx, mg, now);
  return tx.event('⏩ The host started the AI Art Critic duel without waiting', 'duel').plan();
}

function begin(tx: Tx, mg: DrawOff, now: number) {
  tx.set('minigame/phase', 'prompt_reveal').set('minigame/promptRevealEndTime', now + PROMPT_REVEAL_MS)
    .event(`🎨 AI Art Critic: draw "${mg.prompt}"!`, 'duel');
}

/** A duellist said no: nobody wins the Draw Off and nothing moves. The wheel picks the duel again from the room's
 *  other games; with none (only AI Art Critic was on), a bot's duel is a coin toss and anyone else's is the host's call. */
function callOff(game: Game, mg: DrawOff, pid: PlayerId, ctx: { now: number; rng: Rng }): Plan {
  if (practising(game)) {
    return new Tx(game).set('minigame', null).set('currentTurn', null)
      .event(`🎨 ${nameOf(game, pid, 'A duellist')} would rather not draw, so the practice is over`, 'duel').plan();
  }
  const tx = new Tx(game).claim('currentTurn/drawOffDeclined', pid)
    .set('minigame', null).set('currentTurn/phase', 'duel').set('currentTurn/duelAppStartedAt', null)
    .event(`🎨 ${nameOf(game, pid, 'A duellist')} would rather not ${mg.sentTo ? `send a drawing to ${criticPlace(mg)}` : 'draw'}, so the AI Art Critic is off`, 'duel');
  let others = duelOptions(game).filter((o) => o.app !== 'draw_off');
  if (!others.length && botDuel(game)) others = [{ name: COIN_TOSS, kind: 'table' }];
  if (!others.length) {
    return tx.set('currentTurn/duelGameOutcome', { status: 'no_contest', reason: 'a duellist chose not to use the AI critic' })
      .event('⚖️ No other duel game is on: the host picks the winner', 'duel').plan();
  }
  const index = Math.floor(ctx.rng() * others.length);
  const choice: DuelGameChoice = { ...others[index], via: 'wheel' };
  const wheel: WheelSpin = { options: others, index, spunAt: ctx.now };
  return tx.set('currentTurn/duelGame', choice).set('currentTurn/wheel', wheel)
    .event(`🎡 The wheel spins again… ${choice.name}!`, 'duel').plan();
}

const drawMs = (mg: DrawOff) => (mg.paper ? PAPER_DRAW_MS : DRAW_OFF_MS);

export function startDrawing(game: Game, now: number): Plan {
  const mg = drawOffOf(game);
  if (mg?.phase !== 'prompt_reveal') return refuse('Not in the prompt reveal');
  return new Tx(game).claim('minigame/claims/prompt_reveal', true)
    .set('minigame/phase', 'drawing').set('minigame/drawingStartTime', now).set('minigame/drawingEndTime', now + drawMs(mg))
    .event(`✏️ Drawing time! ${drawMs(mg) / 1000} seconds to draw "${mg.prompt}"`, 'duel').plan();
}

/** Both drawings are in (or time is up). */
export const everyoneDrew = (mg: DrawOff) => mg.participants.every((p) => mg.submissions?.[p]);

/** On paper, the drawing clock is over: pens down, and the photographs. */
export function pensDown(game: Game, now: number): Plan {
  const mg = drawOffOf(game);
  if (mg?.phase !== 'drawing' || !mg.paper) return refuse('Not drawing on paper');
  return new Tx(game).claim('minigame/claims/drawing', true).set('minigame/phase', 'photo').set('minigame/photoEndTime', now + PHOTO_MS)
    .event('📸 Pens down! Now photograph the drawings', 'duel').plan();
}

/** A photograph never came (a camera that would not open, a phone gone flat): nobody loses for that, the host picks. */
export function photoMissing(game: Game, now: number): Plan {
  const mg = drawOffOf(game);
  if (mg?.phase !== 'photo') return refuse('Nobody is taking a photo');
  const missing = mg.participants.filter((p) => !mg.submissions?.[p]).map((p) => nameOf(game, p, 'a duellist'));
  if (!missing.length) return refuse('Both photos are in');
  const why = `no photo came from ${nameList(missing)}`;
  return new Tx(game).claim('minigame/claims/photo', true).set('minigame/phase', 'results').set('minigame/resultsEndTime', now + RESULTS_MS)
    .set('minigame/winners', []).set('minigame/failed', why).event(`📸 ${why.charAt(0).toUpperCase()}${why.slice(1)}.${thenHost(game)}`, 'duel').plan();
}

export function startJudging(game: Game, now: number): Plan {
  const mg = drawOffOf(game);
  if (!mg || !mayHandIn(mg)) return refuse('Not drawing');
  if (mg.paper && !everyoneDrew(mg)) return refuse('Waiting for the photos');
  return new Tx(game).claim(`minigame/claims/${mg.phase}`, true).set('minigame/phase', 'judging').set('minigame/judgingStartedAt', now).set('minigame/live', null)
    .event('🤖 The AI Art Critic is judging...', 'duel').plan();
}

/** A snapshot of a drawing so far may be this long (a small JPEG; the same limit as Sketch-Off's). */
export const MAX_DRAW_LIVE = 40_000;
/** A duellist's phone sends its drawing so far, for the room to watch it grow on the shared screen. It is never sent
 *  to the critic: only the drawing handed in is. */
export function drawOffLive(game: Game, pid: PlayerId, dataUrl: string): Plan {
  const mg = drawOffOf(game);
  if (mg?.phase !== 'drawing' || !mg.participants.includes(pid) || mg.paper || !mayBeJudged(mg, pid)) return refuse('Nobody is drawing now');
  if (mg.submissions?.[pid]) return refuse('Already handed in');
  if (!/^data:image\/jpeg;base64,/.test(dataUrl) || dataUrl.length > MAX_DRAW_LIVE) return refuse('That snapshot is too big');
  return new Tx(game).set(`minigame/live/${pid}`, dataUrl).plan();
}

const judgingClaim = (mg: DrawOff) => `minigame/claims/judging${mg.tries || ''}`;

/** The critic could not judge, and might yet (a key out of credit, a service that did not answer): the drawings are
 *  kept, and the host is asked on the console. */
export function criticStuck(game: Game, trouble: string, now: number): Plan {
  const mg = drawOffOf(game);
  if (mg?.phase !== 'judging') return refuse('Not judging');
  return new Tx(game).claim(judgingClaim(mg), true).set('minigame/phase', 'stuck').set('minigame/trouble', trouble).set('minigame/stuckUntil', now + STUCK_MS)
    .event(`🤖 The critic couldn't judge (${trouble}). The drawings are kept: the host can bring it back.`, 'duel').plan();
}

/** The host is typing a key: the drawings wait as long again. */
export function stuckLonger(game: Game, now: number): Plan {
  if (drawOffOf(game)?.phase !== 'stuck') return refuse('The critic is not stuck');
  return new Tx(game).set('minigame/stuckUntil', now + STUCK_MS).plan();
}

/** The same drawings go to the critic again (the room server calls it). */
export function judgeAgain(game: Game, now: number): Plan {
  const mg = drawOffOf(game);
  if (mg?.phase !== 'stuck') return refuse('The critic is not stuck');
  const tries = (mg.tries || 0) + 1;
  return new Tx(game).claim(`minigame/claims/again${tries}`, true).set('minigame/phase', 'judging').set('minigame/tries', tries).set('minigame/judgingStartedAt', now)
    .set('minigame/trouble', null).set('minigame/stuckUntil', null).event('🤖 The AI Art Critic is back, and judging...', 'duel').plan();
}

/** The critic is not coming back: the host picks the winner (they pressed it, or nobody did anything in time). */
export function hostPicksInstead(game: Game): Plan {
  if (drawOffOf(game)?.phase !== 'stuck') return refuse('The critic is not stuck');
  if (practising(game)) {   // (no winner to pick: the test says how it ended)
    return new Tx(game).claim('minigame/claims/gaveUp', true).set('minigame/phase', 'results').set('minigame/winners', []).set('minigame/failed', 'it never answered')
      .set('minigame/trouble', null).set('minigame/stuckUntil', null).event('🤖 The critic could not judge the practice drawings', 'duel').plan();
  }
  return new Tx(game).claim('minigame/claims/results', true).set('minigame', null).set('currentTurn/phase', 'duel')
    .set('currentTurn/duelGameOutcome', { status: 'no_contest', reason: 'the critic could not judge' })
    .event('⚖️ The critic could not judge, so the host picks the winner', 'duel').plan();
}

/** The critic's scores: the higher one wins; a tie or a failure leaves it to the host. */
export function judged(game: Game, result: { scores: Record<PlayerId, DrawOffScore>; verdict?: string | null; voice?: import('./criticVoice').ReviewVoice } | { failed: string }, now: number): Plan {
  const mg = drawOffOf(game);
  if (mg?.phase !== 'judging') return refuse('Not judging');
  const tx = new Tx(game).claim(judgingClaim(mg), true).set('minigame/phase', 'results').set('minigame/resultsEndTime', now + RESULTS_MS);
  if ('failed' in result) {
    return tx.set('minigame/winners', []).set('minigame/failed', result.failed)
      .event(`🤖 The critic couldn't judge (${result.failed}).${thenHost(game)}`, 'duel').plan();
  }
  const rankings = [...mg.participants].sort((a, b) => (result.scores[b]?.rating || 0) - (result.scores[a]?.rating || 0));
  const [first, second] = rankings.map((p) => result.scores[p]?.rating || 0);
  const winners = first > second ? [rankings[0]] : [];
  if (winners.length) tx.set('minigame/resultsEndTime', now + RESULTS_READ_MS).set('minigame/voice', result.voice ?? null);
  tx.set('minigame/scores', result.scores).set('minigame/rankings', rankings).set('minigame/winners', winners)
    .set('minigame/wittyVerdict', result.verdict ?? null).set('minigame/failed', winners.length ? null : `a tie at ${first}`);
  if (result.verdict && winners.length) tx.event(`🎭 Art Critic: ${result.verdict}`, 'duel');
  else if (!winners.length) tx.event(`🤖 A tie at ${first}!${thenHost(game)}`, 'duel');
  return tx.plan();
}

/** Back to the duel: with the critic's winner (resolved like any duel game), or for the host to pick. */
export function completeDrawOff(game: Game): Plan {
  const mg = drawOffOf(game);
  const t = game.currentTurn;
  if (mg?.phase !== 'results' || !t || t.lab) return refuse('No AI Art Critic results yet');
  const tx = new Tx(game).claim('minigame/claims/results', true).set('minigame', null).set('currentTurn/phase', 'duel');
  const winner = mg.winners?.[0];
  if (winner) tx.set('currentTurn/duelGameWinner', winner).set('currentTurn/duelAnnounced', winner);   // the results said who won and what they take
  else tx.set('currentTurn/duelGameOutcome', { status: 'no_contest', reason: mg.failed || 'the critic could not decide' });
  return tx.plan();
}
