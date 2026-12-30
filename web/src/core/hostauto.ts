// What the room does by itself, as data: each step is due at a time (0 = now) and builds a
// plan. The room server arms a timer for the earliest (RoomActor.schedule); the simulated table
// runs the same steps on its virtual clock, so both wait for the table by the same rules.
// A step's key changes when the state it waits on changes, so a timer is re-armed rather
// than fired twice; every plan is claimed, so a step racing a button can't apply twice.
import { bonusDue, startBonus } from './bonus';
import { cupRoundOver, scoreCup } from './minigames/cup';
import { finishUnwrap, UNWRAP_MS } from './pledge';
import { arenaOver } from './tiegame';
import { arenaBegin, arenaCountdown, arenaDeadline, arenaForReal, arenaOf, awaited, PRACTICE_END_MS, RESULT_HOLD_MS } from './minigames/runtime';
import { completeDrawOff, consentAwaited, DRAW_GRACE_MS, drawOffGo, everyoneDrew, hostPicksInstead, isDrawOff, pensDown, photoMissing, startDrawing, startJudging } from './drawoff';
import * as A from './actions';
import { botDuel, duelAppWinner, duelGameStep, SPIN_MS, spinDuelGame, startDuelApp, WHEEL_HOLD_MS } from './duelgame';
import { checkEndgameContinue, keepChoice, resolveDuel, revealAuction, startEndgame } from './duel';
import { duelGoAt, pendingDuel } from './duelready';
import { config } from './settings';
import { refuse } from './tx';
import { voteStatus } from './voting';
import { everyoneDone, GAMES } from './party';
import type { PartyGame } from './party';
import { advanceParty, partyAllReady, partyAwaited } from './partyflow';
import type { Rng } from './rng';
import { giftless, misfitPile } from './rules';
import { betweenTurns, bidProgress } from './turn';
import { filmDeadline, filmStart, filmTimeUp, filmUp } from './film';
import { endIntro, INTRO_MS, scoresOf, showStandings, standingsDue, standingsUntil } from './standings';
import type { Game, Plan } from './types';
import { openVoting } from './voting';
/** The last bid in, the bids are revealed this long after (time to see the last "Sealed", or to change a bid). */
export const REVEAL_BEAT_MS = 2500;
/** An in-app duel game starts this long after the wheel has landed and given way to the game's name. */
export const APP_BEAT_MS = 2000;
/** (the verdict of the last duel has this long on the screens before the Misfit Lottery begins; ui/clock.ts re-exports it) */
export const VERDICT_FIRST_MS = 7000;

export interface AutoStep {
  key: string;
  at: number;                 // when it's due (host clock); 0 = straight away
  quiet: boolean;             // a refusal isn't news (the state moved on)
  run: (game: Game, ctx: { now: number; rng: Rng }) => Plan;
}

/** Last Whack-an-Elf scores land a moment after the clock runs out. */
export const WHACK_GRACE_MS = 1500;
/** A coin toss for a bot's duel waits this long after the wheel's hold ends (when there is no voting to wait for). */
export const TOSS_BEAT_MS = 2500;
const GRACE_MS = 250;
/** The wheel is done on every screen: stopped, and held landed long enough to be seen (nothing may cover it before). */
const wheelDone = (spunAt: number) => spunAt + SPIN_MS + WHEEL_HOLD_MS;

export function hostAuto(game: Game): AutoStep[] {
  if (cupRoundOver(game)) {
    const arena = arenaOf(game);
    const at = arena ? (arena.endedAt ?? 0) + RESULT_HOLD_MS : (game.minigame as PartyGame).phaseEndsAt;
    return [{ key: 'cup-score-' + game.cup!.round, at, quiet: true, run: scoreCup }];
  }
  // the how-to-play film: nothing else happens until it is over, skipped, or known not to be playing anywhere
  if (game.film) return [{ key: `film|${filmStart(game)}|${!!game.film.rolling}|${filmUp(game)}`, at: filmDeadline(game), quiet: true, run: filmTimeUp }];
  const out: AutoStep[] = [];
  const t = game.currentTurn;
  const mg = game.minigame as PartyGame | undefined;

  // party games: one timer per phase; move on early when everyone's done
  // (a Game Lab game keeps its results up until the host plays again or leaves)
  if (mg && mg.type in GAMES && !(mg.minigameGoal === 'lab' && mg.phase === 'results')) {
    const from = mg.phase;
    const done = everyoneDone(mg);
    const grace = from === 'playing' && mg.type === 'whack_elf' ? WHACK_GRACE_MS : GRACE_MS;
    // (an intro that waits for the table has no clock: the last Ready sets it; if the last one waited for drops, the room does)
    if (mg.phase === 'intro' && mg.awaiting) {
      if (!partyAwaited(game, mg).length) out.push({ key: `party|${mg.seed}|allready`, at: 0, quiet: true, run: (g, ctx) => partyAllReady(g, ctx.now) });
    } else out.push({ key: `party|${mg.seed}|${from}|${done}|${mg.phaseEndsAt}`, at: done ? 0 : mg.phaseEndsAt + grace, quiet: true,
      run: (g, ctx) => advanceParty(g, from, ctx.now) });
  }

  // duel voting opens once the table knows which duel it is (after the wheel has stopped and been seen)
  const step = duelGameStep(game);
  const duelKey = t?.phase === 'duel' ? `${t.challengerId}|${t.defenderId}|${t.giftId}|${!!t.isTiebreak}` : null;
  const spunAt = typeof t?.wheel?.spunAt === 'number' ? t.wheel.spunAt : null;
  if (duelKey && !t!.isTiebreak && t!.voteEndsAt == null && !step) {
    out.push({ key: `vote|${duelKey}|${spunAt}`, at: spunAt == null ? 0 : wheelDone(spunAt), quiet: true,
      run: (g, ctx) => openVoting(g, ctx.now) });
  }

  // the wheel picks the duel when nobody is really defending (or the house always spins)
  if (duelKey && step === 'wheel') {
    out.push({ key: `spin|${duelKey}`, at: 0, quiet: true, run: (g, ctx) => spinDuelGame(g, ctx) });
  }

  // a bot is duelling and it is not one of the app's games: nobody can play it in the room, so the room tosses a coin,
  // once the table has had its time to call it (or a beat after the wheel stops)
  if (duelKey && !step && botDuel(game) && t!.duelGame?.kind !== 'app' && !duelAppWinner(t) && t!.challengerId && t!.defenderId) {
    const c = t!.challengerId, d = t!.defenderId, tie = !!t!.isTiebreak;
    out.push({ key: `toss|${duelKey}`, at: typeof t!.voteEndsAt === 'number' ? t!.voteEndsAt : spunAt == null ? 0 : wheelDone(spunAt) + TOSS_BEAT_MS, quiet: true,
      run: (g, ctx) => {
        const winner = ctx.rng() < 0.5 ? c : d;
        const plan = tie ? A.recordTiebreakWinner(g, winner) : resolveDuel(g, winner, ctx.now);
        if (!plan.error) plan.events.unshift({ text: `🪙 A bot was duelling: a coin toss, and it fell to ${g.players?.[winner]?.name || 'someone'}`, kind: 'duel' });
        return plan;
      } });
  }

  // Steps the room takes so the table never waits on the host; their buttons stay on the console as overrides.
  // - a duel starts when both duelists have said they are ready
  const go = duelGoAt(game);
  if (go != null && t) {
    out.push({ key: `duelgo|${t.phase}|${t.giftId}|${t.openerId}|${t.activePlayerId}|${t.challengerId}|${t.yieldC1}`, at: go, quiet: true,
      run: (g, ctx) => pendingDuel(g)?.start(g, ctx) ?? refuse('No duel is waiting') });
  }
  // - an in-app duel game starts by itself once the table has called the duel (the game has its own Ready stage)
  if (duelKey && !step && !t!.isTiebreak && t!.duelGame?.kind === 'app' && !t!.duelGameOutcome && t!.duelAppStartedAt == null && !duelAppWinner(t)) {
    const votes = voteStatus(game, 0);
    const calling = !t!.voteClosed && votes.eligible.length > 0 && config(game.settings).voteWindow > 0;
    if (!calling || t!.voteEndsAt != null) {
      // (not before the wheel has stopped on every screen, held where it landed, and the game's name has been up a beat)
      const shown = spunAt != null ? wheelDone(spunAt) + APP_BEAT_MS : typeof t!.duelGameAt === 'number' ? t!.duelGameAt + APP_BEAT_MS : 0;
      // (the key names the game and the spin: after a declined AI Art Critic the wheel spins again for this duel)
      out.push({ key: `appgo|${duelKey}|${t!.duelGame.app}|${spunAt ?? t!.duelGameAt}|${votes.waiting.length}`, at: Math.max(shown, calling && votes.waiting.length ? t!.voteEndsAt! : 0), quiet: true, run: (g, ctx) => startDuelApp(g, ctx) });
    }
  }
  // - the bids are revealed a moment after the last one is in (a bid can still be changed until then)
  if (t && (t.phase === 'bidding' || t.phase === 'endgame_bidding')) {
    if (bidProgress(game, t, { connectedOnly: true }).allIn) {   // (a phone that dropped is not waited for)
      const last = Math.max(0, ...Object.values(t.bids || {}).map((b) => b.submittedAt || 0));
      const phase = t.phase;
      out.push({ key: `reveal|${phase}|${t.giftId ?? t.misfitId}|${last}`, at: last + REVEAL_BEAT_MS, quiet: true, run: (g) => (phase === 'bidding' ? A.revealBids(g) : revealAuction(g)) });
    }
  }
  // - the loser of a duel is choosing which gift to keep: left alone until the time is up, they keep their own
  if (game.currentTurn?.phase === 'keep_choice' && game.currentTurn.keep) {
    const k = game.currentTurn.keep;
    out.push({ key: `keep|${k.pid}|${k.endsAt}`, at: k.endsAt, quiet: true, run: (g, ctx) => keepChoice(g, false, ctx.now) });
  }
  // - a turn is over: the next name is drawn (settings.autoDraw; they name their gift on their phone); everyone has a gift:
  //   the night ends. Both after the last duel's verdict has had its time on the screens.
  const verdictOver = typeof game.lastDuel?.at === 'number' ? game.lastDuel.at + VERDICT_FIRST_MS : 0;
  const between = betweenTurns(game);
  // - the game has just started: the opening word stays on the shared screen until the host presses Continue, or this long
  if (typeof game.intro === 'number') out.push({ key: `intro|${game.intro}`, at: game.intro + INTRO_MS, quiet: true, run: (g) => endIntro(g) });
  // - a turn is over and somebody's Party Score has changed: the board goes up with who moved, and what comes next
  //   (the next name, a bonus round, the Misfit Lottery) waits for it. Not before the end: the ceremony has the standings.
  const board = !!between && between.next !== 'done' && standingsDue(game);
  if (board) out.push({ key: `standings|${JSON.stringify(scoresOf(game))}`, at: verdictOver, quiet: true, run: (g, ctx) => showStandings(g, ctx.now) });
  const afterVerdict = Math.max(verdictOver, between && between.next !== 'done' ? standingsUntil(game) : 0, typeof game.intro === 'number' ? game.intro + INTRO_MS : 0);
  // - the host asked for a bonus round during a turn: it starts now that the turn is over, whoever draws the names
  if (between && !board && game.bonus?.queued) out.push({ key: `bonusq|${game.bonus?.count || 0}|${Object.keys(game.gifts || {}).length}`, at: afterVerdict, quiet: true, run: (g, ctx) => (bonusDue(g, ctx.now) ? startBonus(g, ctx) : refuse('No bonus round is waiting')) });
  if (between && !board && !game.bonus?.queued && config(game.settings).autoDraw) {
    // (a bonus round first, when the game is on course to end well short of its length: core/bonus.ts; the key
    // counts the rounds, so the step runs again once one is over)
    if (between.next === 'draw') out.push({ key: `autodraw|${between.bag}|${between.wrapped}|${game.bonus?.count || 0}|${game.bonus?.queued ? 'q' : ''}`, at: afterVerdict, quiet: true, run: (g, ctx) => (bonusDue(g, ctx.now) ? startBonus(g, ctx) : A.drawPlayer(g, ctx)) });
    else if (between.next === 'done') out.push({ key: `autoend|${Object.keys(game.gifts || {}).length}`, at: afterVerdict, quiet: true, run: (g) => A.endGame(g) });
  }
  // - every gift is open and some are still in the bag: the Misfit Lottery begins (after the last duel's verdict)
  if (!board && between?.next === 'endgame' && between.misfits > 0 && !game.bonus?.queued) {
    out.push({ key: `endgame|${between.bag}|${between.misfits}`, at: afterVerdict, quiet: true, run: (g) => startEndgame(g) });
  }

  // gifts entered beforehand: the unwrap has played on every screen, bidding opens
  if (t?.phase === 'unwrapping') out.push({ key: `unwrap|${t.openerId}|${t.unwrapAt}`, at: (t.unwrapAt || 0) + UNWRAP_MS, quiet: true, run: (g, ctx) => finishUnwrap(g, `gift_${ctx.now}`, ctx.now) });

  // an in-app duel game decided it: settle the duel with that winner
  const appWinner = duelAppWinner(t);
  if (appWinner) {
    out.push({ key: `app|${appWinner}|${t!.duelAppStartedAt}`, at: 0, quiet: true, run: (g, ctx) => resolveDuel(g, appWinner, ctx.now) });
  }

  // AI Art Critic: the prompt, the drawing clock (over early once both drew), then back to the duel
  // after the results. Judging is the room server's: it calls the critic.
  const dOff = game.minigame;
  if (isDrawOff(dOff)) {
    const s = dOff.startedAt;
    // asked before a drawing goes to another company: nobody left to wait for (a phone dropped after the other said yes)
    if (dOff.phase === 'consent' && !consentAwaited(game, dOff).length) out.push({ key: `draw|${s}|asked`, at: 0, quiet: true, run: (g, ctx) => drawOffGo(g, ctx.now) });
    if (dOff.phase === 'prompt_reveal') out.push({ key: `draw|${s}|reveal`, at: dOff.promptRevealEndTime, quiet: true, run: (g, ctx) => startDrawing(g, ctx.now) });
    if (dOff.phase === 'drawing') {
      const done = everyoneDrew(dOff);
      if (dOff.paper && !done) out.push({ key: `draw|${s}|pens`, at: dOff.drawingEndTime || 0, quiet: true, run: (g, ctx) => pensDown(g, ctx.now) });
      else out.push({ key: `draw|${s}|drawing|${done}`, at: done ? 0 : (dOff.drawingEndTime || 0) + DRAW_GRACE_MS, quiet: true, run: (g, ctx) => startJudging(g, ctx.now) });
    }
    if (dOff.phase === 'photo') {
      const done = everyoneDrew(dOff);
      out.push({ key: `draw|${s}|photo|${done}`, at: done ? 0 : dOff.photoEndTime || 0, quiet: true, run: (g, ctx) => (done ? startJudging(g, ctx.now) : photoMissing(g, ctx.now)) });
    }
    // the critic could not judge, and the host has done nothing about it: they pick the winner
    if (dOff.phase === 'stuck') out.push({ key: `draw|${s}|stuck|${dOff.stuckUntil}`, at: dOff.stuckUntil || 0, quiet: true, run: (g) => hostPicksInstead(g) });
    // (the Game Lab's test keeps its results up until the host plays again or leaves)
    if (dOff.phase === 'results' && !t?.lab) out.push({ key: `draw|${s}|results`, at: dOff.resultsEndTime || 0, quiet: true, run: (g) => completeDrawOff(g) });
  }

  // a runtime mini-game: each pending deadline, then back to the duel once it's over
  const arena = arenaOf(game);
  if (arena?.lifecycle === 'active') {
    for (const d of arena.deadlines) out.push({ key: `arena|${arena.instanceId}|${d.id}|${d.at}`, at: d.at, quiet: true, run: (g, ctx) => arenaDeadline(g, d.id, ctx) });
  }
  // a practice round gives way to the real game when its time is up, or a moment after it ended by itself
  const practiceOver = !!arena?.practice && arena.lifecycle === 'completed' && arena.endedAt != null;
  if (arena?.practice && ((arena.lifecycle === 'active' && arena.practice.endsAt != null) || practiceOver)) {
    const at = practiceOver ? arena.endedAt! + PRACTICE_END_MS : arena.practice.endsAt!;
    out.push({ key: `arena|${arena.instanceId}|real|${at}`, at, quiet: true, run: (g, ctx) => arenaForReal(g, ctx) });
  }
  // before it starts: the countdown once nobody is left to wait for (the last one ready starts it themselves;
  // this is for a phone that dropped), then the start
  if (arena?.lifecycle === 'briefing') {
    const goAt = arena.briefing?.goAt;
    if (goAt) out.push({ key: `arena|${arena.instanceId}|begin|${goAt}`, at: goAt, quiet: true, run: (g, ctx) => arenaBegin(g, ctx.now) });
    else if (!awaited(game, arena).length) out.push({ key: `arena|${arena.instanceId}|allready`, at: 0, quiet: true, run: (g, ctx) => arenaCountdown(g, ctx.now) });
  }
  // (a Game Lab game keeps its result on the screens until the host plays again or leaves)
  if (arena && (arena.lifecycle === 'completed' || arena.lifecycle === 'cancelled') && !t?.lab && !practiceOver) {
    // its ending stays on the screens for a few seconds first (a game the host stopped has no ending to show)
    out.push({ key: `arena|${arena.instanceId}|handoff`, at: arena.endedAt ? arena.endedAt + RESULT_HOLD_MS : 0, quiet: true, run: (g, ctx) => arenaOver(g, ctx) });
  }

  // ties start their party game themselves (once per turn)
  if (t?.phase === 'tiebreaker_pending') {
    const c1 = t.tiebreakerC1!, c2 = t.tiebreakerC2!;
    out.push({ key: `tie|${t.giftId}|${t.openerId}`, at: 0, quiet: false, run: (g, ctx) => A.startTiebreaker(g, c1, c2, ctx) });
  }

  // the Misfit Lottery between two turns: the next giftless player is drawn, or the game is over.
  // From the state, so a room that was restarted or put away in between still moves on. (Giftless
  // players with no Misfit left: nothing to draw, the host ends the game.)
  if (game.phase === 'endgame' && !t) {
    const bag = giftless(game).length, pile = misfitPile(game).length;
    if (!bag || pile) out.push({ key: `lottery|${bag}|${pile}`, at: 0, quiet: true, run: (g, ctx) => checkEndgameContinue(g, ctx.rng) });
  }
  return out;
}
