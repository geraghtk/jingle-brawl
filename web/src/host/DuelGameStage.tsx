// What the duellists play, on the shared screen: the defender picking, the wheel spinning and then held where it landed, then the duel itself. The winner buttons wait until it's known.
import { roomGameHow } from '../core/settings';
import { roomGameSteps } from '../core/minigames/roomHowTo';
import { useState } from 'react';
import { duelAppInfo, duelGameStep, duelOptions, duelPicker, SPIN_MS, UNDER, WHEEL_HOLD_MS, maxPlayers, seriesOf, whoPlays } from '../core/duelgame';
import { nameOf } from '../core/names';
import { useServerOffset } from '../net/hooks';
import { DuelWheel, iconMissing, useWheelPhase } from '../ui/DuelWheel';
import { wheelIcon } from '../ui/wheelLayout';
import { Confetti } from '../ui/motion';
import { useHost } from './HostContext';
import { Glyphs, Icon } from '../ui/icons';

/** A takeover this soon after the wheel's hold ends is the moment itself (it slams in); later, a screen that
 *  opens on it just shows the name. */
const FRESH_MS = 1500;

export function useDuelGame() {
  const { game } = useHost();
  const offset = useServerOffset();
  const t = game.currentTurn;
  const step = duelGameStep(game);
  const spunAt = typeof t?.wheel?.spunAt === 'number' ? t.wheel.spunAt : undefined;
  const wheel = useWheelPhase(spunAt, offset);       // re-renders at the stop and at the end of the hold
  const wheelUp = wheel === 'spinning' || wheel === 'landed';
  return { step, choice: t?.duelGame, wheelUp, ready: !step && !wheelUp, offset };
}

export function DuelGameStage({ compact = false }: { compact?: boolean }) {
  const { game } = useHost();
  const t = game.currentTurn;
  const { step, choice, wheelUp, offset } = useDuelGame();
  const name = (id?: string) => nameOf(game, id, 'Someone');
  if (!t || (!step && !choice)) return null; // duel picking is off

  const picker = duelPicker(game);
  const youngPick = picker != null && (game.players?.[picker]?.age ?? 99) < UNDER;
  if (step === 'picker') {
    return (
      <div className="duel-game-stage picking" data-testid="duel-game-stage">
        <div className="dgs-title"><Icon name="target" /> {name(picker!)} is picking the duel{youngPick && <span className="dgs-rule"> · under-16 rule</span>}</div>
        <div className="dgs-options">
          {duelOptions(game).map((o) => {
            const who = whoPlays(o.app, Object.keys(game.players || {}).length);
            const capped = (app?: string) => (maxPlayers(app) ?? Infinity) < Object.keys(game.players || {}).length;
            return <span key={o.name} className="dgs-option">{o.kind === 'app' && o.app && <><Glyphs>{duelAppInfo(o.app)?.emoji}</Glyphs> </>}{o.name}{who && who !== 'duelists' && <small className="dgs-who"> · {who === 'teams' ? 'teams' : 'everyone'}{capped(o.app) ? (seriesOf(o.app) ? `, best of ${seriesOf(o.app)}` : `, ${maxPlayers(o.app)} at a time`) : ''}</small>}</span>;
          })}
        </div>
      </div>
    );
  }
  if (step === 'wheel' || (wheelUp && t.wheel)) {
    return (
      <div className={`duel-game-stage wheel${compact ? ' compact' : ''}`} data-testid="duel-game-stage">
        {t.wheel
          // (the tiebreak's wheel on the shared screen is about 32 units: names under 1.6 units give way to icons)
          ? <DuelWheel spin={t.wheel} offset={offset} size={compact ? 346 : 560} minPx={compact ? 17 : undefined} sound="full" />
          : <div className="dgs-title"><Icon name="wheel" /> Spinning the wheel…</div>}
      </div>
    );
  }
  return <ChosenDuel by={choice!.via === 'wheel' ? 'the wheel picked' : `${name(picker ?? t.defenderId)} picked it`} spunAt={choice!.via === 'wheel' ? t.wheel?.spunAt : undefined} />;
}

/** The duel's name, once known. Straight after the wheel it slams in, and on the shared screen paper falls. */
function ChosenDuel({ by, spunAt }: { by: string; spunAt?: unknown }) {
  const { game } = useHost();
  const offset = useServerOffset();
  const choice = game.currentTurn!.duelGame!;
  const steps = choice.kind === 'table' ? roomGameSteps(game.settings, choice.name) : undefined;
  const [fresh] = useState(() => typeof spunAt === 'number' && Date.now() + offset < spunAt + SPIN_MS + WHEEL_HOLD_MS + FRESH_MS);
  return (
    <div className="duel-game-stage chosen" data-testid="duel-game-stage">
      {fresh && <div className="dgs-confetti"><Confetti n={70} seed={Number(spunAt) % 997} /></div>}
      <span className={`dgs-k${fresh ? ' mo-fade' : ''}`}>The duel</span>
      <span className={`dgs-game f6-disp${fresh ? ' mo-slam' : ''}`} data-testid="duel-game-name"><img className="yd-icon" src={wheelIcon(choice)} alt="" draggable={false} onError={iconMissing} /> {choice.name}</span>
      {choice.kind === 'table' && roomGameHow(game.settings, choice.name) && <span className={`dgs-how${fresh ? ' mo-fade' : ''}`} data-testid="duel-game-how">{roomGameHow(game.settings, choice.name)}</span>}
      <span className={`dgs-by${fresh ? ' mo-fade' : ''}`}>{by}</span>
      {/* how it is set up and played, while the two get ready */}
      {steps && <ol className={`dgs-steps${fresh ? ' mo-fade' : ''}`} data-testid="duel-game-steps">{steps.map((s) => <li key={s}>{s}</li>)}</ol>}
    </div>
  );
}
