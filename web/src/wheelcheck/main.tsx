// The wheel check (a dev page, npm run dev, then /wheel-check.html): the duel wheel on its own, for judging it
// without playing a game to a duel. ?n=11&index=3&size=700&stage=tv|console|phone&names=A|B|C&sound=full
// "Spin" starts a spin on this page's clock; tools/shots/wheel-burst.mjs calls window.__spin() and photographs it.
import { StrictMode, useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import '../ui/frost.css';
import '../host/host.css';
import { SPIN_MS, WHEEL_HOLD_MS } from '../core/duelgame';
import type { DuelGameOption, WheelSpin } from '../core/duelgame';
import { DuelWheel, useWheelPhase } from '../ui/DuelWheel';
import { Confetti } from '../ui/motion';
import { wheelIcon } from '../ui/wheelLayout';
import './wheelcheck.css';

const ALL: DuelGameOption[] = [
  { name: 'Rock, Paper, Scissors', kind: 'table' }, { name: 'The Great Gift Conveyor', kind: 'app', app: 'gift_conveyor' },
  { name: 'Nutcracker Knockout', kind: 'app', app: 'nutcracker_knockout' }, { name: 'Thumb War', kind: 'table' },
  { name: 'Mecha Santa Mayhem', kind: 'app', app: 'mecha_santa' }, { name: 'Pass the Gremlin', kind: 'app', app: 'pass_the_gremlin' },
  { name: 'Elf Tower Wars', kind: 'app', app: 'elf_tower_wars' }, { name: 'Reindeer Ring Toss', kind: 'app', app: 'reindeer_ring_toss' },
  { name: 'Whack-an-Elf', kind: 'app', app: 'whack_elf' }, { name: 'Sketch-Off', kind: 'app', app: 'sketch_off' },
  { name: 'Staring Contest', kind: 'table' }, { name: 'AI Art Critic', kind: 'app', app: 'draw_off' },
  { name: 'Arm Wrestle', kind: 'table' }, { name: 'Odds & Evens', kind: 'table' }, { name: 'Coin toss', kind: 'table' }, { name: 'Hot Potato', kind: 'table' },
];

const q = new URLSearchParams(location.search);
const stage = (q.get('stage') || 'console') as 'tv' | 'console' | 'phone';
const size = Number(q.get('size') || (stage === 'tv' ? 700 : stage === 'phone' ? 230 : 300));
const given = q.get('names')?.split('|').map((name) => ({ name, kind: 'table' as const }));
const options = given ?? ALL.slice(0, Number(q.get('n') || 6));
const index = Math.min(options.length - 1, Number(q.get('index') || 0));
const sound = (q.get('sound') || 'off') as 'full' | 'soft' | 'off';

declare global { interface Window { __spin?: (at?: number) => number } }

function Check() {
  const [spin, setSpin] = useState<WheelSpin>({ options, index, spunAt: Date.now() - SPIN_MS - 60_000 });
  const phase = useWheelPhase(spin.spunAt as number, 0);
  useEffect(() => {
    window.__spin = (at = Date.now() + 200) => { setSpin({ options, index, spunAt: at }); return at; };
  }, []);
  const spun = (spin.spunAt as number) > Date.now() - 60_000;        // before the first spin: the wheel at rest, landed
  const up = !spun || phase !== 'gone' || q.has('stay');
  const chosen = options[index];
  const fresh = Date.now() < (spin.spunAt as number) + SPIN_MS + WHEEL_HOLD_MS + 1500;
  return (
    <main className={`wc wc-${stage}`}>
      <div className="wc-bar">
        <button type="button" onClick={() => window.__spin?.()}>Spin</button>
        <span>{options.length} options · lands on {chosen.name} · {size} px · {stage}</span>
      </div>
      <div className="wc-frame" style={{ ['--wc-size' as string]: `${size}px` }}>
        {up ? (
          <div className="duel-game-stage wheel" data-testid="duel-game-stage">
            <DuelWheel key={String(spin.spunAt)} spin={spin} offset={0} size={size} sound={sound} minPx={stage === 'phone' ? 7 : undefined} iconsOnly={stage === 'phone' && options.length > 8} />
          </div>
        ) : (
          <div className="duel-game-stage chosen" data-testid="duel-game-stage">
            {fresh && stage === 'tv' && <div className="dgs-confetti"><Confetti n={70} seed={(spin.spunAt as number) % 997} /></div>}
            <span className={`dgs-k${fresh ? ' mo-fade' : ''}`}>The duel</span>
            <span className={`dgs-game f6-disp${fresh ? ' mo-slam' : ''}`} data-testid="duel-game-name">
              <img className="yd-icon" src={wheelIcon(chosen)} alt="" /> {chosen.name}
            </span>
            <span className={`dgs-by${fresh ? ' mo-fade' : ''}`}>the wheel picked</span>
          </div>
        )}
      </div>
    </main>
  );
}

createRoot(document.getElementById('root')!).render(<StrictMode><Check /></StrictMode>);
