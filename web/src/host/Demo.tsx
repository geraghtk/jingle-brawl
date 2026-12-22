// A demonstration of a mini-game on the shared screen, beside its instructions (core/minigames/demo): a short scripted
// match on the game's own engine, drawn by the game's own stage, on a clock that runs slow and stands still while a
// caption says what is happening. It plays round and round until everyone is ready.
import { useEffect, useRef, useState } from 'react';
import { DemoRun, demoAt } from '../core/minigames/demo/runner';
import { demoFor } from '../core/minigames/demo/scripts';
import { OffsetProvider } from '../net/hooks';
import { HostOverride } from './HostContext';
import { STAGES } from './stages';
import '../ui/demo.css';

/** The demo's picture is redrawn this often (its 3D scenes draw every frame from the last one). */
const FRAME_MS = 40;

export function Demo({ gameId }: { gameId: string }) {
  const script = demoFor(gameId);
  const Stage = STAGES[gameId];
  const started = useRef(performance.now());
  const run = useRef<{ lap: number; run: DemoRun } | null>(null);
  const [, tick] = useState(0);
  useEffect(() => { const id = setInterval(() => tick((n) => (n + 1) % 1_000_000), FRAME_MS); return () => clearInterval(id); }, []);
  if (!script || !Stage) return null;
  const at = demoAt(script, performance.now() - started.current);
  if (!run.current || run.current.lap !== at.lap) run.current = { lap: at.lap, run: new DemoRun(script) };   // round again: a new game
  const seen = run.current.run.view(at.t);
  if (!seen) return null;
  return (
    <div className="demo" data-testid="demo" data-demo-game={gameId}>
      <span className="demo-tag">Watch how it goes</span>
      <div className="demo-stage">
        <HostOverride game={seen.game}>
          <OffsetProvider offset={0}><Stage /></OffsetProvider>
        </HostOverride>
      </div>
      <p className={`demo-caption${at.held ? ' held' : ''}`} role="status" data-testid="demo-caption" key={at.caption}>{at.caption}</p>
    </div>
  );
}
