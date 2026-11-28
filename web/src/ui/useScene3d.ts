// The mount every three.js stage shares: load the scene (the stage's own dynamic import, so a phone never
// loads three.js), run a frame loop that outlives renders, follow the window's size, and clean up.
import { useEffect, useRef, useState } from 'react';
import type { MutableRefObject, RefObject } from 'react';

/** What a stage keeps current each render for the frame loop to read (the loop outlives renders). */
export interface SceneLive { offset: number; pausedAt?: number | null }

/** The screen's clock for a frame: frozen while paused, else the server's time. */
export const sceneNow = (live: SceneLive): number => live.pausedAt ?? Date.now() + live.offset;

/**
 * `load(canvas)` imports and builds the scene (put the `import()` inside it); `onFrame(scene, now, live)` draws
 * one frame. Runs once per mount (the arena keys a stage by its game). `failed` is true when there is no WebGL.
 */
export function useScene3d<S extends { resize(): void; dispose(): void }, L extends SceneLive>(
  load: (canvas: HTMLCanvasElement) => Promise<S>,
  live: MutableRefObject<L>,
  onFrame: (scene: S, now: number, live: L) => void,
): { canvasRef: RefObject<HTMLCanvasElement>; failed: boolean } {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let scene: S | null = null, raf = 0, gone = false;
    const onResize = () => scene?.resize();
    const canvas = canvasRef.current;
    if (canvas) load(canvas).then((s) => {
      if (gone || !canvasRef.current) { s.dispose(); return; }
      scene = s;
      window.addEventListener('resize', onResize);
      const loop = () => {
        const l = live.current;
        onFrame(scene!, sceneNow(l), l);
        raf = requestAnimationFrame(loop);
      };
      raf = requestAnimationFrame(loop);
    }).catch(() => setFailed(true));
    return () => { gone = true; cancelAnimationFrame(raf); window.removeEventListener('resize', onResize); scene?.dispose(); };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  return { canvasRef, failed };
}
