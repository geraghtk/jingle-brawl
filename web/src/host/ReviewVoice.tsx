// AI Art Critic's review, read aloud on the shared screen: the room server has made the sound (core/criticVoice.ts), and
// this plays it. It goes through the page's own sound rig, so it is allowed to play once the screen's sound is, and the
// sound button silences it.
import { useEffect, useRef } from 'react';
import type { ReviewVoice as Voice } from '../core/criticVoice';
import { getRig, muted, wake } from '../ui/sound';

/** A screen opened later than this into the reading does not start it from the top. */
const LATE_MS = 10_000;

export function ReviewVoice({ room, voice, now }: { room: string; voice: Voice; now: number }) {
  const clock = useRef(now); clock.current = now;
  const { id, at = 0, stopped, state } = voice;
  useEffect(() => {
    if (state !== 'ready' || !id || stopped || clock.current - at > LATE_MS) return;
    const rig = getRig();
    if (!rig) return;
    let off = false, src: AudioBufferSourceNode | null = null, poll = 0;
    (async () => {
      const res = await fetch(`/api/rooms/${encodeURIComponent(room)}/review/${encodeURIComponent(id)}`);
      if (!res.ok) return;
      const buffer = await rig.ctx.decodeAudioData(await res.arrayBuffer());
      if (off) return;
      wake(rig.ctx);
      const gain = rig.ctx.createGain();
      const level = () => { gain.gain.value = muted() ? 0 : 1.4; };        // (over the rig's own trim: speech sits above the cues)
      level();
      poll = window.setInterval(level, 250);
      src = rig.ctx.createBufferSource();
      src.buffer = buffer;
      src.connect(gain).connect(rig.out);
      src.onended = () => window.clearInterval(poll);
      src.start();
      document.documentElement.dataset.reading = id;                       // (for the tests: a voice has begun)
    })().catch(() => { /* the words are on the screen */ });
    return () => { off = true; window.clearInterval(poll); try { src?.stop(); } catch { /* not started */ } delete document.documentElement.dataset.reading; };
  }, [room, id, at, stopped, state]);
  return null;
}
