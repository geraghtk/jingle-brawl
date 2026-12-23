// The line that says what the AI Art Critic is doing while the room waits for it: it changes every few seconds, on the
// shared screen, the console and the phones alike (quips/pick.ts `criticLine`).
import type { Game } from '../core/types';
import { useServerNow } from '../net/hooks';
import { criticLine } from './quips/pick';

export function CriticLine({ game }: { game: Game }) {
  const line = criticLine(game, useServerNow(250));
  return <span key={line} className="critic-line mo-up">{line}</span>;
}
