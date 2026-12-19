// A game made ahead of its party (core/ahead.ts), on the console's lobby: the day, the invitation to send round, and
// the host's own link, which opens this console again from any device.
import { useState } from 'react';
import { dayWords, waitingFor } from '../core/ahead';
import { criticIdOf, criticInfo } from '../core/critics';
import { giftsAhead } from '../core/pledge';
import { hostSeat } from '../net/seats';
import { useJoinUrl } from '../net/lan';
import { useHost } from './HostContext';

/** The host's link: the room and its key after the #, which a browser never sends to a server. */
export const hostLink = (origin: string, room: string, token: string) => `${origin}/host.html#host=${room}.${token}`;

function Copy({ text, label, testid }: { text: string; label: string; testid: string }) {
  const [done, setDone] = useState(false);
  const copy = async () => {
    try { await navigator.clipboard.writeText(text); setDone(true); setTimeout(() => setDone(false), 2000); } catch { /* no clipboard: the text is on the screen to select */ }
  };
  return <button type="button" className="btn btn-secondary ahead-copy" data-testid={testid} onClick={copy}>{done ? 'Copied' : label}</button>;
}

export function AheadCard() {
  const { game, room, tv, cfg, client } = useHost();
  const url = useJoinUrl(room);
  const day = waitingFor(game);
  if (tv || day == null) return null;
  const when = dayWords(day);
  const invite = `You are invited to a YuleDuel gift exchange on ${when}. Join here to see what we are playing${giftsAhead(game) ? ' and to add the gift you are giving' : ''}: ${url}`;
  const token = hostSeat()?.room === room ? hostSeat()!.token : '';
  const mine = token ? hostLink(location.origin, room, token) : '';
  // AI Art Critic's key lives in the room's memory only, and a room that waits days has forgotten it: the host gives
  // it again on the day, in the console's AI critic card
  const critic = criticIdOf(game.settings?.aiCriticBackend);
  const needsKey = cfg.duelAppGames.includes('draw_off') && !!critic && criticInfo(critic).takesKey && !client.critic?.ready;
  return (
    <div className="card ahead-card" data-testid="ahead-card">
      <div className="card-title">The party is on {when}</div>
      <p className="ahead-line">This game is kept until then. Players can join now{giftsAhead(game) ? ', see the games and enter their gift' : ' and see the games'}; you start it on the day.</p>
      <div className="ahead-block">
        <div className="f6-cap">Send this to your players</div>
        <p className="ahead-text" data-testid="ahead-invite">{invite}</p>
        <Copy text={invite} label="Copy the invitation" testid="ahead-copy-invite" />
      </div>
      {needsKey && (
        <div className="ahead-block" data-testid="ahead-critic">
          <div className="f6-cap">On the day: AI Art Critic's key</div>
          <p className="ahead-line">A key is never saved, so a game that waits has none. Before you start, enter it in the <a href="#critic-card">AI critic card</a> on this page. Without one, you pick the winner of an AI Art Critic duel yourself.</p>
        </div>
      )}
      {mine && (
        <div className="ahead-block">
          <div className="f6-cap">Your own link: keep it, do not share it</div>
          <p className="ahead-line">It opens this console again on any device. Anyone who has it can run the game.</p>
          <p className="ahead-text ahead-link" data-testid="ahead-host-link">{mine}</p>
          <Copy text={mine} label="Copy my host link" testid="ahead-copy-host" />
        </div>
      )}
    </div>
  );
}
