import { useState, type ReactNode } from 'react';
import type { Game } from '../core/types';
import type { RoomClient } from '../net/client';
import { CUP_ROUNDS, cupGames, cupRoster, humans } from '../core/minigames/cup';
import { labGames } from '../core/minigames/lab';

const labels = Object.fromEntries(labGames().map(g => [g.id, g.label]));

export function CupBoard({ game, client, me, pairing }: { game: Game; client: RoomClient; me?: string; pairing?: ReactNode }) {
  const cup = game.cup!;
  const roster = cup.players ?? cupRoster(game);
  const choices = cupGames(roster.length);
  const defaults = [roster.length <= 2 ? 'nutcracker_knockout' : 'reindeer_ring_toss', 'whack_elf', 'gift_conveyor'];
  const [picks, setPicks] = useState<string[]>([]);
  // how many rounds: the host's choice before the start (the lineup, once locked, says it from then on)
  const [count, setCount] = useState<number>(CUP_ROUNDS.usual);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  // a round the host has not chosen starts on the usual three, then on the games that fit, in turn
  const fallback = (i: number) => (i < defaults.length && choices.some(g => g.id === defaults[i]) ? defaults[i] : choices[i % Math.max(1, choices.length)]?.id ?? defaults[0]);
  const lineup = cup.lineup ?? Array.from({ length: count }, (_x, i) => (choices.some(g => g.id === picks[i]) ? picks[i] : fallback(i)));
  const rounds = lineup.length;
  const standings = [...roster].sort((a,b) => (cup.scores?.[b] ?? 0) - (cup.scores?.[a] ?? 0));
  const isHost = !!me && me === cup.host;
  const ready = cup.phase === 'lobby';
  const finished = cup.phase === 'finished';
  async function play() {
    setBusy(true);
    const ack = await client.send({ type: 'cup_play', index: cup.round, ...(ready ? { lineup } : {}) });
    setError(ack.ok ? '' : ack.error || 'Try again.');
    setBusy(false);
  }
  return <main className={'practice-card cup-board' + (me ? '' : ' cup-shared')}>
    {finished && <img className="cup-trophy" alt="" src="/art/icons/trophy.webp" />}
    <h1>{ready ? 'Mini-game Cup' : finished ? 'Cup podium' : 'Cup standings'}</h1>
    {ready ? <>
      {pairing}
      <p>{humans(game).length ? 'Players: ' + humans(game).map(id => game.players![id].name).join(', ') : 'The first phone to join hosts the cup.'}</p>
      {isHost && <><p>Choose how many rounds, and the game for each. A cup needs at least two players: invite friends before you start.</p>
      <label>Rounds<select data-testid="cup-rounds" value={count} onChange={e => setCount(Number(e.target.value))}>
        {Array.from({ length: CUP_ROUNDS.max - CUP_ROUNDS.min + 1 }, (_x, i) => CUP_ROUNDS.min + i).map(n => <option key={n} value={n}>{n}</option>)}</select></label>
      {lineup.map((id,i) => <label key={i}>Round {i + 1}<select value={id} onChange={e => setPicks(lineup.map((old,j) => i === j ? e.target.value : old))}>
        {choices.map(g => <option key={g.id} value={g.id}>{g.label}</option>)}</select></label>)}</>}
      {me && !isHost && <p>Your phone is paired. {game.players?.[cup.host!]?.name} starts the cup.</p>}
      <small>First place earns 3 points, second earns 2 and third earns 1. Teammates share a placing.</small>
    </> : <>
      <p>{finished ? (rounds === 1 ? 'One round complete' : rounds + ' rounds complete') : 'Round ' + cup.round + ' of ' + rounds + ' complete · Up next: ' + labels[lineup[cup.round]]}</p>
      <ol className="cup-standings">{standings.map(id => <li key={id} className={cup.scores?.[id] === cup.scores?.[standings[0]] ? 'cup-first' : undefined}><b>{1 + standings.filter(p => (cup.scores?.[p] ?? 0) > (cup.scores?.[id] ?? 0)).length}</b>
        <span>{game.players?.[id]?.name}{id === me ? ' (you)' : ''}</span><strong>{cup.scores?.[id] ?? 0} pts</strong></li>)}</ol>
    </>}
    {isHost && !finished && <button className="btn btn-primary" disabled={busy || roster.length < 2} onClick={play}>{ready ? 'Start cup' : 'Start round ' + (cup.round + 1)}</button>}
    {isHost && ready && roster.length < 2 && <p data-testid="cup-needs-two">Waiting for a second player. On your own? <a href="/duel.html">Try a duel</a> against bots.</p>}
    {finished && <a href="/">Back to YuleDuel</a>}
    {error && <p role="alert">{error}</p>}
  </main>;
}
