// The games that will be played, on the invitation to a game made ahead (core/invite.ts): what each is, in a line,
// and for a duel in the room how it is played. Read only: the host chooses the games.
import { useState } from 'react';
import { ROOM_HOW_TO } from '../core/minigames/roomHowTo';
import './gameList.css';

export interface ListedGame { key: string; kind: 'app' | 'room'; label: string; line: string }

function Row({ g }: { g: ListedGame }) {
  const [open, setOpen] = useState(false);
  const how = g.kind === 'room' ? ROOM_HOW_TO[g.label] : undefined;
  return (
    <li className="gp-row" data-testid={`listed-${g.key}`}>
      <div className="gp-txt">
        <b>{g.label}</b>
        <span>{g.line}</span>
        {how && <button type="button" className="gp-how" aria-expanded={open} onClick={() => setOpen((x) => !x)}>{open ? 'Hide how to play' : 'How to play'}</button>}
        {how && open && <ol className="gp-steps">{how.steps.map((s, i) => <li key={i}>{s}</li>)}<li className="gp-won">{how.won}</li></ol>}
      </div>
    </li>
  );
}

/** A lot shows this many to begin with: the room's duels can run to dozens. */
const SHOWN = 6;

export function GameList({ games }: { games: ListedGame[] }) {
  const apps = games.filter((g) => g.kind === 'app'), room = games.filter((g) => g.kind === 'room');
  const [all, setAll] = useState<Record<string, boolean>>({});
  if (!games.length) return null;
  const lot = (title: string, list: ListedGame[], fold: boolean) => {
    if (!list.length) return null;
    const open = !fold || !!all[title] || list.length <= SHOWN;
    const shown = open ? list : list.slice(0, SHOWN);
    return (
      <>
        <div className="gp-lot">{title}</div>
        <ul className="gp-list">{shown.map((g) => <Row key={g.key} g={g} />)}</ul>
        {fold && list.length > SHOWN && <button type="button" className="gp-more" aria-expanded={open} data-testid="listed-more-room" onClick={() => setAll((x) => ({ ...x, [title]: !x[title] }))}>{open ? 'Show fewer' : `Show all ${list.length}`}</button>}
      </>
    );
  };
  return (
    <div className="gp" data-testid="game-list">
      {lot('On your phones', apps, false)}
      {lot('In the room', room, true)}
    </div>
  );
}
