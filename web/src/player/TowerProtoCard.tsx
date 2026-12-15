// Elf Tower Wars on a phone: a pad of nine big buttons that never move, in five groups (Move: hop back,
// hop forward; Launcher: one button each; the Big One; Send toys: a swarm, a brute; Upgrade: level up),
// my team, my purse, my launcher
// and level, my team's presents against theirs, and one line: watch the shared screen. The phone never
// says when to press: a button is only ever dimmed because it cannot be paid for, is charging, or has
// nowhere to go. It only says what was pressed; the room decides what happened.
import { ArenaWatch } from '../ui/ArenaWatch';
import { getDef } from '../core/minigames/registry';
import { levelCost, maxLevel, purseOf, throwing } from '../core/minigames/engines/paths';
import { hopLabel, hopTarget, padDir, postNumber, protoView, TEAM_NAMES } from '../core/minigames/towerproto/view';
import { useArenaNow } from '../net/hooks';
import { arenaPress, teamOutcome, useOnDrop, useSaid, UsThem } from '../ui/arenaPhone';
import { secsLeft } from '../ui/clock';
import { buzz } from '../ui/sound';
import { SIDE_COLORS } from '../ui/teamColors';
import { usePlayer } from './PlayerContext';
import '../ui/arena.css';
import '../ui/arenaPhone.css';
import '../ui/towerproto.css';

/** What the launchers and the paid-for toys are called on the pad. */
const WEAPON_NAMES: Record<string, string> = { snowball: 'Snowball', cannon: 'Cannon', frost: 'Frost' };
const WEAPON_NOTES: Record<string, string> = { snowball: 'one toy, hard', cannon: 'a crowd, splash', frost: 'slows, no hurt' };
const SEND_NAMES: Record<string, string> = { swarm: 'Send swarm', brute: 'Send brute' };

export function TowerProtoCard() {
  const { game, me, send } = usePlayer();
  const av = game.arenaView!;
  const v = protoView(av.view);
  const now = useArenaNow(av, 200);                      // paused: the field stands as it was
  const [said, setSaid] = useSaid();
  const f = v.field, p = v.rules;
  const ti = v.teams.findIndex((t) => t.teamId === v.myTeam);
  const team = ti >= 0 ? v.teams[ti] : null;
  const elf = f.shooters.find((s) => s.id === me);
  const mine = ti >= 0 ? Math.max(0, f.sides[ti].lives) : 0;
  // a present was taken from under my tree: the phone thumps, so a thumb knows without the eyes leaving the shared screen
  useOnDrop(mine, () => buzz([60, 40, 60]));

  const title = getDef(av.gameId)?.label || 'Elf Tower Wars';
  if (!team || !elf || !me) {
    return <ArenaWatch testid="tp-card" title={title} line="Watch the shared screen: elves on posts, and a lot of wind-up toys." />;
  }

  const running = v.stage !== 'done';
  const color = SIDE_COLORS[ti], theirColor = SIDE_COLORS[1 - ti];
  const theirs = Math.max(0, f.sides[1 - ti].lives);
  const have = v.myPurse ?? purseOf(f, me);
  const press = (action: Record<string, unknown>) => arenaPress(send, action, { buzzMs: 15, onRefused: () => setSaid('Not now') });
  const outcome = v.stage === 'done' ? teamOutcome(v.winner, team.teamId) : null;
  const names = Object.keys(p.weapons);
  const top = (elf.level || 1) >= maxLevel(p), cost = levelCost(elf, p);
  const charging = Math.max(0, (elf.bigAt || 0) - now);
  const busy = !throwing(elf, now);
  const hops = ([-1, 1] as const).map((lr) => ({ lr, dir: padDir(lr), to: hopTarget(f, p, me, padDir(lr)) }));

  return (
    <div className={`ap tp-pad-card${running ? '' : ' waiting'}`} style={{ ['--team' as string]: color }} data-testid="tp-card">
      <div className="ap-bar">
        <span className="ap-pill" data-testid="tp-my-team">{TEAM_NAMES[ti]}</span>
        <UsThem label={`Your presents ${mine}, theirs ${theirs}`} testid="tp-score" ours={mine} theirs={theirs} oursColor={color} theirsColor={theirColor} />
        {running && (v.stage === 'sudden' || secsLeft(v.endsAt, now) <= 20) && <span className="ap-clock" data-testid="tp-phone-clock">{v.stage === 'sudden' ? 'Sudden death' : `${secsLeft(v.endsAt, now)}s`}</span>}
      </div>
      <div className={`ap-word tp-word${outcome ? ` ${outcome.cls}` : ''}`} aria-live="polite" data-testid="tp-word">
        {outcome ? outcome.text : said || 'Watch the shared screen'}
      </div>
      <div className="tp-mine" data-testid="tp-mine">
        <span className="tp-mine-purse" role="img" aria-label={`${Math.floor(have)} coins`} data-testid="tp-my-purse"><i aria-hidden />{Math.floor(have)}</span>
        <span data-testid="tp-my-weapon" data-weapon={elf.weapon}>{WEAPON_NAMES[elf.weapon] || elf.weapon}</span>
        <span data-testid="tp-my-level">Level {elf.level || 1}</span>
        <span data-testid="tp-my-post" data-post={elf.post}>Post {postNumber(p, ti, elf.post)}</span>
      </div>

      <div className="tp-pad" data-testid="tp-pad">
        <div className="tp-group two" role="group" aria-label="Move"><i aria-hidden>Move</i>
        {hops.map(({ lr, dir, to }) => (
          <button key={lr} type="button" className="tp-btn hop" disabled={!running || to == null} data-testid={lr < 0 ? 'tp-hop-left' : 'tp-hop-right'}
            onPointerDown={(e) => { e.preventDefault(); if (running) void press({ kind: 'hop', dir }); }}>
            <b>{hopLabel(lr)}</b>
            <small>{to == null ? 'no free post' : `to post ${postNumber(p, ti, to)}`}</small>
          </button>
        ))}
        </div>
        <div className="tp-group three" role="group" aria-label="Launcher"><i aria-hidden>Launcher</i>
        {names.map((w) => (
          <button key={w} type="button" className={`tp-btn weapon${w === elf.weapon ? ' on' : ''}`} disabled={!running || w === elf.weapon} aria-pressed={w === elf.weapon} data-testid={`tp-weapon-${w}`}
            onPointerDown={(e) => { e.preventDefault(); if (running && w !== elf.weapon) void press({ kind: 'switch', to: w }); }}>
            <b>{WEAPON_NAMES[w] || w}</b>
            <small>{WEAPON_NOTES[w] || ''}</small>
          </button>
        ))}
        </div>
        <div className="tp-group" role="group" aria-label="Big hit"><i aria-hidden>Big hit</i>
        <button type="button" className="tp-btn big" disabled={!running || charging > 0 || busy} data-testid="tp-big"
          onPointerDown={(e) => { e.preventDefault(); if (running) void press({ kind: 'big' }); }}>
          <b>Big One</b>
          <small>{charging > 0 ? `charging ${Math.ceil(charging / 1000)}` : busy ? 'busy' : 'ready'}</small>
        </button>
        </div>
        <div className="tp-group two" role="group" aria-label="Send toys"><i aria-hidden>Send toys</i>
        {Object.entries(p.sends).map(([unit, k]) => (
          <button key={unit} type="button" className="tp-btn send" disabled={!running || have + 1e-9 < k.cost} data-testid={`tp-send-${unit}`}
            onPointerDown={(e) => { e.preventDefault(); if (running) void press({ kind: 'send', unit }); }}>
            <b>{SEND_NAMES[unit] || `Send ${unit}`}</b>
            <small>with your next wave</small>
            <span className="tp-cost">{k.cost}</span>
          </button>
        ))}
        </div>
        <div className="tp-group" role="group" aria-label="Upgrade"><i aria-hidden>Upgrade</i>
        <button type="button" className="tp-btn level" disabled={!running || top || have + 1e-9 < cost} data-testid="tp-level"
          onPointerDown={(e) => { e.preventDefault(); if (running) void press({ kind: 'level' }); }}>
          <b>Level up</b>
          <small>{top ? 'top level' : 'you throw harder'}</small>
          {!top && <span className="tp-cost">{cost}</span>}
        </button>
        </div>
      </div>
    </div>
  );
}
