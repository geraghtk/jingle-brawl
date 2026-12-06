// npm run analyze:game -- <gameId> [--mode captain_teams] [--players 3v3 | 5] [--table family] [--games 200] [--from 1]
//   who wins, how long, how it ends, for any mini-game, played by the shared simulator (arena-sim.ts)
// ... --sweep rules.units.brute.hp=30,40,50     the same games with one number of the rules changed, a line each
// ... --seed 17 --trace                         one game from that seed, with the game's own log
// ... --list                                    the games, their modes, the tables of people
import type { MatchMode } from '../core/minigames/contracts';
import { getDef, previewGames, registered } from '../core/minigames/registry';
import { line, playMany, simGame, TABLES, withNumber } from './arena-sim';

const argv = process.argv.slice(2);
const opt = (k: string) => { const i = argv.indexOf(`--${k}`); return i >= 0 ? argv[i + 1] : undefined; };
const has = (k: string) => argv.includes(`--${k}`);
const gameId = argv.find((a, i) => !a.startsWith('--') && !(i > 0 && argv[i - 1].startsWith('--') && !['--trace', '--list'].includes(argv[i - 1])));

if (has('list') || !gameId) {
  for (const d of [...registered(), ...previewGames()]) console.log(`${d.id.padEnd(22)} ${d.label}${d.preview ? ' (prototype)' : ''}: ${d.supportedModes.join(', ')}${d.maxPlayers ? `, up to ${d.maxPlayers}` : ''}`);
  console.log(`tables: ${Object.entries(TABLES).map(([k, v]) => `${k} (${[...new Set(v)].join(', ')})`).join('; ')}`);
} else {
  const def = getDef(gameId);
  if (!def) throw new Error(`no such game: ${gameId} (try --list)`);
  const mode = (opt('mode') as MatchMode | undefined) ?? (['captain_teams', 'direct_duel', 'party_with_duelists', 'free_for_all'] as MatchMode[]).find((m) => def.supportedModes.includes(m))!;
  const p = opt('players'), players: number | [number, number] = p?.includes('v') ? (p.split('v').map(Number) as [number, number]) : p ? Number(p) : mode === 'captain_teams' ? [3, 3] : mode === 'direct_duel' ? 2 : 5;
  const people = (opt('table') || 'steady') as keyof typeof TABLES;
  if (!TABLES[people]) throw new Error(`no such table: ${people} (try --list)`);
  const base = { gameId, mode, players, people };
  if (opt('seed')) {
    const g = simGame({ ...base, seed: Number(opt('seed')), trace: has('trace') });
    console.log(`${gameId}, ${mode}, seed ${g.seed}: ${g.winner ? `${g.winner} wins` : 'no winner'} (${g.reason}) after ${(g.ms / 1000).toFixed(1)} s; presses ${JSON.stringify(g.presses)}, refused ${g.refused}, fumbles ${g.fumbles}`);
    for (const t of g.trace || []) console.log(t);
  } else {
    const games = Number(opt('games') || 200), from = Number(opt('from') || 1), sweep = opt('sweep');
    const said = `${Array.isArray(players) ? players.join(' v ') : `${players} players`}, a ${people} table, ${games} games`;
    if (!sweep) console.log(line(`${gameId}, ${mode}, ${said}`, playMany({ ...base, games, from })));
    else {
      const [path, values] = sweep.split('=');
      console.log(`${gameId}, ${mode}, ${said}: ${path}`);
      console.log(line('  as it is', playMany({ ...base, games, from })));
      for (const v of values.split(',')) console.log(line(`  ${path.split('.').pop()} = ${v}`, playMany({ ...base, games, from, config: withNumber(undefined, path, Number.isNaN(Number(v)) ? v : Number(v)) })));
    }
  }
}
