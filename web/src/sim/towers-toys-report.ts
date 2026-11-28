// Toy balance report for Elf Tower Wars (towers-toys.ts).
//   npx vite-node web/src/sim/towers-toys-report.ts -- --battles 300 [--match mixed|send|bdd|r2|r2v3|rounders] [--tweak '{"tank":{"hp":30}}'] [--out dir] [--mode battles|controlled|check]
import { writeFileSync, mkdirSync } from 'node:fs';
import { arrivalTable, asCfg, battleToys, buyTable, configOf, controlledTables, coverTable, fateTable, MATCH_HEAD, matchLine, of, allrounders, selfCheck, sourceTable, summarise, valueTable } from './towers-toys';
import type { Hands, Run, Tweak } from './towers-toys';

const flag = (k: string, d?: string) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? process.argv[i + 1] : d; };
const N = Number(flag('battles', '300')), mode = flag('mode', 'battles')!, out = flag('out', '')!;
const tweak: Tweak = JSON.parse(flag('tweak', '{}')!);
const config = configOf(tweak);
const save = (name: string, text: string) => { if (out) { mkdirSync(out, { recursive: true }); writeFileSync(`${out}/${name}`, text); } };

export const MATCHES: Record<string, { label: string; a: Hands[]; b: Hands[] }> = {
  mixed: { label: 'mixed v mixed (send/build/defend each)', a: of('send', 'build', 'defend'), b: of('send', 'build', 'defend') },
  send: { label: 'all-send v mixed', a: of('send', 'send', 'send'), b: of('send', 'build', 'defend') },
  bdd: { label: 'build/defend/defend v mixed', a: of('build', 'defend', 'defend'), b: of('send', 'build', 'defend') },
  r2: { label: 'all-rounders 2 v 2', a: allrounders(2), b: allrounders(2) },
  r2v3: { label: 'all-rounders 2 v 3', a: allrounders(2), b: allrounders(3) },
  rounders: { label: 'all-rounders 3 v 3', a: allrounders(3), b: allrounders(3) },
};

if (mode === 'check') {
  console.log(selfCheck());
} else if (mode === 'sweep') {
  const byMatch: Record<string, Run[]> = {};
  for (const name of (flag('match', 'mixed,send,bdd,rounders') || '').split(',')) { const m = MATCHES[name]; byMatch[name] = Array.from({ length: N }, (_, i) => battleToys([m.a, m.b], i + 1, config)); }
  const line = JSON.stringify({ tag: flag('tag', ''), tweak, n: N, ...summarise(byMatch) });
  save(`sweep-${flag('tag', 'x')}.json`, line); console.log(line);
} else if (mode === 'controlled') {
  const md = controlledTables(undefined, undefined, undefined, asCfg(config));
  save('controlled.md', md); console.log(md);
} else {
  const names = (flag('match', 'mixed,send,bdd,r2,r2v3') || '').split(',');
  const tag = flag('tag', 'run')!;
  const t0 = Date.now();
  for (const name of names) {
    const m = MATCHES[name];
    const runs: Run[] = [];
    for (let i = 0; i < N; i++) runs.push(battleToys([m.a, m.b], i + 1, config));
    // sanity: every toy recorded has exactly one fate; units seen == units sent
    const seen = runs.reduce((s, r) => s + r.toys.length, 0), sent = runs.reduce((s, r) => s + r.sentUnits, 0);
    const fates = { arrived: 0, blocked: 0, died: 0, alive: 0 };
    for (const r of runs) for (const t of r.toys) fates[t.fate] += 1;
    const lines: string[] = [`## ${m.label} (${N} battles, seeds 1..${N}, ${((Date.now() - t0) / 1000).toFixed(0)} s so far)`, ''];
    lines.push(MATCH_HEAD.join(' | '), matchLine(m.label, runs).join(' | '), '');
    lines.push(`Sanity: toys sent (cards x pack) = ${sent}, toys seen on the field = ${seen}, arrived ${fates.arrived} + blocked ${fates.blocked} + died ${fates.died} + still walking ${fates.alive} = ${fates.arrived + fates.blocked + fates.died + fates.alive}`, '');
    lines.push('### 1. Arrival rate by kind and round (toys sent in that round; * = under 10 toys)', '', arrivalTable(runs).md, '');
    lines.push('Fates:', '', fateTable(runs), '');
    lines.push('### 2. Value per energy', '', valueTable(runs).md, '');
    lines.push('### 3. What stops each kind (share of health lost, all rounds; then rounds 2-5)', '', sourceTable(runs), '', sourceTable(runs, undefined, [2, 5]), '');
    lines.push('### 4. What the hands buy per round and side (average energy)', '', buyTable(runs), '');
    lines.push('Tank arrival by defence on its lane at march start:', '', coverTable(runs), '');
    if (name === 'send' || name === 'bdd') {
      lines.push('Per side (A = the odd team):', '');
      for (const [lab, f] of [['A side', (t: { side: number }) => t.side === 0], ['B side (mixed)', (t: { side: number }) => t.side === 1]] as const) lines.push(`${lab} toys:`, '', arrivalTable(runs, f).md, '');
    }
    const md = lines.join('\n');
    save(`${tag}-${name}.md`, md); console.log(md);
  }
}
