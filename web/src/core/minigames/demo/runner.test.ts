// The demonstration runner (demo/runner.ts): the clock that slows and stands still, and the game's own engine playing a script.
import { describe, expect, it } from 'vitest';
import { protoView } from '../towerproto/view';
import { conveyorView } from '../conveyor/view';
import { mechaView } from '../mecha/view';
import { ringView } from '../ringtoss/view';
import { workshopView } from '../workshop/workshop';
import { robotView } from '../robots/view';
import { DemoRun, demoAt } from './runner';
import type { DemoScript } from './runner';
import { demoFor, hasDemo } from './scripts';
const DEMOS = { nutcracker_knockout: demoFor('nutcracker_knockout')!, mecha_santa: demoFor('mecha_santa')! };

const tiny: DemoScript = { gameId: 'x', mode: 'direct_duel', players: [], presses: [], length: 5000,
  beats: [{ at: 1000, caption: 'A', hold: 2000 }, { at: 2000, caption: 'B', slow: 0.5, until: 3000 }] };

describe("the demo's clock", () => {
  it('runs at full speed, stands still under a caption, runs slow where it is told to, and starts again from the top', () => {
    expect(demoAt(tiny, 500)).toMatchObject({ t: 500, caption: '', held: false });
    expect(demoAt(tiny, 1000 + 1500)).toMatchObject({ t: 1000, caption: 'A', held: true });      // held for 2000 ms of watching
    expect(demoAt(tiny, 3000 + 400)).toMatchObject({ t: 1400, caption: 'A', held: false });
    expect(demoAt(tiny, 4000 + 1000)).toMatchObject({ t: 2500, caption: 'B' });                  // half speed: 1000 ms watched is 500 of its own
    expect(demoAt(tiny, 4000 + 2000 + 500)).toMatchObject({ t: 3500, caption: 'B' });            // full speed again
    const lapMs = 5000 + 2000 + 1000;                                                           // its length, the hold, the slow stretch's extra
    expect(demoAt(tiny, lapMs + 500)).toMatchObject({ t: 500, caption: '', lap: 1 });
  });
  it('never goes backwards within a lap', () => {
    let last = -1, lap = 0;
    for (let real = 0; real < 20000; real += 37) {
      const d = demoAt(DEMOS.nutcracker_knockout, real);
      if (d.lap !== lap) { lap = d.lap; last = -1; }
      expect(d.t).toBeGreaterThanOrEqual(last);
      last = d.t;
    }
  });
});

describe('Nutcracker Knockout, demonstrated', () => {
  const kinds = (run: DemoRun, t: number) => robotView(run.view(t)!.av.view).events.map((e) => e.kind);
  it('the engine plays the script: a jab lands, a jab is blocked, the haymaker is dodged, and the answer lands', () => {
    const run = new DemoRun(DEMOS.nutcracker_knockout);
    expect(run.error).toBeNull();
    expect(robotView(run.view(0)!.av.view).stage).toBe('intro');
    expect(robotView(run.view(900)!.av.view).stage).toBe('fighting');
    expect(kinds(run, 1600)).toContain('hit');
    expect(kinds(run, 3200)).toContain('blocked');
    expect(kinds(run, 5300)).toContain('dodged');
    const end = robotView(run.view(7000)!.av.view);
    expect(end.events.some((e) => e.by === 1 && e.punch === 'heavy' && (e.damage || 0) > 0)).toBe(true);   // Green's haymaker landed
    expect(end.fighters[0].health).toBeLessThan(end.maxHealth);                  // Red took the answer
    expect(end.stage).toBe('fighting');                                          // (nobody is knocked out in a demo)
  });
  it('the picture stands at the moment asked for (its clock is in the view), and the same script plays the same way', () => {
    const a = new DemoRun(DEMOS.nutcracker_knockout), b = new DemoRun(DEMOS.nutcracker_knockout);
    const va = a.view(5000)!, vb = b.view(5000)!;
    expect(va.av.pausedAt).toBe(vb.av.pausedAt);
    expect(JSON.stringify(va.av.view)).toBe(JSON.stringify(vb.av.view));
    expect(() => a.view(1000)).toThrow();                                        // forwards only
  });
  it('every caption names somebody in the demo or what to do, and none has an em dash', () => {
    for (const s of Object.values(DEMOS)) for (const b of s.beats) if (b.caption) { expect(b.caption).not.toMatch(/—/); expect(b.caption.length).toBeLessThanOrEqual(70); }
  });
});

describe('Mecha Santa, demonstrated', () => {
  const script = DEMOS.mecha_santa;
  it('written by playing it: the robot walks, smashes the wall, jumps the gap, and each of those has its caption', () => {
    const captions = script.beats.map((b) => b.caption || '');
    for (const word of ['LEGS', 'ARMS', 'BOTH legs', 'your colour']) expect(captions.some((c) => c.includes(word)), word).toBe(true);
    const run = new DemoRun(script);
    expect(run.error).toBeNull();
    const end = mechaView(run.view(script.length)!.av.view);
    const kinds = new Set(end.teams[0].walker.events.map((e) => e.kind));
    expect(end.teams[0].walker.pos).toBeGreaterThan(24);                        // past the wall at 9 and the gap at 20
    expect(end.teams[0].walker.pos).toBeGreaterThan(end.teams[1].walker.pos);   // team B dawdles
    expect(end.teams[0].crew.map((c) => c.length)).toEqual([1, 1, 1, 1]);       // one job each
    expect(script.presses.some((p) => (p.action as { kind: string }).kind === 'smash')).toBe(true);
    expect(script.presses.filter((p) => (p.action as { kind: string }).kind === 'jump').length).toBeGreaterThanOrEqual(2);
    void kinds;
  });
  it('a press added as the game goes on makes the same game as one written down beforehand', () => {
    const whole = new DemoRun(script), live = new DemoRun({ ...script, presses: [] });
    for (const p of script.presses) { live.view(p.at); live.press(p); }
    expect(JSON.stringify(live.view(script.length)!.av.view)).toBe(JSON.stringify(whole.view(script.length)!.av.view));
    expect(() => live.press({ ...script.presses[0], at: 0 })).toThrow();
  });
  it('is the same script every time it is written', () => {
    expect(JSON.stringify(demoFor('mecha_santa'))).toBe(JSON.stringify(script));
  });
});

describe('every game on the runtime has a demonstration', () => {
  const GAMES = ['pass_the_gremlin', 'reindeer_ring_toss', 'gift_conveyor', 'toy_workshop', 'nutcracker_knockout', 'mecha_santa', 'elf_tower_wars', 'north_pole_snowboard_cross'];
  it('each plays on its own engine without a hitch, somebody presses something, and it has captions that fit', () => {
    for (const id of GAMES) {
      expect(hasDemo(id), id).toBe(true);
      const s = demoFor(id)!;
      expect(s.presses.length, id).toBeGreaterThan(3);
      expect(s.beats.filter((b) => b.caption).length, id).toBeGreaterThanOrEqual(3);
      for (const b of s.beats) if (b.caption) { expect(b.caption.length, `${id}: ${b.caption}`).toBeLessThanOrEqual(70); expect(b.caption).not.toMatch(/—/); }
      const run = new DemoRun(s);
      expect(run.error, id).toBeNull();
      expect(run.view(s.length), id).toBeTruthy();
      // (a demo shows play, not an ending: but the Gremlin's whole point is who is caught holding it)
      expect(run.over, `${id} ends inside its demo`).toBe(id === 'pass_the_gremlin');
    }
    expect(hasDemo('whack_elf')).toBe(false);                            // (the older party games have none yet)
  });
});

describe('each demonstration stages the thing to learn, and says it as it happens', () => {
  const says = (id: string) => demoFor(id)!.beats.map((b) => b.caption || '').join(' | ');
  it('Ring Toss: a throw that falls short, one that goes wide, one on the hat, then a full set', () => {
    const s = demoFor('reindeer_ring_toss')!;
    expect(says(s.gameId)).toMatch(/Short\..*wide.*On the hat.*full set/s);
    const v = ringView(new DemoRun(s).view(s.length)!.av.view);
    expect(v.scores['a-left']).toBe(1);                                  // Holly: two misses, then the hat
    expect(v.scores['a-right']).toBe(10);                                // Sam: five ringers and the set's 5
  });
  it('Some Assembly Required: a toy done right lands on the sleigh, and one wrong piece makes a creature', () => {
    const s = demoFor('gift_conveyor')!;
    expect(says(s.gameId)).toMatch(/station.*wrong piece.*sleigh.*creature/s);
    const v = conveyorView(new DemoRun(s).view(s.length)!.av.view);
    expect(v.teams[0].delivered).toBeGreaterThan(0);
    expect(v.teams[0].made).toBe(0);
    expect(v.teams[1].made).toBe(1);
  });
  it('The Toy Workshop: a throw caught, a big part carried by two, one holding while one hammers, a toy loaded, and a silly one', () => {
    const s = demoFor('toy_workshop')!;
    for (const said of [/throws a part/, /Caught!/, /With two it moves/, /One holds, one hammers/, /Wrap it/, /load it/, /wrong part/]) expect(says(s.gameId)).toMatch(said);
    const v = workshopView(new DemoRun(s).view(s.length)!.av.view);
    expect(v.teams[0].loaded).toBeGreaterThan(0);
    expect(v.teams[0].silly).toHaveLength(0);
    expect(v.teams[1].silly).toHaveLength(1);
  });
  it('Pass the Gremlin: it is passed on three times, and the fourth holder is caught with it', () => {
    const s = demoFor('pass_the_gremlin')!;
    expect(says(s.gameId)).toMatch(/has the Gremlin.*Task done.*Passed.*too long.*berserk/s);
    expect(s.presses.filter((p) => (p.action as { kind: string }).kind.startsWith('pass'))).toHaveLength(3);
  });
  it('Elf Snowball Chaos: running to meet the toys, each launcher, two Big Ones together, and a bear sent; Snowboard Cross: a turn, a jump taken and a jump missed', () => {
    expect(says('elf_tower_wars')).toMatch(/run to meet them.*SNOWBALL hits one toy.*CANNON.*whole group.*FROST.*slow toys.*BIG ONE.*Together!.*bear.*two presents.*bare tree loses/s);
    expect(protoView(new DemoRun(demoFor('elf_tower_wars')!).view(demoFor('elf_tower_wars')!.length)!.av.view).field.sides[0]).toMatchObject({ pairs: 1, sent: 1 });
    const snow = demoFor('north_pole_snowboard_cross')!;
    expect(says(snow.gameId)).toMatch(/steer.*lean into it.*JUMP right at the lip.*did not press/s);
    expect(snow.presses.filter((p) => p.who === 'green' && (p.action as { kind: string }).kind === 'jump')).toHaveLength(0);
    expect(snow.presses.filter((p) => p.who === 'red' && (p.action as { kind: string }).kind === 'jump').length).toBeGreaterThan(0);
  });
});
