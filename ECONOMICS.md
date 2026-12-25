# YuleDuel: economics & game theory

How the chip economy and the incentives actually behave, measured on the rules engine, plus a
claim-by-claim check of an external game-theory review (made 2026-10-18). Everything here is
reproducible:

```bash
npm run analyze:economics                 # the full report (GAMES=600 for tighter intervals)
npm run analyze:points                    # Party points over whole nights (see "Party points" below)
npx vitest run web/src/sim                # the pinned properties (web/src/sim/economics.test.ts, points.test.ts)
```

## How it's measured

`web/src/sim/simulate.ts` plays complete games **through the real engine** (`web/src/core`), so
each draw, bid, duel, Gambit, Reprisal, yield, steal, auction and endgame step runs the plan
functions the apps use. The strategies (`strategies.ts`) are small explicit policies:

| strategy | does |
|---|---|
| bid *k* | bids *k* on any gift better than what it holds |
| value-scaled | bids 1 chip per 2 points of gain |
| passive | never bids; Gambits when nobody wants its gift |
| random | coin flips (baseline) |

**Payoff = the value (0 to 12, to you) of the gift you end with.** Duels are coin flips. Each gift
has a shared quality plus each player's own taste. A **deviation gain** is: one player switches
strategy at a table of others, and we measure how their final gift compares with the table's, in
the same seeded games. Positive means switching pays, and a table where no switch pays is an
equilibrium (among these strategies).

Limits: duels are 50/50 (real duels reward skill) and the strategies don't learn. This chip
simulation leaves out the calls and the phone games: a duel is a coin, nobody calls it, and a tied
bid is a Whack-an-Elf or Sketch-Off with random scores. The points model plays all of that on the
same driver (see "Party points" below). Spectator bets are in neither (they were studied
separately: see "Spectator bets" below).

## The big finding: what are leftover chips worth?

The rules say the gift is the prize, and **chips are worth nothing when the game ends**. The final
standings used to rank players by chips, which made a player who never spent one top the table.
They now rank by **Party Score** (`web/src/core/scoring.ts`: party points, plus 1 per correct duel
call, plus 1 per duel you fought; the top score is the Party MVP), so chips really are only for
spending. The analysis below asks what would happen if the table played for chips anyway
(`chipWeight` w in the simulator is what a leftover chip is worth to a player):

| leftover chip worth (w) | bid 2 joining a passive table | passive joining a bid-2 table | bid 4 joining a bid-2 table |
|---|---|---|---|
| 0 (the rules) | **+1.42** ▲ | +0.01 | **+0.37** ▲ |
| 0.25 | **+0.57** ▲ | +0.29 | **−0.91** ▼ |
| 0.5 | −0.29 | **+0.56** ▲ | **−2.18** ▼ |

- **w = 0 (the rules):** passive play is invaded, and bidding escalates (outbidding to 3 or 4 pays).
  Chips are so cheap that 68 to 94 % go unspent.
- **w around 0.5:** passive play becomes a best response and high bids are badly dominated. This is
  the world the external review describes.

Pinned by the tests *"the regime switch..."* (w = 0.5: passive pays, bid 4 does not) and *"KNOWN
ISSUE: chips go mostly unspent"* (even all-in bidders end with over half their chips). The w = 0.25 row
and the exact figures come from `npm run analyze:economics`; the tests assert only the signs. Chips going unspent is still open: if chips ever get an end-game use,
that test should fall and this file should be updated.

## The external review, claim by claim

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Santa Tax makes 2 a dominant ceiling; bids of 3 to 4 are strictly dominated | **Not under the rules as written.** The chip arithmetic is right (pinned in the cost-table test), but it leaves out two effects. A higher bid **wins the right to duel** over other bidders, and the winning bid becomes the gift's **Naughty level**, so taking it back costs base + bid. With chips worth nothing at the end, a lone bid-3 at a bid-2 table ends with a better gift (**+0.54 ± 0.27**). The claim does hold once leftover chips count (w ≥ 0.25). | tests *"bidding above 2 is NOT dominated"*, *"…a high winning bid also buys protection"* |
| n/a | "Progressive Santa Tax is the single highest-leverage change" | **Low leverage.** Changing the cap or removing the tax shifts the deviation gains by at most ~0.15. At the common bid of 2 the tax collects **0** chips (a pot of 2 pays out in full). | test *"the Santa Tax barely moves incentives"*; report table 3 |
| 2 | First-price sealed bids reward deception; use Vickrey | **Mostly moot here.** The thing being auctioned is a *coin-flip duel*, not the gift. Bids are capped at 4 out of 10 to 12 chips, and chips have no end value. So there's little "true value" to shade, and the best response is mainly *how high to go* (see #1). A second-price toggle is cheap to add and to simulate, but there's no evidence yet that it fixes a real problem. | reasoning; not simulated |
| 3 | Two Nash equilibria; passive is stable and Pareto-superior | **Depends on chip worth.** At w = 0 a passive table is invaded by every bidding strategy (+0.6 to +1.7). At w = 0.5 passive is a best response. Average gift value is about the same for every table (5.65 to 5.77), because the economy **reallocates** gifts rather than creating value, so "Pareto-superior" doesn't hold for gift value. Value-scaled bidding allocates slightly better (5.77). | report tables 1, 2, 4; test *"a passive table … is not stable"* |
| 4 | Chip-depleted players face gift "fortresses" | **The prices are real; running out of chips isn't.** Max Naughty reaches 5.4 at bid-4 tables (a 6-chip challenge), but players end with 68 to 94 % of their chips, so affordability rarely binds. A fortress is a deterrent price, not a lock-out. Naughty decay would lower that deterrence. | report table 2 (max Naughty, chips left) |
| 5 | Mild deflation at high bids | **Yes, but the cause is different.** At bid 2 there's no tax at all. Supply shrinks because **Gambit, Reprisal and Steal costs are destroyed** (≈ 10 chips a game) and only about 3 dividends are minted. It doesn't matter much while chips are this abundant. The ledger test proves no chips leak beyond these named flows. | tests *"the chip ledger"*, *"…the chip drain is Gambit/Reprisal/Steal costs"* |
| 6 | Yield gives the Opener nothing, so it's dominated | **The premise is wrong.** A yielding Opener goes **back in the draw bag** and opens another gift later. Whether yielding pays depends on how good the contested gift is to them. | test *"yielding is not 'receiving nothing'"* |
| n/a | Contested Gift Bonus, Misfit Dividend, Yield Bonus (+1 chip each) | **Low value while chips are worthless at the end:** these mint more of a currency players already leave unspent. They'd matter if leftover chips count (see the big finding). | inference from table 2 |
| n/a | Spectator bets on by default | Bets are off by default (`spectatorBets` 0). They don't change gift incentives. They were studied separately with a learning bettor and fixed habits (see below). | `tools/economy-review/bets-*.ts` and their `out-bets-*.txt` |

## The pinned properties (`web/src/sim/economics.test.ts`)

**Invariants (must always hold):**
- **The chip ledger:** across 300 simulated games with mixed strategies and settings, end chips =
  start − Santa Tax − Gambit/Reprisal/Steal costs + Loser's Dividends. Tolls are zero-sum. No
  negative chips, and every game ends.
- **The sealed-duel cost table** (defaults):

  | bid | challenger wins | challenger loses | defender wins | defender loses |
  |---|---|---|---|---|
  | 1 | 0 | −1 | +1 | +1 (dividend) |
  | 2 | 0 | −2 | +2 | +1 |
  | 3 | −1 | −3 | +2 | +1 |
  | 4 | −2 | −4 | +2 | +1 |

- **Protection:** a winning bid sets Naughty = the bid, so challenging that gift costs 1 + bid.
- **Yield:** the yielding Opener returns to the draw bag.

**Findings (seeded and deterministic; a rule change that flips one should come with an update to
this file):**
- Outbidding 2 pays (w = 0).
- The tax barely moves incentives.
- A passive table isn't stable (w = 0).
- The regime switch at w = 0.5.
- Chips go mostly unspent (**known issue**).
- At bid 2 the chip drain is costs, not tax.

## Spectator bets (an optional setting)

Betting is off unless the host turns it on (`spectatorBets`). When on, each correct call is also a
bet (`web/src/core/scoring.ts`, `BETS`): a call stakes 1 chip into one pool per duel; the house adds
1 chip from the North Pole Fund, laid at a line made from the duelists' records this game (each
record padded with 3 wins and 3 losses, so the line starts near even), plus whatever Santa Tax that
duel paid. The winner's backers share the pool, at most 3 chips back for each chip staked; what is
left rolls into the next duel's pool, and if nobody backed the winner the stakes are returned. With
fewer than 4 spectators there is no market (two bettors only trade with each other), so a call is a
free vote. The shape came from `tools/economy-review` (2026-11-13): with no house bonus a careful
player never bets, and with no cap a player who always backs the underdog farms the honest ones
(12 to 23 chips a game at a table of twelve). The pool's arithmetic is covered by unit tests beside
`scoring.ts` and the browser tests for a six-player pool and a small table; the economics test above
does not pin it.

## Party points

The final standings rank by **Party Score** = party points + what right calls are worth (half a point each, a
quarter of a point at a table of 13 or more) + 1 per duel fought (`web/src/core/scoring.ts`, `callWorth`).
`npm run analyze:points` measures where those points come from.

### How it's measured

`web/src/sim/points.ts` plays whole nights on the same driver as the chip model
(`web/src/sim/simulate.ts`, through optional hooks with dice of their own: without them the chip
model's draws are untouched, which `web/src/sim/points.test.ts` pins on fixed seeds). On top of the
chip model:

- the real wheel picks each duel's game (`spinDuelGame` over `duelOptions`),
- every player who may call does so through the real `voteOnDuel`, and `resolveDuel` pays the right
  calls,
- a phone game is set up by the real `startDuelApp` (who plays, the teams, the bot on a short team,
  the best of three at a big table) and its ending is one drawn from a pool of real simulated games
  of that game, mode and size (`web/src/sim/points-pool.ts`, played by `web/src/sim/arena-sim.ts`),
  dealt onto the players at random; then the room's own step runs the series, pays the game's
  rewards and hands the duel back,
- a tied bid is settled by whichever of the night's games the real `tieGames` allows.

No reward rule is written in the night itself. Every point is one the engine paid, read back by
comparing each player's `partyPoints`, `votingWins` and `duelsFought` before and after every step, so
the sources add up to each Party Score exactly (tested). Points change nobody's decisions in the
model, so a question about points alone (other call rates, a source taken away, a medal table,
another reward rule) is worked out on the same nights: the comparison is exactly paired.

A night keeps what pricing it again needs: every payment of game points (the game, how it was
earned, the round of a series, who, whether a duelist), every duel (its kind, its two, its winner,
who played in its game, each caller's draws), every phone game's scores and every party game's
ranking. `web/src/sim/points-rules.ts` prices a night under other reward rules from those records,
and `web/src/sim/points-rebalance.ts` measures and judges the rules ("Rebalancing" below). Today's
rules (`TODAY`) priced that way give the engine's own points to the point
(`web/src/sim/points-rules.test.ts`).

Assumptions, each of which can mislead:

- **Bidding:** a mixed table (three in eight bid what a gift is worth to them, the rest bid a flat
  1, 2, 3 or 4 on anything better than what they hold, one never bids). The count of duels follows
  the table: one where nobody ever bids has fewer than half the duels and fewer than half the points.
- **The duel's game:** the wheel, even over the default list (six room duels and every phone game
  but AI Art Critic). The default setting lets the defender pick; a defender is taken to pick evenly.
- **No lasting skill.** A room duel is a coin; a phone game ends as a pooled game between a mixed
  table of simulated people did, dealt out at random. Real tables have regular winners, so the
  spread from first to last is understated.
- **Calls:** each player who may call does so 85% of the time and is right 60% of the time, all
  alike. Both are guesses; the sweep below varies them.
- No spectator bets, no bots at the table, no under-16 picks, nobody leaves; no practice round (it
  pays nothing).

The figures are from `GAMES=200 npm run analyze:points` (200 nights per table size, 40 pooled
endings per phone game, 200 pooled snowboard events per field; `POOL` and `EVENTS` set the two; the
run takes about twenty minutes). A share of nights is good to about ±7 points of a hundred (±4 for one
near 10%), a mean score to about ±0.43 (6 players), ±0.55 (10) and ±0.55 (15). `web/src/sim/points.balance.ts` checks that nights with pooled endings agree with
nights whose phone games are played out press by press (`npm run analyze:points -- --real 10`
prints the two side by side).

### A night

| | 6 players | 10 players | 15 players |
|---|---|---|---|
| duels | 8.3 | 14.2 | 22.2 |
| settled in the room | 39% | 41% | 40% |
| settled by each of the nine phone games | 5 to 8% | 5 to 7% | 6 to 8% |
| Reprisal duels | 2.3 | 3.8 | 6.4 |
| tied bids settled by a game | 1.5 | 3.5 | 6.9 |
| of them, three or more tied | 0.4 | 2.1 | 5.0 |

### Points a player a night, by source

| source | 6 players | share | 10 players | share | 15 players | share |
|---|---|---|---|---|---|---|
| fighting a duel | 2.76 | 31% | 2.84 | 21% | 2.96 | 21% |
| a correct call (half a point, a quarter at 13 or more) | 1.41 | 16% | 2.91 | 22% | 2.45 | 18% |
| Whack-an-Elf (3 / 2 / 1) | 0.84 | 9% | 1.07 | 8% | 1.29 | 9% |
| Sketch-Off (3 / 2 / 1) | 0.78 | 9% | 0.99 | 7% | 1.25 | 9% |
| Reindeer Ring Toss (3 / 2 / 1) | 0.80 | 9% | 0.75 | 6% | 0.69 | 5% |
| Pass the Gremlin (1 for lasting) | 0.33 | 4% | 0.50 | 4% | 0.57 | 4% |
| Some Assembly Required (1 to the winning team) | 0.34 | 4% | 1.01 | 8% | 1.12 | 8% |
| Mecha Santa Mayhem (1 to the winning team) | 0.42 | 5% | 1.02 | 8% | 1.07 | 8% |
| Elf Snowball Chaos (1 to the winning team) | 0.28 | 3% | 0.96 | 7% | 0.98 | 7% |
| North Pole Snowboard Cross (3 / 2 / 1, and 1 to the winning team) | 1.02 | 11% | 1.29 | 10% | 1.61 | 12% |
| all phone games | 4.80 | 53% | 7.59 | 57% | 8.57 | 61% |
| **Party Score** | 8.97 | | 13.33 | | 13.98 | |

### The spread, and what decides it

| | 6 players | 10 players | 15 players |
|---|---|---|---|
| first place | 12.4 | 18.9 | 20.7 |
| the middle of the table | 8.9 | 13.1 | 13.8 |
| last place | 5.8 | 8.5 | 8.3 |
| the MVP is shared | 10% | 11% | 7% |
| the MVP changes without the point for fighting | 42% | 43% | 42% |
| the MVP changes without calls | 27% | 30% | 27% |
| the MVP changes without any phone game's points | 78% | 82% | 76% |
| the MVP changes without one game's points | 11 to 33% | 12 to 42% | 17 to 48% |

Of the single games, Sketch-Off and Whack-an-Elf decide the MVP most often (they come up as duels
and as ties). Pass the Gremlin decides it least at 10 players, level with Elf Snowball Chaos at 15; at 6
Mecha Santa Mayhem and Some Assembly Required are lowest, with Elf Snowball Chaos and the Gremlin one
point above.

### One duel: the two in it against everyone else

Points each, the phone game's included:

| a duelist / anyone else | 6 players | 10 players | 15 players |
|---|---|---|---|
| any duel | 1.39 / 0.73 | 1.47 / 0.67 | 1.37 / 0.42 |
| a duel in the room | 1.00 / 0.26 | 1.00 / 0.26 | 1.00 / 0.13 |
| a duel on the phones | 1.65 / 1.03 | 1.80 / 0.95 | 1.61 / 0.61 |

What one duel pays beyond the point for fighting, to the two duelists together and to everyone else
together:

| the duel is | 6 players | 10 players | 15 players |
|---|---|---|---|
| in the room, or Nutcracker Knockout | 0 / 0 | 0 / 0 | 0 / 0 |
| Pass the Gremlin | 0 / 2.9 | 0 / 4.6 | 0 / 4.5 |
| Reindeer Ring Toss | 0 / 6.5 | 0 / 6.3 | 0 / 6.6 |
| Whack-an-Elf | 2.0 / 4.0 | 1.4 / 4.6 | 0.8 / 5.2 |
| Sketch-Off | 2.2 / 3.8 | 1.3 / 4.7 | 0.8 / 5.3 |
| North Pole Snowboard Cross | 4.5 / 4.5 | 4.2 / 6.8 | 1.7 / 11.4 |
| a team game (Conveyor, Mecha, Elf Tower) | 1.0 / 2.0 | 2.5 / 7.5 | 2.5 / 7.6 |

### Calls: how often, and how well

The share of all points that are correct calls (the same nights, the calls worked out again):

| players who call / calls that are right | 6 players | 10 players | 15 players |
|---|---|---|---|
| 60% / 50% | 10% | 14% | 11% |
| 85% / 50% | 13% | 19% | 15% |
| 85% / 60% | 16% | 22% | 18% |
| 100% / 60% | 18% | 25% | 20% |
| 85% / 75% | 19% | 26% | 21% |
| 100% / 75% | 22% | 29% | 24% |

Across the nine combinations of 60, 85 and 100% calling with 50, 60 and 75% right the MVP changes
when calls are taken away in 22 to 32% of nights, and in 1 to 6% of nights the MVP is the table's
best caller while somebody else has more points from playing.

### Findings

- **No source dominates.** Fighting (2.8 to 3.0 points a night at
  every table size) and calls (1.4 to 2.9) are the two largest single sources; the phone games
  together are 53 to 61% of points. A player's points for calling go from 1.4 at 6 players to 2.9 at
  10 and fall to 2.5 at 15, where a call is worth a quarter: calls are 16, 22 and 18% of points.
- **A duel in the room pays the table almost nothing.** It is 1 point to each duelist and a quarter
  of a point (an eighth at 15 players) to each other player, from calls. A duel on the phones pays
  the duelists over half as much again (1.6 to 1.8 points) and the rest four to five times as much
  (0.6 to 1.0 points).
- **The games pay different people.** Ring Toss and the Gremlin pay only the bystanders; Whack-an-Elf
  and Sketch-Off pay places to anyone, duelists included (2 of the 6 points at a table of six);
  North Pole Snowboard Cross pays its medals to anyone and a point to every member of the winning
  team (4.5 of the 9 points at a table of six go to the duelists); the other team games pay the
  winning captain with their team; Nutcracker Knockout and a room duel pay nobody.
- **A team game pays nearly twice as much one seat past eight.** At 8 players it is one game and 5.7
  points; at 9 it is a best of three with a new crew each round, every round pays its winning team,
  and the duel pays 9.9 points (2.2 rounds). Team-game points a player a night go from 2.3 at a
  table of eight to 4.0 at nine.
- **`partyPrize: 'none'` switches off less than a fifth of the points.** It stops Whack-an-Elf and
  Sketch-Off paying (1.6 to 2.5 points a player a night). Calls, the point for fighting and every
  other phone game's rewards still flow: 7.5, 11.2 and 11.7 points a player a night remain.
- **A tie of three or more pays 6 points or none, by luck.** Only a game that scores everyone can
  settle one: Whack-an-Elf, Sketch-Off, and Ring Toss as a free-for-all, which pays nothing in that
  mode. Ring Toss settles 30% of these ties at 10 players and 36% at 15 (23% at 6), which is 0.6
  ties a night at 10 players and 1.8 at 15 that pay nothing where a party game pays 3 / 2 / 1.
  (Settling a tie of two, Ring Toss pays the table 6.2 to 6.8 points.)
- **Level places in Ring Toss mint points.** Level scores share a place and each takes its full
  value (`placeRewards`), so 20 to 41% of Ring Toss duels pay more than 6: 0.3 to 0.7 extra points
  a game. Whack-an-Elf and Sketch-Off split level scores by a coin and always pay 6.
- **The point for fighting follows Reprisals.** More than a quarter of duels are Reprisals, each
  fought by someone who has just fought. The night's busiest duelist fights 4.7, 5.6 and 6.6 duels
  (6, 10, 15 players), the least busy 1.0 to 1.2, and the busiest is an MVP in 33 to 39% of nights.
- **Nobody is far ahead.** First place has two fifths to a half more points than the middle of the
  table, and the MVP is shared in about one night in ten. With no lasting skill in the model this is
  a floor on the real spread.

### Rebalancing

The same 200 nights per table size, priced again under other reward rules. Three figures in a cell
are for 6 / 10 / 15 players.

**The target** (`TARGET` in `web/src/sim/points-rebalance.ts`):

- playing (phone games and fighting) is at least 65% of all points at every table size, so calls are
  at most 35%;
- the night's best caller is the MVP while somebody else has more points from playing in at most 10%
  of nights at every size;
- the table keeps its character as it grows: the shares of points from fighting, calls and games at
  10 and at 15 players are within 20 points of a hundred of those at 6, the three differences added
  up ("drift").

Today's rules meet it: playing is 84 / 78 / 82% of points, the best caller is the MVP over the best
player in 3 / 4 / 4% of nights, and drift is 19 at 10 players and 19 at 15. They meet it under 7 of
the 9 call assumptions (60% calling with 50 or 60% right misses on drift, 20 at 15 players). A quarter
of a point at 13 or more is what holds 15 players in line: half a point a call at every size puts
calls at 30% of points at 15 and drift at 28.

**One change at a time.** Each row is today's rules with one rule changed.

| rule changed | calls % | playing % | best caller is MVP % | drift at 10 / 15 | misses the target on |
|---|---|---|---|---|---|
| today's rules (half a point a call, a quarter at 13 or more) | 16 / 22 / 18 | 84 / 78 / 82 | 3 / 4 / 4 | 19 / 19 | meets the target |
| half a point at every size | 16 / 22 / 30 | 84 / 78 / 70 | 3 / 4 / 5 | 19 / 28 | drift at 15 |
| half a point at 9 or more players | 27 / 22 / 30 | 73 / 78 / 70 | 13 / 4 / 5 | 21 / 17 | best caller at 6, drift at 10 |
| half at 9 or more, a quarter at 13 or more | 27 / 22 / 18 | 73 / 78 / 82 | 13 / 4 / 4 | 21 / 30 | best caller at 6, drift |
| half a point, a quarter at 9 or more | 16 / 12 / 18 | 84 / 88 / 82 | 3 / 2 / 4 | 21 / 19 | drift at 10 |
| at most 3 correct calls paid a night | 14 / 12 / 6 | 86 / 88 / 94 | 0 / 0 / 0 | 18 / 30 | drift at 15 |
| at most 4 | 15 / 16 / 8 | 85 / 84 / 92 | 3 / 1 / 0 | 16 / 29 | drift at 15 |
| at most 5 | 16 / 18 / 10 | 84 / 82 / 90 | 3 / 2 / 0 | 17 / 27 | drift at 15 |
| at most 6 | 16 / 20 / 11 | 84 / 80 / 89 | 3 / 3 / 0 | 18 / 25 | drift at 15 |
| at most 8 | 16 / 21 / 14 | 84 / 79 / 86 | 3 / 5 / 1 | 19 / 21 | drift at 15 |
| a call pays only while watching | 8 / 12 / 10 | 92 / 88 / 90 | 2 / 3 / 1 | 20 / 21 | drift at 15 |
| a team series pays only its deciding round | 16 / 25 / 20 | 84 / 75 / 80 | 3 / 6 / 2 | 18 / 13 | meets the target |
| Ring Toss pays 3 / 2 / 1 settling a tie of three or more | 16 / 21 / 17 | 84 / 79 / 83 | 4 / 4 / 4 | 19 / 21 | drift at 15 |
| no placing game pays a duelist | 16 / 22 / 18 | 84 / 78 / 82 | 2 / 4 / 3 | 19 / 20 | meets the target |
| every placing game pays a duelist | 16 / 22 / 17 | 84 / 78 / 83 | 2 / 4 / 3 | 19 / 20 | meets the target |
| no point for starting a Reprisal | 16 / 22 / 18 | 84 / 78 / 82 | 4 / 5 / 2 | 17 / 18 | meets the target |
| a duel's winner takes 1 more | 14 / 20 / 16 | 86 / 80 / 84 | 2 / 4 / 2 | 22 / 23 | drift at 10 and 15 |

Four single changes meet the target as well as today's rules: a series paying only its deciding
round, no point for starting a Reprisal, and paying a duelist at no placing game or at every one.

- **Two things grow with the table, and each is answered by a rule.** Calls grow because every duel
  has two fewer callers than players, which is why a call is worth a quarter at 13 or more;
  team-game points grow because a table above eight plays a series that pays every round. Paying a
  series once alone takes games from 57 / 61% of points to 51 / 56% at 10 and 15 players and puts
  calls at 25 / 20%.
- **For calls to stay the 16% of points they are at 6 players** a call would be worth 0.67 of what it
  is worth today at 10 players (a third of a point) and 0.88 at 15 (0.22 of a point); with a series
  paying only its deciding round, 0.56 and 0.74 of today's worth.
- **The small rules move little.** Ring Toss paying a big tie adds 0.4 to 0.8 points a player a
  night at 10 and 15 players and changes no share by more than two points; duelists and place
  points, either way, change no share by more than a point (the places go to other people);
  dropping the point for starting a Reprisal takes 0.4 points a player a night and two to three
  points of share from fighting. None of them is needed to meet the target.
- **A win bonus makes duels decide more.** With 1 more to a duel's winner, fighting is 40 / 29 / 29%
  of points and the MVP changes without fighting in 50 to 56% of nights (42 to 43% today); the mix
  drifts 22 and 23 from the table of six.
- **Room duels and Nutcracker Knockout** pay bystanders nothing but calls under every rule here:
  there is no score to pay them by.

A cap, or a call that pays only while watching, leaves some correct calls paying nothing: under a
cap of 3 that is 16 / 49 / 69% of them, under a cap of 4 it is 5 / 34 / 59%, and watching-only 54 /
50 / 46%. Halves and quarters are kept as they are: a Party Score of 7.5 ranks above 7 and below 8,
and nothing is rounded.

**Packages.** Of the 252 packages of up to three changes (at most one of a kind), 79 meet the
target; today's rules, a package of none, is listed first. The first eight, in the order fewest
changes, then how many of the nine call assumptions above (60 to 100% calling, 50 to 75% right) each
still meets the target under, then least drift (the package that restates today's rules is left
out):

| package | calls % | playing % | best caller is MVP % | drift at 10 / 15 | holds in |
|---|---|---|---|---|---|
| today's rules | 16 / 22 / 18 | 84 / 78 / 82 | 3 / 4 / 4 | 19 / 19 | 7 of 9 |
| no point for starting a Reprisal | 16 / 22 / 18 | 84 / 78 / 82 | 4 / 5 / 2 | 17 / 18 | 9 of 9 |
| every placing game pays a duelist | 16 / 22 / 17 | 84 / 78 / 83 | 2 / 4 / 3 | 19 / 20 | 7 of 9 |
| no placing game pays a duelist | 16 / 22 / 18 | 84 / 78 / 82 | 2 / 4 / 3 | 19 / 20 | 7 of 9 |
| a series pays once | 16 / 25 / 20 | 84 / 75 / 80 | 3 / 6 / 2 | 18 / 13 | 6 of 9 |
| half a point a call, a quarter at 9 or more; a series pays once | 16 / 14 / 20 | 84 / 86 / 80 | 3 / 2 / 2 | 9 / 13 | 9 of 9 |
| a call pays only while watching; a series pays once | 8 / 14 / 12 | 92 / 86 / 88 | 2 / 5 / 2 | 13 / 14 | 9 of 9 |
| at most 8 calls paid a night; a series pays once | 16 / 25 / 16 | 84 / 75 / 84 | 3 / 4 / 1 | 18 / 11 | 9 of 9 |

Across the call assumptions, from 60% calling and 50% right to 100% calling and 75% right, calls
are 10 to 22% of points at 6 players, 14 to 29% at 10 and 11 to 24% at 15 under today's rules, and
the target is met under 7 of the nine. The two it misses are 60% calling with 50% and with 60%
right, each on drift 20 at 15 players.

What the rule in play is, beyond the numbers:

- **Fractions keep every call counting.** Calls decide the MVP in 27 / 30 / 27% of nights and no
  call is wasted, and the MVP is shared 10 / 11 / 7% of nights. Scores carry halves and quarters.
- **The cap bounds calls on a night, and a high cap bounds them loosely.** A player makes 9.8
  correct calls a night on average at 15 players, so nearly everyone reaches a cap of 4: calls then
  decide the MVP in 0% of nights and 59% of correct calls pay nothing. The model takes players to go
  on calling as often once theirs are used up; a real table may not. A cap of 4 at today's worth
  misses the target on drift (29 at 15 players) and shares the MVP in 23% of nights at 15.
- **Paying a series once takes 1.7 to 1.8 points a player a night** from tables of 10 and 15 (a
  team-game duel pays about 4 points in place of 10), and at a table of 9 or more the crews of the
  rounds before the deciding one are paid nothing for a round they won. It sits in the packages
  that hold under all nine call assumptions.

#### The calls table: a place in it pays, not each call

A third way to treat calls: a correct call pays no point of its own. At the end of the game the
players are ranked by how many duels they called right, and a place in that calls table pays Party
points down a ladder, as a placing game does. The model tries six ladders (3 / 2 / 1, 5 / 3 / 1,
4 / 3 / 2 / 1, 6 / 4 / 2, the top third of the table and the top half of it with 1 point a step),
three ways with callers who are level (each takes the place in full, they split the places they
fill, a draw parts them), a minimum of 1 or 2 correct calls, each with a series paying as today and
paying once: 72 calls tables. None meets the target, under any of the nine call assumptions.

**A ladder of fixed size pays calls too little at a big table.** 3 / 2 / 1 pays 6 points a game
whatever the table, so calls fall to 15 / 7 / 4% of points at 6 / 10 / 15 players and a correct call
is worth 0.46 / 0.14 / 0.05 of a point on average. The mix then changes with the table the other way
(drift 27 and 34, with level callers each taking the place). A draw and a series paying once bring
it to 14 and 21, one over the target at 15 players.

**A ladder that grows with the table comes closest, and still misses.** "The top third of the calls
table is paid: the last paid place takes 1 point and each place above it 1 more" (2 / 1 at 6
players, 3 / 2 / 1 at 10, 5 / 4 / 3 / 2 / 1 at 15), with a draw parting level callers and a series
paying once, has drift of 8 and 13 and calls at 6 / 6 / 9% of points, and misses only on the best
caller being the MVP over the best player in 12% of nights at 15 players (the target is 10%). It
holds in 1 of the 9 call assumptions, against 7 of 9 for today's rules.
Set beside today's rules and the cap of 4 (with a series paying as today):

| | 6: today | cap of 4 | calls table | 10: today | cap of 4 | calls table | 15: today | cap of 4 | calls table |
|---|---|---|---|---|---|---|---|---|---|
| Party Score, a player | 9.0 | 8.9 | 8.1 | 13.3 | 12.3 | 11.0 | 14.0 | 12.5 | 12.5 |
| share from calls | 16% | 15% | 6% | 22% | 16% | 5% | 18% | 8% | 8% |
| share from playing | 84% | 85% | 94% | 78% | 84% | 95% | 82% | 92% | 92% |
| correct calls that pay nothing | 0% | 5% | 51% | 0% | 34% | 60% | 0% | 59% | 58% |
| the best caller is the MVP over the best player | 3% | 3% | 6% | 4% | 1% | 8% | 4% | 0% | 11% |
| the MVP changes without calls | 27% | 24% | 27% | 30% | 8% | 28% | 27% | 0% | 49% |
| the MVP is shared | 10% | 10% | 22% | 11% | 14% | 14% | 7% | 23% | 15% |
| drift from 6 players | | | | 19 | 16 | 19 | 19 | 29 | 21 |

A correct call is worth 0.18 / 0.10 / 0.10 of a point on average in the calls table, against 0.50 /
0.50 / 0.25 under today's rules.

- **The top of a calls table is level often.** Two or more callers share the top in 33 / 37 / 37% of
  games at 6 / 10 / 15 players, and two are level somewhere in the first three places in about 9
  games in 10. The top caller has 4.6 / 8.7 / 14.0 correct calls. So a calls table needs a rule for
  level callers: sharing the place in full pays more (8 points a game for 3 / 2 / 1 against 6);
  a draw keeps the ladder's total and leaves level callers apart by luck.
- **Busy duelists are far down a calls table.** A duelist cannot call their own duel. The busiest
  duelist of a game fights 4.7 / 5.6 / 6.6 duels, can call 3.6 / 8.5 / 15.6, and is at the top of the
  calls table in 5 / 2 / 1% of games, against 45 / 32 / 20% for the least busy. Calls paid one by one
  carry the same handicap, but a place decides more by the last call than a point a call does.
- **It pays nothing until the end.** Nobody sees a point for a right call during the game: the calls
  table is a reveal at the end, beside the Crystal Ball award the recap already gives the best caller
  (`web/src/core/recap.ts`).
- **It keeps calls in the race for the MVP, at a big table too.** Calls still decide the MVP in
  27 / 28 / 49% of games, where the cap of 4 all but stops that at a big table (8 and 0%).

### A medal table for the snowboard event

North Pole Snowboard Cross's team knockout (`docs/games/snowcross.md`) is on the wheel itself, as a
ninth phone game, so this table compares medal options on a what-if copy of it. `web/src/sim/points.ts`
has a seam for the copy: a what-if game is put on the real wheel as one more choice, beside the real
one, an outcome generator says how it ends
(`(participants, teams, rng) => { winnerDuelist, podium, teamMembers, bot }`), and any medal table
is laid over the same nights (`withMedals`), so the options are exactly paired.

The outcomes are the real event's (`snowboardEvent` in `web/src/sim/points-pool.ts`). The room's
own rules say who rides: the whole table up to 16, the duelists captain two teams, and a team one
short takes a bot. Each time the event comes up it ends as one of a pool of whole events played by
`simulateEvent` (`web/src/sim/snowcross-sim.ts`) for that field did: 200 events each of 3 v 3, 5 v 5
and, for 15 players, 8 v 7 with a bot on the short team (16 riders). The riders are the same mixed
table of simulated people as the other pooled games, as many as ride, seated afresh for every event
(`seated`), so neither captain is the same hand every time; the bot is a steady, middling hand. The
room's own deal says which duelist captains the full team at an odd table (`assignTeams` gives the
first duelist the odd rider, so the second has the bot). The captains take the captains' seats and
each crew is shuffled onto its own team's. The winning team's captain takes the duel; a final dead
level between the teams is a coin by the host and pays no team. A bot on the podium keeps its place
and is paid nothing: its medal goes to nobody.

The game's rule is 3, 2, 1 for the medals and 1 for each member of the winning team
(`medalRewards` and `rewardBase` in the game's settings). The other rows are for comparison.

| the event | 6 players | 10 players | 15 players |
|---|---|---|---|
| comes up, a night | 0.49 | 0.91 | 1.52 |
| riders | 6 (3 v 3) | 10 (5 v 5) | 16 (8 v 7 and a bot) |
| gold and silver are team-mates (the duel is settled before the final) | 37% | 55% | 55% |
| all three medals to one team | 10% | 23% | 31% |
| a medal goes to the bot, unpaid | none | none | 39% |
| of them, gold | none | none | 12% |
| the short team, with its bot, wins | none | none | 57% |
| the first duelist wins | 48% | 49% | 43% |
| the host decides (dead level between the teams) | 0% | 0% | 0% |
| medals to the two duelists, of three | 0.89 | 0.60 | 0.33 |
| by chance | 1.00 | 0.60 | 0.38 |

| medals | 6: points a night | share | MVP changes | 10: points a night | share | MVP changes | 15: points a night | share | MVP changes |
|---|---|---|---|---|---|---|---|---|---|
| 3 / 2 / 1 | 3.0 | 5% | 18% | 5.5 | 4% | 24% | 8.0 | 4% | 23% |
| **3 / 2 / 1 and 1 to the winning team (the game's rule)** | 4.5 | 8% | 23% | 10.0 | 7% | 27% | 19.3 | 9% | 31% |
| 5 / 3 / 1 | 4.5 | 8% | 27% | 8.2 | 6% | 32% | 12.0 | 6% | 40% |
| 5 / 3 / 1 and 1 to the winning team | 5.9 | 10% | 28% | 12.7 | 9% | 36% | 23.3 | 10% | 44% |
| 2 / 1 / 0 | 1.5 | 3% | 15% | 2.7 | 2% | 19% | 4.0 | 2% | 12% |
| 2 / 1 / 0 and 1 to the winning team | 3.0 | 5% | 20% | 7.3 | 5% | 25% | 15.3 | 7% | 25% |
| gold only (3) | 1.5 | 3% | 18% | 2.7 | 2% | 18% | 4.0 | 2% | 16% |
| gold only (3) and 1 to the winning team | 3.0 | 5% | 23% | 7.3 | 5% | 27% | 15.3 | 7% | 31% |

The most one player took from the event in any one of the 200 nights, against a player's average
score for a night, under the game's rule: 9 points (93%) at 6 players, 13 (94%) at 10 and 12 (82%)
at 15. Under 3 / 2 / 1 alone it is 6, 9 and 9; under 5 / 3 / 1 with the team point 13, 19 and 18.
For scale, one Ring Toss duel pays 6 to 7 points and one team-game series about 10.

- **About half of finals are between team-mates** (37 to 55%), so the duel is settled before the
  last race and the final only splits gold and silver.
- **The duelists medal about as often as anybody.** They take 0.89, 0.60 and 0.33 of the three
  medals at 6, 10 and 15 players, where two riders of the field take 1.00, 0.60 and 0.38 by chance.
- **At 15 players two events in five pay one medal to nobody.** The bot on the short team takes a
  medal in 39% of events (gold in 12%), so 3 / 2 / 1 pays 5.3 points an event where a field with no
  bot pays 6. Every odd table up to 15 rides with a bot.
- **The short team is not the weaker one.** With its bot it wins 57% of events at 15 players (200
  pooled events: good to about ±7): the bot never fumbles, and stands in for a rider who is as
  likely a child or a grandparent as a quick hand. `npm run analyze:snowcross` seats both teams
  alike with the bot in the quickest hand's seat, which is the worst case for the short team: about
  a third of events.
- **The point to the winning team more than doubles what the event pays at a big table** (8.0 to
  19.3 points a night at 15), because half the table is on it.
- **One rider can take a medal each time the event comes up**, so at a table of six one player's
  biggest night from it is 93% of an average score for a night (132% under 5 / 3 / 1 with the team
  point).

## Full report (600 games per cell)

Run `GAMES=600 npm run analyze:economics` to regenerate it. Its tables are summarised above. The
deviation matrix (row = table, column = lone deviant, w = 0):

| table \ deviant | bid 1 | bid 2 | bid 3 | bid 4 | value-scaled | passive |
|---|---|---|---|---|---|---|
| **bid 1** | n/a | +0.85 ▲ | +0.68 ▲ | +0.57 ▲ | +0.75 ▲ | −0.01 |
| **bid 2** | −0.31 ▼ | n/a | +0.54 ▲ | +0.37 ▲ | +0.20 | +0.01 |
| **bid 3** | −0.25 | −0.29 ▼ | n/a | +0.16 | +0.23 | +0.08 |
| **bid 4** | +0.03 | +0.03 | +0.01 | n/a | +0.37 ▲ | +0.53 ▲ |
| **value-scaled** | −0.30 ▼ | −0.44 ▼ | −0.04 | −0.07 | n/a | +0.60 ▲ |
| **passive** | +1.68 ▲ | +1.42 ▲ | +0.88 ▲ | +0.57 ▲ | +1.08 ▲ | n/a |

With these strategies, **bid 3** is the only table nobody gains by leaving (the 95 % intervals are
about ±0.27).
