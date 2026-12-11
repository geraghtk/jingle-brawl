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

The final standings rank by **Party Score** = party points + 1 per correct call + 1 per duel fought
(`web/src/core/scoring.ts`). `npm run analyze:points` measures where those points come from.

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
rules priced that way give the engine's own points to the point (`web/src/sim/points-rules.test.ts`).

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

The figures are from `GAMES=300 npm run analyze:points` (300 nights per table size, 40 pooled
endings per phone game, 200 pooled snowboard events per field; `POOL` and `EVENTS` set the two; the
run takes about eleven minutes). A share of nights is good to about ±6 points of a hundred (±4 for one
near 10%), a mean score to about ±0.3 to ±0.5. `web/src/sim/points.balance.ts` checks that nights with pooled endings agree with
nights whose phone games are played out press by press (`npm run analyze:points -- --real 10`
prints the two side by side).

### A night

| | 6 players | 10 players | 15 players |
|---|---|---|---|
| duels | 8.3 | 14.2 | 22.2 |
| settled in the room | 41% | 43% | 42% |
| settled by each of the eight phone games | 6 to 9% | 6 to 7% | 6 to 8% |
| Reprisal duels | 2.3 | 3.9 | 6.4 |
| tied bids settled by a game | 1.5 | 3.7 | 7.0 |
| of them, three or more tied | 0.4 | 2.1 | 5.0 |

### Points a player a night, by source

| source | 6 players | share | 10 players | share | 15 players | share |
|---|---|---|---|---|---|---|
| fighting a duel | 2.76 | 29% | 2.85 | 18% | 2.97 | 15% |
| a correct call | 2.81 | 29% | 5.81 | 37% | 9.80 | 48% |
| Whack-an-Elf (3 / 2 / 1) | 0.86 | 9% | 1.18 | 8% | 1.37 | 7% |
| Sketch-Off (3 / 2 / 1) | 0.82 | 9% | 1.05 | 7% | 1.34 | 7% |
| Reindeer Ring Toss (3 / 2 / 1) | 0.88 | 9% | 0.69 | 4% | 0.77 | 4% |
| Pass the Gremlin (1 for lasting) | 0.33 | 3% | 0.56 | 4% | 0.62 | 3% |
| The Great Gift Conveyor (1 to the winning team) | 0.40 | 4% | 1.14 | 7% | 1.17 | 6% |
| Mecha Santa Mayhem (1 to the winning team) | 0.41 | 4% | 1.15 | 7% | 1.17 | 6% |
| Elf Tower Wars (1 to the winning team) | 0.36 | 4% | 1.13 | 7% | 1.20 | 6% |
| all phone games | 4.07 | 42% | 6.90 | 44% | 7.64 | 37% |
| **Party Score** | 9.63 | | 15.55 | | 20.40 | |

### The spread, and what decides it

| | 6 players | 10 players | 15 players |
|---|---|---|---|
| first place | 12.7 | 20.7 | 27.3 |
| the middle of the table | 9.5 | 15.5 | 20.3 |
| last place | 6.7 | 10.8 | 14.2 |
| the MVP is shared | 25% | 18% | 17% |
| the MVP changes without the point for fighting | 47% | 47% | 52% |
| the MVP changes without calls | 50% | 52% | 59% |
| the MVP changes without any phone game's points | 81% | 81% | 80% |
| the MVP changes without one game's points | 19 to 36% | 18 to 46% | 18 to 54% |

Of the single games, Whack-an-Elf and Sketch-Off decide the MVP most often (they come up as duels
and as ties) and Pass the Gremlin least.

### One duel: the two in it against everyone else

Points each, the phone game's included:

| a duelist / anyone else | 6 players | 10 players | 15 players |
|---|---|---|---|
| a duel in the room | 1.00 / 0.51 | 1.00 / 0.51 | 1.00 / 0.51 |
| a duel on the phones | 1.43 / 1.26 | 1.65 / 1.19 | 1.59 / 0.93 |

What one duel pays beyond the point for fighting, to the two duelists together and to everyone else
together:

| the duel is | 6 players | 10 players | 15 players |
|---|---|---|---|
| in the room, or Nutcracker Knockout | 0 / 0 | 0 / 0 | 0 / 0 |
| Pass the Gremlin | 0 / 2.8 | 0 / 4.6 | 0 / 4.5 |
| Reindeer Ring Toss | 0 / 6.5 | 0 / 6.3 | 0 / 6.7 |
| Whack-an-Elf, Sketch-Off | 1.9 / 4.1 | 1.3 / 4.7 | 0.9 / 5.1 |
| a team game | 1.0 / 2.0 | 2.5 / 7.6 | 2.5 / 7.5 |

### Calls: how often, and how well

The share of all points that are correct calls (the same nights, the calls worked out again):

| players who call / calls that are right | 6 players | 10 players | 15 players |
|---|---|---|---|
| 60% / 50% | 19% | 26% | 35% |
| 85% / 50% | 26% | 33% | 44% |
| 85% / 60% | 29% | 37% | 48% |
| 100% / 60% | 33% | 41% | 52% |
| 85% / 75% | 34% | 43% | 54% |
| 100% / 75% | 38% | 47% | 58% |

Across all of these the MVP changes when calls are taken away in 46 to 59% of nights, and in 10 to
18% of nights the MVP is the table's best caller while somebody else has more points from playing.

### Findings

- **Calls are the biggest source, and grow with the table.** A duel gives two people a point for
  fighting and everyone else a chance at a point for calling it, so at 15 players calls are about
  half of all points and fighting is 15%. A player's points for fighting stay near 3 a night at
  every table size; their points for calling go from 2.8 to 9.8.
- **A duel in the room pays the table almost nothing.** It is 1 point to each duelist and half a
  point to each caller. A duel on the phones pays about half as much again to the duelists and
  twice as much to the rest.
- **The games pay different people.** Ring Toss and the Gremlin pay only the bystanders; Whack-an-Elf
  and Sketch-Off pay places to anyone, duelists included (2 of the 6 points at a table of six); a
  team game pays the winning captain with their team; Nutcracker Knockout and a room duel pay
  nobody.
- **A team game pays two and a half times as much one seat past eight.** At 8 players it is one game and 4
  points; at 9 it is a best of three with a new crew each round, every round pays its winning team,
  and the duel pays 10.2 points (2.5 rounds). Team-game points a player a night go from 1.2 at a
  table of eight to 3.3 at nine.
- **`partyPrize: 'none'` switches off less than a fifth of the points.** It stops Whack-an-Elf and
  Sketch-Off paying (1.7 to 2.7 points a player a night). Calls, the point for fighting and every
  other phone game's rewards still flow: 8.1, 13.4 and 17.7 points a player a night remain.
- **A tie of three or more pays 6 points or none, by luck.** Only a game that scores everyone can
  settle one: Whack-an-Elf, Sketch-Off, and Ring Toss as a free-for-all, which pays nothing in that
  mode. Ring Toss settles a third of these ties at 10 and 15 players (a quarter at 6), which is 0.7
  ties a night at 10 players and 1.7 at 15 that pay nothing where a party game pays 3 / 2 / 1.
  (Settling a tie of two, Ring Toss pays the table 6.3 to 6.5 points.)
- **Level places in Ring Toss mint points.** Level scores share a place and each takes its full
  value (`placeRewards`), so 23 to 42% of Ring Toss duels pay more than 6: 0.3 to 0.6 extra points
  a game. Whack-an-Elf and Sketch-Off split level scores by a coin and always pay 6.
- **The point for fighting follows Reprisals.** More than a quarter of duels are Reprisals, each
  fought by someone who has just fought. The night's busiest duelist fights 4.7, 5.7 and 6.8 duels
  (6, 10, 15 players), the least busy 1.0 to 1.2, and the busiest is an MVP in 23 to 33% of nights.
- **Nobody is far ahead.** First place has about a third more points than the middle of the table,
  and the MVP is shared in about one night in five. With no lasting skill in the model this is a
  floor on the real spread.

### Rebalancing

The same 300 nights per table size, priced again under other reward rules. Three figures in a cell
are for 6 / 10 / 15 players.

**The target** (a proposal, in `TARGET` in `web/src/sim/points-rebalance.ts`):

- playing (phone games and fighting) is at least 65% of all points at every table size, so calls are
  at most 35%;
- the night's best caller is the MVP while somebody else has more points from playing in at most 10%
  of nights at every size;
- the table keeps its character as it grows: the shares of points from fighting, calls and games at
  10 and at 15 players are within 20 points of a hundred of those at 6, the three differences added
  up ("drift").

Today's rules miss all three: playing is 71 / 63 / 52%, the best caller is the MVP over the best
player in 13 / 15 / 15% of nights, and drift is 21 at 10 players and 38 at 15.

**One change at a time.** None meets the target alone.

| rule changed | calls % | playing % | best caller is MVP % | drift at 10 / 15 | misses the target on |
|---|---|---|---|---|---|
| today's rules | 29 / 37 / 48 | 71 / 63 / 52 | 13 / 15 / 15 | 21 / 38 | all three |
| a call is worth half a point | 17 / 23 / 32 | 83 / 77 / 68 | 5 / 6 / 4 | 22 / 29 | drift |
| half a point at 9 or more players | 29 / 23 / 32 | 71 / 77 / 68 | 13 / 6 / 4 | 25 / 19 | best caller at 6, drift at 10 |
| half at 9 or more, a quarter at 13 or more | 29 / 23 / 19 | 71 / 77 / 81 | 13 / 6 / 1 | 25 / 33 | best caller at 6, drift |
| half a point, a quarter at 13 or more | 17 / 23 / 19 | 83 / 77 / 81 | 5 / 6 / 1 | 22 / 22 | drift |
| half a point, a quarter at 9 or more | 17 / 13 / 19 | 83 / 87 / 81 | 5 / 2 / 1 | 24 / 22 | drift |
| at most 3 correct calls paid a night | 26 / 23 / 22 | 74 / 77 / 78 | 8 / 0 / 0 | 20 / 24 | drift |
| at most 4 | 28 / 28 / 27 | 72 / 72 / 73 | 12 / 3 / 0 | 16 / 19 | best caller at 6 |
| at most 5 | 29 / 32 / 32 | 71 / 68 / 68 | 13 / 9 / 0 | 18 / 19 | best caller at 6 |
| at most 6 | 29 / 35 / 36 | 71 / 65 / 64 | 13 / 13 / 1 | 19 / 21 | all three |
| at most 8 | 29 / 37 / 42 | 71 / 63 / 58 | 13 / 14 / 7 | 20 / 26 | all three |
| a call pays only a player not playing in that duel's game | 16 / 24 / 34 | 84 / 76 / 66 | 8 / 11 / 13 | 23 / 36 | best caller, drift |
| a team series pays only its deciding round | 29 / 43 / 53 | 71 / 57 / 47 | 13 / 15 / 15 | 27 / 48 | all three |
| Ring Toss pays 3 / 2 / 1 settling a tie of three or more | 29 / 36 / 46 | 71 / 64 / 54 | 13 / 14 / 13 | 21 / 35 | all three |
| no placing game pays a duelist | 29 / 37 / 48 | 71 / 63 / 52 | 15 / 16 / 17 | 21 / 37 | all three |
| every placing game pays a duelist | 29 / 37 / 48 | 71 / 63 / 52 | 12 / 16 / 15 | 21 / 37 | all three |
| no point for starting a Reprisal | 30 / 38 / 49 | 70 / 62 / 51 | 14 / 14 / 15 | 19 / 37 | all three |
| a duel's winner takes 1 more | 26 / 34 / 45 | 74 / 66 / 55 | 8 / 12 / 12 | 25 / 38 | all three |

- **Two things grow with the table, and each hides the other.** Calls grow because every duel has
  two fewer callers than players; team-game points grow because a table above eight plays a series
  that pays every round. Cutting calls alone leaves games at 49 to 62% of points at a big table;
  paying a series once alone pushes calls to 43 and 53%. Both have to move.
- **For calls to stay the 29% of points they are at 6 players** a call would be worth 0.69 of a point
  at 10 players and 0.45 at 15; with a series paying once, 0.56 and 0.36.
- **The small rules move little.** Ring Toss paying a big tie adds 0.4 to 0.7 points a player a
  night at 10 and 15 players and changes no share by more than three points; duelists and place
  points, either way, change no share by a point (the places go to other people); dropping the
  point for starting a Reprisal takes 0.3 to 0.4 points a player a night and two to three points of
  share from fighting. None of them is needed to meet the target, and none stops a package meeting it.
- **A win bonus makes duels decide more.** With 1 more to a duel's winner, fighting is 38 / 25 / 20%
  of points and the MVP changes without fighting in 60 to 65% of nights (47 to 52% today).
- **Room duels and Nutcracker Knockout** pay bystanders nothing but calls under every rule here:
  there is no score to pay them by.

A cap, or a call that pays only while watching, leaves some correct calls paying nothing: under a
cap of 3 that is 16 / 49 / 69% of them, under a cap of 4 it is 5 / 34 / 59%, and watching-only 52 /
48 / 43%. Halves and quarters are kept as they are: a Party Score of 7.5 ranks above 7 and below 8,
and nothing is rounded.

**Packages.** Of the 252 packages of up to three changes (at most one of a kind), 24 meet the
target; none has fewer than two changes, and every one but two pays a team series once. Those with
two changes, with how many of the nine call assumptions above (60 to 100% calling, 50 to 75%
right) each still meets the target under:

| package | calls % | playing % | best caller is MVP % | drift at 10 / 15 | holds in |
|---|---|---|---|---|---|
| at most 3 calls paid a night; a series pays once | 26 / 27 / 26 | 74 / 73 / 74 | 8 / 0 / 0 | 7 / 9 | 9 of 9 |
| half a point a call, a quarter at 9 or more; a series pays once | 17 / 16 / 22 | 83 / 84 / 78 | 5 / 2 / 1 | 8 / 13 | 9 of 9 |
| half a point a call, a quarter at 13 or more; a series pays once | 17 / 27 / 22 | 83 / 73 / 78 | 5 / 6 / 1 | 20 / 13 | 6 of 9 |
| at most 4 calls paid a night; every placing game pays a duelist | 28 / 28 / 27 | 72 / 72 / 73 | 10 / 3 / 0 | 17 / 20 | 2 of 9 |

**Recommended** (the fewest changes that meet the target, then the most call assumptions, then the
least drift):

- A player is paid for at most 3 correct calls in a night.
- In a best-of-three team game only the round that decides it pays its winning team.

**Runner-up** (the best that treats calls another way):

- A correct call is worth half a point, and a quarter of a point at a table of 9 or more.
- In a best-of-three team game only the round that decides it pays its winning team.

| | 6: today | recommended | runner-up | 10: today | recommended | runner-up | 15: today | recommended | runner-up |
|---|---|---|---|---|---|---|---|---|---|
| Party Score, a player | 9.6 | 9.2 | 8.2 | 15.6 | 10.8 | 9.3 | 20.4 | 11.6 | 11.0 |
| from fighting | 2.76 (29%) | 2.76 (30%) | 2.76 (33%) | 2.85 (18%) | 2.85 (26%) | 2.85 (31%) | 2.97 (15%) | 2.97 (26%) | 2.97 (27%) |
| from phone games | 4.07 (42%) | 4.07 (44%) | 4.07 (49%) | 6.90 (44%) | 4.98 (46%) | 4.98 (54%) | 7.64 (37%) | 5.61 (48%) | 5.61 (51%) |
| from calls | 2.81 (29%) | 2.36 (26%) | 1.41 (17%) | 5.81 (37%) | 2.96 (27%) | 1.45 (16%) | 9.80 (48%) | 3.00 (26%) | 2.45 (22%) |
| share from playing | 71% | 74% | 83% | 63% | 73% | 84% | 52% | 74% | 78% |
| the best caller is the MVP over the best player | 13% | 8% | 5% | 15% | 0% | 2% | 15% | 0% | 1% |
| the MVP changes without fighting | 47% | 54% | 47% | 47% | 58% | 45% | 52% | 56% | 50% |
| the MVP changes without calls | 50% | 38% | 32% | 52% | 7% | 27% | 59% | 0% | 19% |
| the MVP changes without games | 81% | 82% | 78% | 81% | 80% | 75% | 80% | 78% | 76% |
| first to last | 6.0 | 5.9 | 5.8 | 9.9 | 8.8 | 8.7 | 13.1 | 11.5 | 11.3 |
| the MVP is shared | 25% | 27% | 15% | 18% | 25% | 7% | 17% | 16% | 5% |
| correct calls that pay nothing | 0% | 16% | 0% | 0% | 49% | 0% | 0% | 69% | 0% |
| drift from 6 players | | | | 21 | 7 | 8 | 38 | 9 | 13 |

Across the call assumptions, from 60% calling and 50% right to 100% calling and 75% right, calls
are 19 to 38% of points at 6 players, 26 to 47% at 10 and 35 to 58% at 15 under today's rules; 19
to 29%, 25 to 28% and 26% under the recommended package; 11 to 23%, 10 to 21% and 14 to 30% under
the runner-up. Both packages meet the target under all nine; today's rules under none.

What the two packages are, beyond the numbers:

- **The cap is the surer bound and makes calls a flat bonus at a big table.** Whatever a table's
  callers do, nobody has more than 3 points from calls, which is why the package holds across every
  call assumption. At 10 and 15 players nearly everyone reaches the cap (2.96 and 3.00 points a
  player), so calls decide the MVP in 7% and 0% of nights and seven correct calls in ten at 15
  players pay nothing. The model takes players to go on calling as often once theirs are used up;
  a real table may not.
- **Fractions keep every call counting.** Under the runner-up calls decide the MVP in 32 / 27 / 19%
  of nights and no call is wasted, and the MVP is shared less often (15 / 7 / 5%). Scores carry
  halves and quarters, and a table of six is changed too (calls fall from 29% to 17% of its
  points).
- **Paying a series once takes 1.9 to 2.0 points a player a night** from tables of 10 and 15 (a
  team-game duel pays about 4 points in place of 10), and at a table of 9 or more the crews of the
  rounds before the deciding one are paid nothing for a round they won.

#### The calls table: a place in it pays, not each call

A third way to treat calls: a correct call pays no point of its own. At the end of the game the
players are ranked by how many duels they called right, and a place in that calls table pays Party
points down a ladder, as a placing game does. The model tries six ladders (3 / 2 / 1, 5 / 3 / 1,
4 / 3 / 2 / 1, 6 / 4 / 2, the top third of the table and the top half of it with 1 point a step),
three ways with callers who are level (each takes the place in full, they split the places they
fill, a draw parts them), a minimum of 1 or 2 correct calls, each with a series paying as today and
paying once: 72 calls tables.

**A ladder of fixed size pays calls too little at a big table.** 3 / 2 / 1 pays 6 points a game
whatever the table, so calls fall to 16 / 8 / 5% of points at 6 / 10 / 15 players and a correct call
is worth 0.48 / 0.14 / 0.06 of a point on average. The mix then changes with the table the other way
(drift 31 and 37), and no fixed ladder meets the target.

**A ladder that grows with the table does.** "The top third of the calls table is paid: the last
paid place takes 1 point and each place above it 1 more" (2 / 1 at 6 players, 3 / 2 / 1 at 10,
5 / 4 / 3 / 2 / 1 at 15), with a draw parting level callers and a series paying once, meets the
target. Under the calls assumptions it holds in 5 of 9, against 9 of 9 for the cap and for
fractions. Set beside the two packages:

| | 6: cap of 3 | fractions | calls table | 10: cap of 3 | fractions | calls table | 15: cap of 3 | fractions | calls table |
|---|---|---|---|---|---|---|---|---|---|
| Party Score, a player | 9.2 | 8.2 | 7.3 | 10.8 | 9.3 | 8.4 | 11.6 | 11.0 | 9.6 |
| from calls | 2.36 (26%) | 1.41 (17%) | 0.50 (7%) | 2.96 (27%) | 1.45 (16%) | 0.60 (7%) | 3.00 (26%) | 2.45 (22%) | 1.00 (10%) |
| share from playing | 74% | 83% | 93% | 73% | 84% | 93% | 74% | 78% | 90% |
| a correct call is worth, on average | 0.84 | 0.50 | 0.18 | 0.51 | 0.25 | 0.10 | 0.31 | 0.25 | 0.10 |
| correct calls that pay nothing | 16% | 0% | 51% | 49% | 0% | 60% | 69% | 0% | 58% |
| the best caller is the MVP over the best player | 8% | 5% | 7% | 0% | 2% | 7% | 0% | 1% | 10% |
| the MVP changes without calls | 38% | 32% | 35% | 7% | 27% | 34% | 0% | 19% | 44% |
| the MVP is shared | 27% | 15% | 23% | 25% | 7% | 25% | 16% | 5% | 21% |

- **The top of a calls table is level often.** Two or more callers share the top in 39 / 33 / 32% of
  games at 6 / 10 / 15 players, and two are level somewhere in the first three places in about 9
  games in 10. The top caller has 4.5 / 8.7 / 13.9 correct calls. So a calls table needs a rule for
  level callers: sharing the place in full pays more (8 points a game for 3 / 2 / 1 against 6);
  a draw keeps the ladder's total and leaves level callers apart by luck.
- **Busy duelists are far down a calls table.** A duelist cannot call their own duel. The busiest
  duelist of a game fights 4.7 / 5.7 / 6.8 duels, can call 3.5 / 8.5 / 15.5, and is at the top of the
  calls table in 4 / 3 / 2% of games, against 48 / 28 / 19% for the least busy. Calls paid one by one
  carry the same handicap, but a place decides more by the last call than a point a call does.
- **It pays nothing until the end.** Nobody sees a point for a right call during the game: the calls
  table is a reveal at the end, beside the Crystal Ball award the recap already gives the best caller
  (`web/src/core/recap.ts`).
- **It keeps calls in the race for the MVP.** Calls still decide the MVP in 35 / 34 / 44% of games,
  where the cap all but stops that at a big table (7 and 0%).

### A medal table for the snowboard event

North Pole Snowboard Cross's team knockout (`docs/games/snowcross.md`) is not on the wheel, so
`web/src/sim/points.ts` has a seam for it: a what-if game is put on the real wheel as one more
choice, an outcome generator says how it ends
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
| comes up, a night | 0.59 | 0.93 | 1.59 |
| riders | 6 (3 v 3) | 10 (5 v 5) | 16 (8 v 7 and a bot) |
| gold and silver are team-mates (the duel is settled before the final) | 43% | 52% | 59% |
| all three medals to one team | 11% | 25% | 33% |
| a medal goes to the bot, unpaid | none | none | 41% |
| of them, gold | none | none | 12% |
| the short team, with its bot, wins | none | none | 56% |
| the first duelist wins | 57% | 46% | 44% |
| the host decides (dead level between the teams) | 0% | 0% | 0% |
| medals to the two duelists, of three | 0.90 | 0.61 | 0.30 |
| by chance | 1.00 | 0.60 | 0.38 |

| medals | 6: points a night | share | MVP changes | 10: points a night | share | MVP changes | 15: points a night | share | MVP changes |
|---|---|---|---|---|---|---|---|---|---|
| 3 / 2 / 1 | 3.5 | 6% | 24% | 5.6 | 4% | 28% | 8.2 | 3% | 32% |
| **3 / 2 / 1 and 1 to the winning team (the game's rule)** | 5.3 | 9% | 25% | 10.2 | 6% | 30% | 20.1 | 6% | 44% |
| 5 / 3 / 1 | 5.3 | 9% | 28% | 8.4 | 5% | 37% | 12.4 | 4% | 46% |
| 5 / 3 / 1 and 1 to the winning team | 7.0 | 11% | 30% | 13.0 | 8% | 40% | 24.2 | 8% | 54% |
| 2 / 1 / 0 | 1.8 | 3% | 17% | 2.8 | 2% | 20% | 4.1 | 1% | 20% |
| 2 / 1 / 0 and 1 to the winning team | 3.5 | 6% | 21% | 7.4 | 5% | 26% | 16.0 | 5% | 38% |
| gold only (3) | 1.8 | 3% | 23% | 2.8 | 2% | 22% | 4.2 | 1% | 21% |
| gold only (3) and 1 to the winning team | 3.5 | 6% | 27% | 7.4 | 5% | 29% | 16.1 | 5% | 39% |

The most one player took from the event in any one of the 300 nights, against a player's average
score for a night, under the game's rule: 13 points (126%) at 6 players, 10 (62%) at 10 and 12 (57%)
at 15. Under 3 / 2 / 1 alone it is 10, 7 and 8; under 5 / 3 / 1 with the team point 19, 14 and 16.
For scale, one Ring Toss duel pays 6 to 7 points and one team-game series about 10.

- **About half of finals are between team-mates** (43 to 59%), so the duel is settled before the
  last race and the final only splits gold and silver.
- **The duelists medal about as often as anybody.** They take 0.90, 0.61 and 0.30 of the three
  medals at 6, 10 and 15 players, where two riders of the field take 1.00, 0.60 and 0.38 by chance.
- **At 15 players two events in five pay one medal to nobody.** The bot on the short team takes a
  medal in 41% of events (gold in 12%), so 3 / 2 / 1 pays 5.2 points an event where a field with no
  bot pays 6. Every odd table up to 15 rides with a bot.
- **The short team is not the weaker one.** With its bot it wins 56% of events at 15 players (200
  pooled events: good to about ±7): the bot never fumbles, and stands in for a rider who is as
  likely a child or a grandparent as a quick hand. `npm run analyze:snowcross` seats both teams
  alike with the bot in the quickest hand's seat, which is the worst case for the short team: about
  a third of events.
- **The point to the winning team more than doubles what the event pays at a big table** (8.2 to
  20.1 points a night at 15), because half the table is on it.
- **One rider can take a medal each time the event comes up**, so at a table of six one player's
  biggest night from it is more than a whole average score.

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
