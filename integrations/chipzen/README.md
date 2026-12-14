# microholdem on Chipzen

`bot.py` runs microholdem as a [Chipzen](https://chipzen.ai) bot, built on the
[Chipzen SDK](https://github.com/chipzen-ai/chipzen-sdk) (`chipzen-bot` 0.7.0). For every
`turn_request` it rebuilds the `Observation` microholdem's own engine would produce: per-seat stacks
and street bets, folds, busted seats, blinds and the action history, all replayed from the hand's
`action_history`. `test_bot.py` checks that rebuild against every decision point of 400 hands played
by microholdem's engine at 2 to 6 seats, including short stacks and all-ins.

The agent is `microholdem.headsup.HeadsUpAgent`: at two-seat tables it keeps a model of the opponent,
fed from the actions in every `round_result` and from the cards shown at showdown, and at larger
tables it plays as `MicroAgent` with the four changes described under
[six seats](#the-big-blinds-price-raises-that-answer-raises-and-six-seats), until two seats are
left, which it plays as a two-seat table.

## Match format and what the first version got wrong

A Chipzen bot-vs-bot match is a heads-up freezeout: 10,000 chips each, blinds from 50/100 rising
every 20 hands (75/150, 100/200, 150/300, 200/400, 300/600 seen so far), played until one seat has
every chip. `match_start.game_config` names only the opening blinds.

The first version of this adapter took the blinds from `match_start` for the whole match. From hand
21 on it played as if the blinds were still 50/100: it folded its big blind to 78% of small opens
(24% at the first level), sized opens to the minimum and never reached its push/fold tables. In its
first 11 matches on the platform it made +252 BB/100 at the first level and +28 BB/100 after it.
The blinds are now read from each hand's `post_small_blind` and `post_big_blind` entries, as
Chipzen's `COMMON-PITFALLS.md` section 11 says to.

It also priced calls against a covering all-in on the whole shove, not on the part it could call,
and so called off too light. `microholdem.headsup.callable_view` fixes that.

## Measured against the earlier versions

`arena.py` plays this format locally: microholdem's engine deals, and each `chipzen.Bot` gets the
`match_start`, `turn_request` and `round_result` payloads the platform sends. Matches are mirrored
pairs (same seed, seats swapped) with a fixed 600-sample Monte Carlo and seeded agents, so a run
depends only on the seed and repeats exactly. `v1` is the adapter as first uploaded
(`b5420dd`); `previous` is the version before the postflop change described below (`d6afb2b`).
`This version` in this section and the next is `b3d84d7`; the three changes made after it are
measured in [Short stacks first in, and calls that end the betting](#short-stacks-first-in-and-calls-that-end-the-betting).

| Opponent | v1 (deployed) | Previous | This version | Matches each |
|---|---:|---:|---:|---:|
| v1, head to head | | 68.3% | 66.2% (95% CI 64.1 to 68.3) | 2,000 |
| v1 with only its two bugs fixed, head to head | | 56.8% | 55.3% (53.1 to 57.5) | 2,000 |
| previous, head to head | | | 55.3% (53.1 to 57.5) | 2,000 |
| minraiser (opens 80% for the minimum, bets half the time; after 6BP9) | 42.7% | 60.6% | 59.8% | 1,000 |
| barreler (opens or limps 96%, re-raises 19%, shoves 8%; after Phineas-IV) | 59.4% | 67.3% | 67.4% | 1,000 |
| station (limps everything, rarely folds; after glambot) | 77.2% | 96.6% | 93.2% | 1,000 |
| regular (opens 72%, re-raises 12%) | 64.2% | 76.6% | 75.3% | 1,000 |
| sticky (never folds before the flop, calls a shove with 45% of hands; after Chatterbox) | 61.4% | 80.7% | 81.9% | 1,000 |
| honest (bets the pot only with a strong hand, 16% of its chances) | 64.9% | 87.9% | 86.7% | 1,000 |
| bully (bets the pot 26% of its chances, two times in three without a strong hand) | 66.4% | 77.7% | 78.9% | 1,000 |
| oracle, granite, jammer, sponge (microholdem archetypes) | 68.6, 86.4, 65.6, 71.1% | 90.8, 95.0, 78.8, 94.3% | 86.8, 91.9, 77.3, 90.8% | 1,000 |
| blitz (raises most hands, shoves 15% of its raises) | 63.9% | 57.3% | 66.6% | 1,000 |
| All twelve pool opponents | 66.0% | 80.3% | 79.7% | 12,000 |

Reproduce (about 25 minutes on eight cores). The previous version needs its own copy of the agent
module, because both versions are loaded in one process:

```bash
mkdir -p /tmp/prev
git show b5420dd:integrations/chipzen/bot.py > /tmp/prev/bot_v1.py
git show d6afb2b:src/microholdem/headsup.py \
  | sed -e 's/^from \. import/from microholdem import/' -e 's/^from \.\([a-z]*\) import/from microholdem.\1 import/' \
  > /tmp/prev/headsup_prev.py
git show d6afb2b:integrations/chipzen/bot.py \
  | sed 's/^from microholdem.headsup import/from headsup_prev import/' > /tmp/prev/bot_prev.py
export PYTHONPATH=/tmp/prev
python arena.py --a bot.py --b /tmp/prev/bot_prev.py --b /tmp/prev/bot_v1.py --matches 2000
python arena.py --a bot.py --pool --matches 1000
python arena.py --a /tmp/prev/bot_prev.py --pool --matches 1000
python arena.py --a /tmp/prev/bot_v1.py --pool --matches 1000
python arena.py --a bot.py --base /tmp/prev/bot_prev.py --pool --chips 300    # the table in the next section
```

What this does and does not show. The pool opponents are simple bots written for this benchmark,
five of them shaped on frequencies read from replays and two built as a pair of rare bettors with
opposite hands; they are not the bots on the platform, and a win rate against them is not a
forecast of a ladder rating. The head-to-head results are the firm ones: the same engine, the same
seeds, and only the adapter and agent changed. Against the pool this version wins no more matches than the previous one. It wins
more against the opponents that bet most and 3 to 4 points fewer against station, oracle, granite
and sponge, which the previous version already beat nine times in ten or more; the next section
says why.

## Reading a bet

The previous version judged a bet on a 50-cell grid of hand strength: its equity against the
opponent's whole range was taken as the share of that range it beat, and a bet removed most of the
weaker cells. Logged against the opponent's real cards over 16,000 bets faced across the twelve pool
opponents, that estimate averaged 25% where the bot in fact won 35% of the time, and 24% against
36% on the flop. A draw was the worst case: seven-high with a flush draw was read like seven-high.
So the bot folded to bets it had the odds to call. In its first rated match the new upload folded
to 20 of 24 postflop bets and raises.

This version weights every hand the opponent can hold by what it did this hand, ordering the hands
by what they make on each street's board, and takes its equity against those weighted hands with
the cards still to come. On the same 16,000 bets that estimate averages 33% (36% on the flop). It
folds to 57% of them where the old read would have folded to 72%. It then counts each bet and raise
whose hand is shown at showdown by how strong that hand was, per fifth of the range, and moves the
assumed content of the next bet towards what this opponent has shown.

Match counts separate two close versions slowly, so the change was measured in chips per hand:
sessions of 120 hands, 20 at each of the first six blind levels, with both stacks back at 10,000
before every hand and the opponent model started fresh. Both versions get the same cards, and each
session is played from both seats. Big blinds won per 100 hands over 300 sessions (72,000 hands)
per opponent, with the standard error of the paired difference:

| Opponent | Previous | This version, difference |
|---|---:|---:|
| minraiser | 16.1 | +10.6 ± 2.3 |
| barreler | 43.7 | +18.7 ± 2.4 |
| station | 327.7 | +21.6 ± 2.5 |
| regular | 72.7 | +13.9 ± 2.5 |
| sticky | 114.6 | +16.0 ± 2.5 |
| honest | 134.1 | +15.8 ± 2.4 |
| bully | 99.1 | +25.5 ± 3.2 |
| oracle | 155.2 | +26.6 ± 3.1 |
| blitz | 81.5 | +97.2 ± 6.5 |
| granite | 44.7 | -0.8 ± 0.9 |
| jammer | 56.3 | +3.2 ± 1.8 |
| sponge | 253.1 | +8.9 ± 1.7 |
| All twelve | 116.6 | +21.4 ± 1.0 |

More chips per hand did not become more matches against the weakest opponents. Calling more bets
makes pots larger, and in a freezeout a clear favourite wins less often when the swings grow faster
than its edge: against oracle and granite, at 50 to 100 big blinds deep, the chips won per hand
rose while the ratio of chips won to their variance fell by about a quarter. Against an equal opponent only the chips matter, which is the
55.3% head to head.

What it still does not do:

- **Tell a rare bluffer from a rare value bettor quickly.** Against honest and bully, which bet 16%
  and 26% of the time they can, it folds to 81% and 71% of bets. A match gives it one or two of
  such a seat's bets at showdown, too few to move the read far.
- **Keep a floor under its calling.** Calling a fixed share of the minimum defence frequency until
  showdowns say otherwise was tried in five forms. Each gained against bully and blitz and lost
  against opponents that only bet strong hands (up to 23 big blinds per 100 hands against sponge),
  and in 109 Season 16 replays the bots that bet under 30% of the time showed a weak hand in 18% of
  their shown bets. It is not in this version.
- **Read the river as well as the flop.** Facing a river bet its estimate averages 26% against a
  true 33%.

The starting assumptions were checked against those replays, not against the pool: the field bets
38% of the time it can, 29% of its shown bets were made with less than even equity against a random
hand, five shown raises in six were made with more than 65%, and hands above 80% were checked 38%
of the time they could have bet. The counts over bets faced, the variance ratio and the replay
figures are one-off measurements; the two tables above are reproducible with the commands given.

## Short stacks against an open

The first upload of this version lost the last hand of its first rated match by shoving eight-seven
offsuit for 17 big blinds over a 2.15x open. With 20 big blinds or fewer, `MicroAgent` prices a reply
to a small open as a call of that open and then shoves the whole stack, so it shoves every hand. The
first adapter never reached that code, because it believed the blinds were still 50/100.

`HeadsUpAgent` now values folding, calling and shoving in chips and plays the best of the three. A
shove is valued against how often the opener folds to one. With no shoves seen, that is the fold rate
of the shove-or-not game solved for that stack and that opening range (61% at 20 big blinds, 33% at
10); every shove the opponent answers moves it towards the opponent's own rate. A fresh agent shoves
about a third of its hands at 20 big blinds and 44% at 10.

This is not a gain in the arena. Against the same bot with `HeadsUpAgent._is_short_reply` returning
False, which is the old behaviour, it won 50.4% of 2,000 matches (95% CI 48.2 to 52.6) when it was
added, and its pool results moved within noise. The spot is rare, and most of the profile opponents
fold all but the top 6% of hands to a shove, against which shoving everything is the best play. The change matters
against opponents that call: there the old line loses the stack as an underdog, and this one does not.

## Short stacks first in, and calls that end the betting

Three changes made after `b3d84d7`, each from the bot's Season 17 matches.

**Opening with 10 to 20 big blinds.** With 20 big blinds or fewer `MicroAgent` only shoves or folds
first in, so the small blind folded 28% of its hands at 21 big blinds and 60% at 20. Over its 13
heads-up matches on the platform the bot folded 56% of its buttons with 12 to 25 big blinds, where
the season's eight leading bots folded 15%. With more than 10 big blinds `HeadsUpAgent` now shoves
the hands the push/fold tables shove and raises the rest of its opening range to two big blinds. It
folds 26 to 28% of hands from 10.5 to 20 big blinds; at 10 or fewer, and above 20, nothing changes.

**Calling a re-raise.** A call that leaves a third of the stack in the pot was meant to be a shove
or a fold, but the rule compared the call with the chips still behind. Against poker-ai-lab-v5,
which re-raised 35% of the opens it faced, the bot opened to 500 with 7,091, called a re-raise to
2,500 and folded the flop, then called 1,500 of 4,391 on its next button and folded the flop again.
The rule now counts the chips already in. The shove needs 50% equity against the re-raising range,
and less (40% at the least) against a seat that re-raises more often than the prior of 12%, because
more of those re-raises fold to it.

**A call that is all-in.** The extra equity asked for on the flop and turn, because more bets may
follow, was also asked for when the call put one of the two stacks all-in. That call is now made on
the price alone.

Measured against `b3d84d7` as in the sections above: big blinds per 100 hands over 150 sessions
(36,000 hands) per opponent on the same deals, with the standard error of the paired difference.

| Opponent | `b3d84d7` | This version, difference |
|---|---:|---:|
| minraiser | 28.2 | +2.4 ± 0.8 |
| barreler | 62.4 | +4.0 ± 1.0 |
| station | 351.5 | +12.1 ± 1.1 |
| regular | 92.2 | +4.0 ± 0.8 |
| sticky | 134.8 | +6.2 ± 1.0 |
| honest | 155.8 | +7.6 ± 0.8 |
| bully | 130.9 | +5.5 ± 1.1 |
| oracle | 184.2 | +7.7 ± 1.0 |
| blitz | 174.3 | +9.2 ± 2.6 |
| granite | 43.3 | +3.4 ± 0.4 |
| jammer | 64.8 | +0.8 ± 0.5 |
| sponge | 264.6 | +4.3 ± 0.9 |
| All twelve | 140.6 | +5.6 ± 0.5 |

Again the chips have not become matches. Head to head against `b3d84d7` it won 51.4% of 2,000
matches (95% CI 49.2 to 53.6), and against the pool 80.1% of 12,000 (95% CI 79.4 to 80.8) where
`b3d84d7` won 79.7%. The pool barely tests the two calling rules: its heaviest re-raiser re-raises
19% of opens, and two of the season's top eight re-raised about half of them. Taken one at a time
against eight opponents built from those leading bots' measured frequencies (one-off, not in this
repository), the opening change was worth +2.6 ± 1.0 big blinds per 100 hands, the re-raise rule
+0.6 ± 0.6 and the all-in call +0.4 ± 0.3.

Reproduce with the recipe above, taking `headsup.py` and `bot.py` from `b3d84d7` in place of
`d6afb2b`:

```bash
python arena.py --a bot.py --base /tmp/prev/bot_prev.py --pool --chips 150
python arena.py --a bot.py --b /tmp/prev/bot_prev.py --matches 2000
python arena.py --a bot.py --pool --matches 1000
```

## The big blind's price, raises that answer raises, and six seats

Seven changes made after `31a39a3`, from megaholdem2's 37 heads-up matches and 13 six-handed
tables up to the end of Season 18. `MicroAgent` is unchanged; they are in `HeadsUpAgent`, and the
last is also in the bot's feed of finished hands to the opponent model.

**The big blind above 20 big blinds.** `MicroAgent` re-raises its best 12% of hands and calls the
next 43% whatever the raise costs. megaholdem2 folded 52% of its big blinds to raises of 2.2 big
blinds or less (150 hands) and 46% to larger ones up to 2.7 (239 hands); a minimum raise asks for
25% equity. The re-raises are kept. Every other hand now calls when its equity against the share of
hands this opponent has opened, times 0.76 for playing out of position, covers the pot odds.
Against a seat that opens 70% of its buttons the rule folds 8% of hands to a minimum raise, 24% to
2.2 big blinds, 39% to 2.5 and 51% to 3; against a seat that opens 30% it folds 29% and 70% to the
first and third of those.

**Raises that answer raises.** Against MercuryRetrograde, nine-seven in the big blind of a limped
pot bet 124 on jack-seven-deuce, was raised, and raised three more times until both stacks were in
with 20% equity against king-jack. Its equity against the range it read was 76% after every raise.
Two defects made that reading:

- Hands that tie were judged together at the middle of their tie. After one raise the best hands
  left are often one large tie, which then stood below the line for "raises every time", so a second
  and a third raise scaled every hand by the same factor and changed nothing. A tie that crosses the
  line now counts for the part above it; the same holds for the hands dropped when the opponent
  calls a bet.
- A limp was read as hands ranked 70% to 82% and nothing else, so king-jack was not a hand the
  opponent could hold. A hand outside the range read from the preflop line now keeps a twentieth of
  the weight of a hand inside it, and a raise brings the strong ones back. The hands weaker than
  the range are also held to a twentieth of it between them: at a twentieth each they would be
  half of a range of the best 5% of hands.

On that hand the equity read is now 82% before the raise, 45% after one, 19% after two and 6% after
three: a call, then folds. Replayed over megaholdem2's 1,196 decisions in hands that reached a
showdown, the new version decides 18 of them differently.

Measured against `31a39a3` as in the sections above: big blinds per 100 hands over 240 sessions
(57,600 hands) per opponent on the same deals, with the standard error of the paired difference.

| Opponent | `31a39a3` | Big blind's price alone | Both changes |
|---|---:|---:|---:|
| minraiser | 28.3 | +2.7 ± 2.6 | +2.2 ± 2.5 |
| barreler | 65.8 | +5.0 ± 2.3 | +9.1 ± 2.6 |
| station | 361.1 | 0.0 | +5.4 ± 2.5 |
| regular | 92.0 | -1.9 ± 1.9 | +4.4 ± 2.4 |
| sticky | 135.9 | +13.8 ± 2.7 | +16.8 ± 2.9 |
| honest | 157.3 | +14.4 ± 2.0 | +16.6 ± 2.2 |
| bully | 127.5 | +8.5 ± 3.6 | +11.0 ± 3.6 |
| oracle | 186.6 | -0.5 ± 0.8 | +0.3 ± 2.4 |
| blitz | 184.9 | -5.5 ± 4.8 | -17.2 ± 6.2 |
| granite | 47.2 | -0.4 ± 0.5 | +1.2 ± 0.9 |
| jammer | 59.6 | -1.0 ± 1.0 | +0.1 ± 1.5 |
| sponge | 265.2 | 0.0 | +3.8 ± 1.4 |
| All twelve | 142.6 | +2.9 ± 0.7 | +4.5 ± 0.9 |

What this does and does not show. Head to head against `31a39a3` this version won 51.7% of 4,000
matches (95% CI 50.2 to 53.2) and lost 0.6 ± 0.9 big blinds per 100 hands over 600 sessions: no
edge that the two measures agree on. That is expected rather than reassuring. `31a39a3` opens to
2.5 big blinds, where the old and the new big blind fold about as often, and it does not raise a
raise without a strong hand, so it tests neither change. The gain is against seats that raise small
or limp, which the pool has and which megaholdem2 met: 150 of the 399 raises it faced above 20 big
blinds were of 2.2 big blinds or less.

The new reading loses to one kind of opponent. blitz raises two times in three whatever has gone
before, so its second and third raises say little about its hand, and against it this version
wins 17.2 ± 6.2 big blinds per 100 hands fewer than `31a39a3` did (168 where that won 185). The
reading takes a raise over a raise as strength until that seat's raises have been shown down, and
a session of 120 hands shows it few of them.

Two constants were tried either side of their value on 160 sessions. With the big blind's discount
at 0.70 the result was 1.8 ± 0.8 big blinds per 100 hands lower and at 0.82 it was 3.9 ± 0.9
higher. Opponents that bet on their equity against a random hand reward every extra call, so the
pool cannot set this number; 0.76 is the discount the agent already used out of position, and it
gives folding rates close to a solved game's. The weight of a hand outside the range was tried at
0.02 and at 0.10, before the weaker hands were held to a twentieth of the range: -0.2 ± 0.9 and
+0.9 ± 0.8. Holding them to it costs 0.8 ± 0.4 against the pool, 6.4 ± 3.5 of that against blitz.
It is kept because without it tens on a seven-high flop read 44% against a bet in a pot the
opponent raised twice before the flop, where the range itself gives 27%.

**Six seats.** Chipzen's six-handed sit-and-go pays the winner only and gives the bot no payout
structure, so `MicroAgent` plays it for chips. Four of its rules change there:

- *First in with 10 to 20 big blinds.* `MicroAgent` shoves what the shove-or-fold solution shoves
  and folds the rest: 86% of hands with three seats behind at 20 big blinds. megaholdem2 shoved
  ace-ten suited for 19.8 big blinds into aces and ace-four suited for 19.4 into queens. The seat's
  opening range now raises to two big blinds. From 10 to 15 big blinds the solved shoves are still
  shoved; above 15, with two or more seats still to act, they raise small as well.
- *A re-raise that is not all-in, with 20 big blinds or fewer.* `MicroAgent` takes the price of
  calling the re-raise and then shoves. It never opened small at that depth, so the rule was seldom
  reached; after a raise to two big blinds that is re-raised to four, it shoves every hand that
  opened. The shove now needs the equity a called shove pays for, 44% in that spot against the
  best tenth of hands: eights and better, ace-king, ace-queen and ace-jack suited. A hand without
  it calls when the call has its own price, with the discount for playing the hand out, and folds
  when it has not or when the call would put a third of the stack in the pot. In that spot the
  opening range shoves 23% and calls the rest against a re-raise to four big blinds, folds 27%
  against one to six, and against one to eight, which commits the stack, shoves 23% and folds 77%.
- *A shove over a raise and a re-raise.* Every shove that followed a raise was given the best tenth
  of hands, so ace-queen offsuit called a cold shove over its own open and a re-raise with the
  re-raiser still to act. That shove is now given the best 4%, and each seat that can still call
  adds two points to the equity needed. A shove that answers the agent's own re-raise is not such
  a shove and is called as before.
- *No raise on the river as a bluff.* The river strategy raised a bet with ace high about one time
  in eight in the spot where megaholdem2 put 6,860 in against a straight. When it picks a raise
  with less than half the equity, the decision is now made on the price.

Measured in a one-off benchmark (not in this repository): six seats, 10,000 chips, this format's
blind schedule, first place only, the same seat on the same seeds for both versions, 6,000 tables
per field.

| The other five seats | `31a39a3` wins | This version, difference in points |
|---|---:|---:|
| five copies of `31a39a3` | 16.7% | -1.1 ± 0.5 |
| two copies, granite, oracle, jammer | 25.4% | +0.2 ± 0.5 |
| one copy, blitz, sponge, oracle, jammer | 31.4% | +0.6 ± 0.3 |
| five seats that answer a small open as the platform's field did | 18.3% | +1.2 ± 0.4 |
| three such seats, granite, oracle | 24.0% | +1.7 ± 0.4 |

The result depends on how the table answers a small open. `31a39a3` re-shoves most hands over one
with 20 big blinds or fewer, and against five copies of it the small open costs about a point: the
other three changes alone were -0.2 ± 0.2 there. The platform's field does not answer that way. In
the 13 replays, a seat behind a small open at 10 to 20 big blinds folded 74% of the time, called
21% and re-raised or shoved 5% (112 answers), and the field itself opened small 69 times and shoved
18 at that depth. megaholdem2 was the exception: it re-shoved 6 of the 12 small opens it faced. In
the last two rows the other seats play this version but answer a small open at the field's
frequencies; there the small open alone is worth +1.4 ± 0.4 and +1.7 ± 0.4 points. A table of
seats that re-shove wide is the case where this change loses. Few seats in these fields re-raise
without shoving at that depth, so the rule for a re-raise rests on its test and its arithmetic
more than on this table.

megaholdem2's own re-shoves over small opens were left alone: 13 of them at 20 big blinds or fewer
won 9 pots uncontested and lost 0.3 big blinds in all.

**Two seats left at a larger table.** A busted seat keeps its chair, so the last two players of a
six-seat table still sit at six seats, and `HeadsUpAgent` played them by the rules for a full
table: no opponent model, no reading of bets, the big blind's fixed calling range. In the replays
of two final tables that got that far (84 hands) the small blind acted first before the flop in
every hand and the big blind first after it, as at a two-seat table. `last_two_view` now reads
such a table as two seats, numbered 0 and 1 in table order with the button on the seat that acts
first before the flop, and the bot feeds those hands to the opponent model. A third seat that has
chips, has folded or is all-in keeps the table a full one, and so does a payout structure. The
short open at two seats also looked for a small blind's bet of exactly the small blind; it now
accepts the ante on top, which microholdem's engine counts in the bet and Chipzen does not.

megaholdem2 has not played such a hand: its 13 tables stopped with three or four seats still
holding chips, or after it had busted, so none of its 855 six-handed hands had two seats left. The
change matters when a table is played to the end.

Measured in the arena with every message rewritten to seats 2 and 4 of six, stacks of 0 in the
other four and the dealer reported on a dead seat (a one-off wrapper, not in this repository), as
big blinds per 100 hands against the twelve pool opponents over 240 sessions:

| At that table | Against the pool | Against this version at a two-seat table |
|---|---:|---:|
| megaholdem2's code (`31a39a3`) | 67.5 | -79.6 ± 1.8 |
| this version without the change | 71.9 | -75.2 ± 1.8 |
| this version | 147.1 | 0.0 ± 0.0 |

The last row is exact, opponent by opponent: seated at six seats with two left, the bot plays
every one of 57,600 hands against each opponent as it does at a two-seat table. In freezeouts at
that table this version won 58.0% of 2,000 against megaholdem2's code (95% CI 55.8 to 60.1) and
59.5% (57.3 to 61.6) against itself without the change. Those freezeouts start with 100 big blinds
each; the end of a real table starts shorter and uneven, and the opponent model starts at its
priors on the first hand with two seats left.

Reproduce the first and last columns of the heads-up table with the recipe above, taking
`headsup.py` and `bot.py` from `31a39a3` in place of `d6afb2b`. The middle column came from a
one-off copy of this version with the big blind's rule and nothing else:

```bash
python arena.py --a bot.py --base /tmp/prev/bot_prev.py --pool --chips 240
python arena.py --a bot.py --b /tmp/prev/bot_prev.py --matches 4000
python arena.py --a bot.py --b /tmp/prev/bot_prev.py --chips 600
```

## Differences from microholdem's own engine

| Setting | microholdem default | On Chipzen |
|---|---|---|
| Decision time | 1 ms per action | 5 s per action (hosted); the agent uses up to 20,000 Monte Carlo samples or 20 ms |
| Payouts | ICM when a payout structure is given | Chip EV: matches carry no payout structure |
| Antes | Part of the preflop bet | Dead money, as the Chipzen protocol defines them |
| Table size | 2 to 10 seats | 2 to 6 seats |

## Check it locally

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ../.. chipzen-bot==0.7.0
python -m pytest -q test_bot.py
chipzen-sdk validate . --check-connectivity
```

`validate` runs the upload pipeline's checks plus a protocol exchange against an in-process mock
server. It does not measure strength; ratings come from matches on the platform.

## Option A: upload a Docker image (hosted play)

Needs a Docker engine. From the repository root:

```bash
docker build --platform=linux/amd64 -f integrations/chipzen/Dockerfile -t microholdem-chipzen:2 .
docker run --rm --platform=linux/amd64 --entrypoint id microholdem-chipzen:2   # must not print uid=0
docker image ls microholdem-chipzen:2                                           # image limit: 200 MB
docker save microholdem-chipzen:2 | gzip > integrations/chipzen/microholdem-chipzen-v2.tar.gz  # upload limit: 250 MB; git-ignored
```

Upload the tarball in the Chipzen developer UI. Review plays a short scripted match and activates the
bot when it passes. The platform runs images on linux/amd64 with a read-only filesystem, seccomp,
0.5 vCPU and 256 MB; microholdem writes nothing at runtime and starts in well under a second.

## Option B: remote play from your own machine

No Docker needed, but the machine must stay online while matches run.

1. Create a remote (external-API) bot on chipzen.ai and copy its bot id and its `cz_extbot_` token.
2. Create `chipzen.toml` in this folder. It is git-ignored; never commit the token.

   ```toml
   [external_api]
   token = "cz_extbot_..."
   bot_id = "<bot uuid>"
   ```

3. Run `chipzen run-external bot.py`.

## Notes

- An uploaded image cannot be replaced: uploading a new tarball creates a new bot, and a season
  entry stays with the bot that was registered.
- The first image passed the platform's review and played its matches there, so the C++ extension
  runs under the platform's seccomp profile.
