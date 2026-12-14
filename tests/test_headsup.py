from dataclasses import replace

import numpy as np
import pytest

from microholdem import _core
from microholdem.agent import MicroAgent
from microholdem.archetypes import make_archetype
from microholdem.cards import parse_cards
from microholdem.engine import ActionKind, Observation
from microholdem.headsup import HeadsUpAgent, OpponentModel, callable_view, last_two_view
from microholdem.simulate import run_duel

FOLD, CHECK, CALL, RAISE = (int(k) for k in (ActionKind.FOLD, ActionKind.CHECK, ActionKind.CALL, ActionKind.RAISE))


def obs(hole: str, **kw: object) -> Observation:
    """A heads-up observation for seat 0 at 50/100; override any field."""
    cards = parse_cards(hole)
    base: dict[str, object] = dict(
        seat=0,
        hole=(cards[0], cards[1]),
        board=(),
        street=0,
        pot=150,
        to_call=50,
        min_raise_to=200,
        max_raise_to=10_000,
        can_raise=True,
        stacks=(9_950, 9_900),
        bets=(50, 100),
        in_hand=(True, True),
        button=0,
        small_blind=50,
        big_blind=100,
        ante=0,
        n_in_hand=2,
        hand_number=1,
        history=(),
        payouts=(),
    )
    base.update(kw)
    return Observation(**base)  # type: ignore[arg-type]


# ----------------------------------------------------------------------------
# callable_view
# ----------------------------------------------------------------------------
def test_callable_view_caps_a_covering_shove() -> None:
    # Big blind with 3,656 behind faces a 15,894 shove: only 3,956 of it can be called.
    o = obs("5h 4h", seat=1, button=0, pot=16_194, to_call=3_656, stacks=(0, 3_656), bets=(15_894, 300), big_blind=300)
    view = callable_view(o)
    assert view.bets == (3_956, 300)
    assert view.pot == 16_194 - (15_894 - 3_956)
    assert view.to_call / (view.pot + view.to_call) == pytest.approx(3_656 / 7_912)


def test_callable_view_leaves_a_callable_bet_alone() -> None:
    o = obs("As Ks", pot=400, to_call=250, bets=(50, 300), stacks=(9_950, 9_700))
    assert callable_view(o) is o


# ----------------------------------------------------------------------------
# OpponentModel
# ----------------------------------------------------------------------------
def test_model_starts_at_its_priors() -> None:
    m = OpponentModel()
    for stat, (mean, _weight) in OpponentModel.PRIORS.items():
        assert m.rate(stat) == pytest.approx(mean)


def test_model_counts_small_blind_opens_and_limps() -> None:
    m = OpponentModel()
    for _ in range(30):  # villain (seat 1) is the button and opens every time
        m.observe_hand([(0, 1, RAISE, 250), (0, 0, FOLD, 0)], hero=0, button=1, big_blind=100, effective_stack=10_000)
    assert m.rate("sb_open") > 0.9
    assert m.rate("sb_limp") < 0.05
    assert m.hands == 30


def test_model_counts_replies_to_our_open() -> None:
    m = OpponentModel()
    for _ in range(20):  # we open, villain re-raises to 9 big blinds
        m.observe_hand([(0, 0, RAISE, 250), (0, 1, RAISE, 900), (0, 0, FOLD, 0)], 0, 0, 100, 10_000)
    assert m.rate("bb_3bet") > 0.6
    assert m.rate("bb_fold") < 0.15
    assert m.rate("bb_jam_deep") < 0.03  # a normal re-raise is not a shove
    for _ in range(20):  # ... and now shoves over our open
        m.observe_hand([(0, 0, RAISE, 250), (0, 1, RAISE, 10_000), (0, 0, FOLD, 0)], 0, 0, 100, 10_000)
    assert m.rate("bb_jam_deep") > 0.3  # 20 shoves in 40 replies, pulled towards a 3% prior


def test_model_counts_postflop_bets_and_folds() -> None:
    m = OpponentModel()
    pre = [(0, 0, RAISE, 250), (0, 1, CALL, 150)]
    for _ in range(20):  # villain leads the flop; we fold
        m.observe_hand([*pre, (1, 1, RAISE, 250), (1, 0, FOLD, 0)], 0, 0, 100, 10_000)
    assert m.rate("bet") > 0.85
    before = m.rate("fold_to_bet")
    for _ in range(20):  # villain checks, we bet, villain folds
        m.observe_hand([*pre, (1, 1, CHECK, 0), (1, 0, RAISE, 250), (1, 1, FOLD, 0)], 0, 0, 100, 10_000)
    assert m.rate("fold_to_bet") > max(0.8, before)
    assert m.rate("bet") == pytest.approx((0.5 * 5 + 20) / (5 + 40))


# ----------------------------------------------------------------------------
# HeadsUpAgent
# ----------------------------------------------------------------------------
def test_defers_to_the_parent_with_more_than_two_seats() -> None:
    kw: dict[str, object] = dict(
        stacks=(9_950, 9_900, 10_000), bets=(50, 100, 0), in_hand=(True, True, True), n_in_hand=3, button=2
    )
    for hole in ("As Ks", "7d 2c", "9h 9s"):
        a, b = HeadsUpAgent(seed=5, samples=64), MicroAgent(seed=5, samples=64)
        assert a.act(obs(hole, **kw)) == b.act(obs(hole, **kw))


def test_prices_a_covering_shove_on_the_chips_it_can_lose() -> None:
    # Season 16, the last hand against 6BP9: the deployed bot called this with five-four suited.
    shove: dict[str, object] = dict(
        seat=1, button=0, pot=16_194, to_call=3_656, stacks=(0, 3_656), bets=(15_894, 300), small_blind=150,
        big_blind=300, can_raise=False, min_raise_to=0, max_raise_to=0, history=((0, 0, RAISE, 15_894),),
    )  # fmt: skip
    agent = HeadsUpAgent(seed=1, samples=64)
    assert agent.act(obs("5h 4h", **shove)).kind == ActionKind.FOLD
    assert agent.act(obs("As Ad", **shove)).kind == ActionKind.CALL


def test_continues_against_a_reraise_when_the_price_is_there() -> None:
    reraised: dict[str, object] = dict(
        pot=1_150, to_call=650, stacks=(9_750, 9_100), bets=(250, 900), min_raise_to=1_550,
        history=((0, 0, RAISE, 250), (0, 1, RAISE, 900)),
    )  # fmt: skip
    agent = HeadsUpAgent(seed=1, samples=64)
    # 650 to call into 1,150: 36% pot odds, 39% equity needed in position against a top-10% range.
    assert agent.act(obs("As Ks", **reraised)).kind in (ActionKind.CALL, ActionKind.RAISE)
    assert agent.act(obs("Ad Qc", **reraised)).kind == ActionKind.CALL
    assert agent.act(obs("Ah Ts", **reraised)).kind == ActionKind.FOLD
    assert agent.act(obs("7d 2c", **reraised)).kind == ActionKind.FOLD


def test_calls_a_frequent_reraiser_wider() -> None:
    reraised: dict[str, object] = dict(
        pot=1_150, to_call=650, stacks=(9_750, 9_100), bets=(250, 900), min_raise_to=1_550,
        history=((0, 0, RAISE, 250), (0, 1, RAISE, 900)),
    )  # fmt: skip
    agent = HeadsUpAgent(seed=1, samples=64)
    assert agent.act(obs("Kd 9s", **reraised)).kind == ActionKind.FOLD
    for _ in range(40):
        agent.observe_hand([(0, 0, RAISE, 250), (0, 1, RAISE, 900), (0, 0, FOLD, 0)], 0, 0, 100, 10_000)
    assert agent.act(obs("Kd 9s", **reraised)).kind == ActionKind.CALL


def test_a_call_that_commits_the_stack_is_a_shove_or_a_fold() -> None:
    # megaholdem v poker-ai-lab-v5, hand 55: it opened to 500 with 7,091 at 100/200, called a re-raise to 2,500
    # and folded the flop. The 2,000 to call is under a third of the 6,591 behind; the 2,500 put in is over a
    # third of the stack the hand began with.
    reraised: dict[str, object] = dict(
        pot=3_000, to_call=2_000, stacks=(6_591, 4_591), bets=(500, 2_500), min_raise_to=4_500, max_raise_to=7_091,
        small_blind=100, big_blind=200, history=((0, 0, RAISE, 500), (0, 1, RAISE, 2_500)),
    )  # fmt: skip
    hands = ("As Ad", "9h 9s", "Ad Qc", "Ah 8s", "Kd Qc", "7h 7s", "5h 5s", "Qd Js", "Kd 9s", "Td 8s", "7d 2c")
    fresh, seen = HeadsUpAgent(seed=1, samples=64), HeadsUpAgent(seed=1, samples=64)
    for _ in range(11):  # as in that match: about every third open has been re-raised
        seen.observe_hand([(0, 0, RAISE, 500), (0, 1, RAISE, 2_500), (0, 0, FOLD, 0)], 0, 0, 200, 7_000)
        seen.observe_hand([(0, 0, RAISE, 500), (0, 1, FOLD, 0)], 0, 0, 200, 7_000)
    for agent in (fresh, seen):
        for hole in hands:
            action = agent.act(obs(hole, **reraised))
            assert action.kind != ActionKind.CALL
            assert action.kind == ActionKind.FOLD or action.amount == 7_091
    assert fresh.act(obs("9h 9s", **reraised)).kind == ActionKind.RAISE
    assert fresh.act(obs("Ad Qc", **reraised)).kind == ActionKind.FOLD
    # A seat that re-raises often folds more of those hands to a shove, so more hands shove against it.
    assert seen.act(obs("Ad Qc", **reraised)).kind == ActionKind.RAISE
    assert seen.act(obs("7d 2c", **reraised)).kind == ActionKind.FOLD


def short_open(hole: str, stack_bb: float, open_to: int = 645, big_blind: int = 300) -> Observation:
    """Big blind with ``stack_bb`` big blinds against a button open to ``open_to``; the button covers."""
    stack = int(stack_bb * big_blind)
    return obs(
        hole,
        seat=1,
        button=0,
        pot=open_to + big_blind,
        to_call=open_to - big_blind,
        min_raise_to=2 * open_to - big_blind,
        max_raise_to=stack,
        stacks=(20_000 - stack - open_to, stack - big_blind),
        bets=(open_to, big_blind),
        small_blind=big_blind // 2,
        big_blind=big_blind,
        history=((0, 0, RAISE, open_to),),
    )


def starting_hands() -> list[tuple[str, float]]:
    """One hand of each of the 169 classes with the share of the 1,326 starting hands it stands for."""
    ranks = "23456789TJQKA"
    hands: list[tuple[str, float]] = []
    for i, high in enumerate(ranks):
        for low in ranks[: i + 1]:
            if high == low:
                hands.append((f"{high}h {low}d", 6 / 1326))
            else:
                hands += [(f"{high}s {low}s", 4 / 1326), (f"{high}h {low}d", 12 / 1326)]
    return hands


def reply_mix(agent: HeadsUpAgent, stack_bb: float) -> dict[ActionKind, float]:
    """Share of the 1,326 starting hands the agent folds, calls and shoves in :func:`short_open`."""
    mix = dict.fromkeys((ActionKind.FOLD, ActionKind.CALL, ActionKind.RAISE), 0.0)
    for hole, share in starting_hands():
        mix[agent.act(short_open(hole, stack_bb)).kind] += share
    return mix


def test_a_short_stack_does_not_shove_every_hand_over_an_open() -> None:
    # Chatterbox v megaholdem, hands 71 and 79: nine-seven and eight-seven offsuit were shoved for
    # 19 and 17 big blinds over a 2.15x open, as the parent does with every hand at this depth.
    assert MicroAgent(seed=1, samples=64).act(short_open("9d 7c", 5_788 / 300)).kind == ActionKind.RAISE
    agent = HeadsUpAgent(seed=1, samples=64)
    assert agent.act(short_open("9d 7c", 5_788 / 300)).kind != ActionKind.RAISE
    assert agent.act(short_open("7h 8c", 5_215 / 300)).kind != ActionKind.RAISE
    assert agent.act(short_open("7d 2c", 19)).kind == ActionKind.FOLD
    for hole in ("As Ad", "Ah Kd", "8s 8d"):
        shove = agent.act(short_open(hole, 19))
        assert shove.kind == ActionKind.RAISE and shove.amount == 19 * 300


@pytest.mark.parametrize("stack_bb", [8, 12, 16, 20])
def test_short_reply_shoves_a_minority_of_hands_and_more_of_them_when_shorter(stack_bb: int) -> None:
    agent = HeadsUpAgent(seed=1, samples=64)
    mix = reply_mix(agent, stack_bb)
    assert 0.25 <= mix[ActionKind.RAISE] <= 0.55
    assert mix[ActionKind.FOLD] >= 0.10
    assert mix[ActionKind.RAISE] >= reply_mix(agent, 20)[ActionKind.RAISE] - 1e-9


def test_fold_to_shove_follows_the_price_and_then_the_opponent() -> None:
    agent = HeadsUpAgent(seed=1, samples=64)
    lo, hi = agent._villain_slice(short_open("9d 7c", 19).history, 1, 0)
    by_depth = [agent._fold_to_shove(short_open("9d 7c", n), lo, hi) for n in (6, 8, 12, 16, 20)]
    assert by_depth == sorted(by_depth)  # the better the raiser's price, the less it folds
    assert by_depth[0] == 0.0  # an open that is a third of the stack is never folded
    assert 0.45 <= by_depth[-1] <= 0.70

    def answers(kind: int) -> HeadsUpAgent:
        seen = HeadsUpAgent(seed=1, samples=64)
        reply = (0, 0, kind, 5_055 if kind == CALL else 0)
        for _ in range(12):
            seen.observe_hand([(0, 0, RAISE, 645), (0, 1, RAISE, 5_700), reply], 1, 0, 300, 5_700)
        return seen

    caller, folder = answers(CALL), answers(FOLD)
    assert caller.model.rate("fold_to_jam") < 0.2 < 0.8 < folder.model.rate("fold_to_jam")
    # Against a seat that folds its opens, any two cards are a shove; against one that calls, they are not.
    assert folder.act(short_open("7d 2c", 19)).kind == ActionKind.RAISE
    assert caller.act(short_open("9d 7c", 19)).kind != ActionKind.RAISE
    assert reply_mix(caller, 19)[ActionKind.RAISE] < 0.5


def test_a_small_reraise_is_not_counted_as_a_shove() -> None:
    m = OpponentModel()
    m.observe_hand([(0, 1, RAISE, 250), (0, 0, RAISE, 900), (0, 1, FOLD, 0)], 0, 1, 100, 10_000)
    assert m.seen["fold_to_3bet"] == 1 and m.seen["fold_to_jam"] == 0


def test_short_reply_leaves_other_spots_to_the_parent() -> None:
    assert HeadsUpAgent._is_short_reply(short_open("9d 7c", 20))
    assert not HeadsUpAgent._is_short_reply(short_open("9d 7c", 21))  # above the push-or-fold depth
    assert not HeadsUpAgent._is_short_reply(replace(short_open("9d 7c", 19), stacks=(0, 5_400)))  # the button is all-in
    assert not HeadsUpAgent._is_short_reply(obs("9d 7c", stacks=(1_950, 1_900)))  # small blind, nobody has raised


def small_blind(hole: str, stack_bb: float) -> Observation:
    """Small blind, first to act, with both stacks ``stack_bb`` big blinds deep at 50/100."""
    total = int(stack_bb * 100)
    return obs(hole, stacks=(total - 50, total - 100), max_raise_to=total)


def open_mix(agent: MicroAgent, stack_bb: float) -> dict[str, float]:
    """Share of the 1,326 starting hands folded, raised and shoved in :func:`small_blind`."""
    mix = {"fold": 0.0, "raise": 0.0, "shove": 0.0}
    for hole, share in starting_hands():
        o = small_blind(hole, stack_bb)
        action = agent.act(o)
        assert action.kind in (ActionKind.FOLD, ActionKind.RAISE)  # the agent does not limp
        shoved = action.amount == o.max_raise_to
        mix["fold" if action.kind == ActionKind.FOLD else "shove" if shoved else "raise"] += share
    return mix


def test_a_short_stack_opens_small_instead_of_folding() -> None:
    # Season 17: megaholdem folded 56% of its buttons with 12 to 25 big blinds; the top eight folded 15%.
    parent, agent = MicroAgent(seed=1, samples=64), HeadsUpAgent(seed=1, samples=64)
    assert parent.act(small_blind("Qs 2s", 15)).kind == ActionKind.FOLD  # not a shove, so the parent folds it
    small = agent.act(small_blind("Qs 2s", 15))
    assert small.kind == ActionKind.RAISE and small.amount == 200
    assert agent.act(small_blind("As Ad", 15)).amount == 200  # the best hands want a call
    assert agent.act(small_blind("Ah 5d", 15)).amount == 1_500  # a hand the solved game shoves is still shoved
    assert agent.act(small_blind("7d 2c", 15)).kind == ActionKind.FOLD  # outside the opening range


@pytest.mark.parametrize("stack_bb", [11, 15, 20])
def test_short_open_plays_as_many_hands_as_a_deep_one(stack_bb: int) -> None:
    mix = open_mix(HeadsUpAgent(seed=1, samples=64), stack_bb)
    assert mix["fold"] <= 0.30 < 0.40 <= open_mix(MicroAgent(seed=1, samples=64), stack_bb)["fold"]
    assert mix["raise"] >= 0.25 and mix["shove"] >= 0.25


@pytest.mark.parametrize("stack_bb", [8, 10, 21, 40])
def test_short_open_leaves_other_depths_to_the_parent(stack_bb: int) -> None:
    assert not HeadsUpAgent._is_short_open(small_blind("9d 7c", stack_bb))
    assert open_mix(HeadsUpAgent(seed=1, samples=64), stack_bb) == open_mix(MicroAgent(seed=1, samples=64), stack_bb)


def test_short_open_is_only_the_first_raise_from_the_small_blind() -> None:
    assert HeadsUpAgent._is_short_open(small_blind("9d 7c", 20))
    assert HeadsUpAgent._is_short_open(small_blind("9d 7c", 10.5))
    assert not HeadsUpAgent._is_short_open(short_open("9d 7c", 15))  # the button has raised: a reply, not an open
    limped = obs("9d 7c", seat=1, to_call=0, pot=200, bets=(100, 100), stacks=(1_400, 1_400))
    limped = replace(limped, history=((0, 0, CALL, 50),))
    assert not HeadsUpAgent._is_short_open(limped)  # the big blind's option after a limp


def flop(history: tuple[tuple[int, int, int, int], ...], street: int = 1, hole: str = "Ah 8s") -> Observation:
    """We opened the button and were called; ``history`` is the postflop action so far."""
    pre = ((0, 0, RAISE, 250), (0, 1, CALL, 150))
    board = tuple(parse_cards("Kh 8d 3c 2s Jc")[: 2 + street])
    return obs(hole, street=street, board=board, pot=500, to_call=0, bets=(0, 0), stacks=(9_750, 9_750),
               min_raise_to=100, history=(*pre, *history))  # fmt: skip


def equity_against_reading(agent: HeadsUpAgent, o: Observation) -> float:
    """Our equity against the opponent's range as the agent reads it."""
    read = agent._reading(o.history, o.seat, o.button, o.hole, o.board)
    live = read.weights > 0.0
    villain = _core.CompiledRange(agent._hands[read.hands[live]], read.weights[live])
    return float(_core.equity_vs_compiled(list(o.hole), list(o.board), [villain], 20_000, 7))


def test_reading_starts_from_the_preflop_range_less_the_cards_in_view() -> None:
    agent = HeadsUpAgent(seed=1, samples=64)
    o = flop(())
    read = agent._reading(o.history, o.seat, o.button, o.hole, o.board)
    seen = {*o.hole, *o.board}
    assert all(not seen & {int(a), int(b)} for a, b in agent._hands[read.hands])
    assert (read.weights > 0.0).all() and read.marks == []
    lo, hi = agent._villain_slice(o.history, o.seat, o.button)
    inside = agent._slice(lo, hi)[1][agent._hand_class[read.hands]] > 0.0
    assert inside.any() and not inside.all()
    # A hand outside the range it was given stays possible.
    assert max(read.weights[inside].tolist()) == 1.0
    assert (read.weights[~inside] > 0.0).all() and (read.weights[~inside] <= 0.05).all()


def test_hands_outside_the_range_keep_a_small_weight() -> None:
    # At one weight per hand, the hands outside a range of 5% of hands were half of it: tens on
    # seven-four-deuce read 44% against a flop bet in a pot the opponent had raised twice before the flop.
    agent = HeadsUpAgent(seed=1, samples=64)
    hole, board = parse_cards("Th Td"), parse_cards("7c 4s 2d")
    rank = agent.tb.rank_hu[agent._hand_class]
    for lo, hi in ((0.0, 0.05), (0.0, 0.10), (0.0, 0.70), (0.70, 0.80), (0.10, 0.60)):
        agent._villain_slice = lambda *_a, lo=lo, hi=hi: (lo, hi)  # type: ignore[method-assign]
        read = agent._reading((), 0, 1, (hole[0], hole[1]), board)
        inside = agent._slice(lo, hi)[1][agent._hand_class[read.hands]] > 0.0
        weaker = ~inside & (rank[read.hands] > hi)
        stronger = ~inside & (rank[read.hands] < lo)
        # A hand outside the range keeps a twentieth of the weight of a hand inside it, and the hands
        # weaker than the range are held to a twentieth of the range between them.
        assert 0.0 < read.weights[weaker].sum() < 0.06 * read.weights[inside].sum()
        assert (read.weights[weaker] <= 0.05).all()
        assert (read.weights[weaker] == 0.05).all() == (hi - lo >= 1.0 - hi)
        # A hand stronger than the range limped or called where it would be expected to raise.
        assert stronger.any() == (lo > 0.0)
        assert (read.weights[stronger] == 0.05).all()


def test_each_bet_makes_the_range_stronger() -> None:
    agent = HeadsUpAgent(seed=1, samples=64)
    unbet = equity_against_reading(agent, flop(()))
    one = equity_against_reading(agent, flop(((1, 1, RAISE, 250),)))
    turn = flop(((1, 1, RAISE, 250), (1, 0, CALL, 250)), street=2)
    two = equity_against_reading(agent, flop(((1, 1, RAISE, 250), (1, 0, CALL, 250), (2, 1, RAISE, 600)), street=2))
    assert two < one < unbet
    assert two < equity_against_reading(agent, turn)
    nuts = flop(((1, 1, RAISE, 250),), hole="Ks Kd")
    assert equity_against_reading(agent, nuts) > 0.9  # top set stays ahead of a betting range


def test_reading_takes_a_frequent_bettor_as_weaker() -> None:
    bet = flop(((1, 1, RAISE, 250),))
    pre = [(0, 0, RAISE, 250), (0, 1, CALL, 150)]
    maniac, rock = HeadsUpAgent(seed=1, samples=64), HeadsUpAgent(seed=1, samples=64)
    for _ in range(40):
        maniac.observe_hand([*pre, (1, 1, RAISE, 250), (1, 0, FOLD, 0)], 0, 0, 100, 10_000)
        rock.observe_hand([*pre, (1, 1, CHECK, 0), (1, 0, CHECK, 0)], 0, 0, 100, 10_000)
    assert equity_against_reading(maniac, bet) > equity_against_reading(rock, bet) + 0.15


def test_a_check_and_a_call_move_the_reading_the_right_way() -> None:
    agent = HeadsUpAgent(seed=1, samples=64)
    unbet = equity_against_reading(agent, flop(()))
    checked = equity_against_reading(agent, flop(((1, 1, CHECK, 0),)))
    assert checked > unbet  # a check takes strong hands out of the range
    line = ((1, 1, CHECK, 0), (1, 0, RAISE, 250), (1, 1, CALL, 250))
    assert equity_against_reading(agent, flop(line, street=2)) < checked  # the weakest hands folded


def test_a_draw_keeps_its_chance_to_improve_against_a_bet() -> None:
    # Seven-high beats almost nothing a rare bettor bets; with a flush draw it still wins a third of the time.
    agent = HeadsUpAgent(seed=1, samples=64)
    pre = [(0, 0, RAISE, 250), (0, 1, CALL, 150)]
    for _ in range(30):
        agent.observe_hand([*pre, (1, 1, CHECK, 0), (1, 0, CHECK, 0)], 0, 0, 100, 10_000)
    board = tuple(parse_cards("Kh 9h 3c"))
    draw = replace(flop(((1, 1, RAISE, 500),), hole="7h 6h"), board=board, to_call=500)
    air = replace(flop(((1, 1, RAISE, 500),), hole="7s 6d"), board=board, to_call=500)  # the same ranks, no draw
    assert equity_against_reading(agent, air) < 0.15
    assert equity_against_reading(agent, draw) > 0.30


def test_content_starts_as_assumed_and_follows_what_is_shown() -> None:
    m = OpponentModel()
    assumed = [0.05, 0.05, 0.05, 0.15, 0.70]
    assert m.content("bet", assumed) == pytest.approx([1.0] * 5)
    for _ in range(18):
        m.observe_shown("bet", 0.1)
    factor = m.content("bet", assumed)
    assert factor[0] > 5.0 and factor[4] < 0.5
    assert sum(f * a for f, a in zip(factor, assumed, strict=True)) == pytest.approx(1.0)  # still shares of its bets
    assert m.content("raise", assumed) == pytest.approx([1.0] * 5)


def test_shown_bluffs_weaken_a_bet_and_shown_strong_hands_strengthen_it() -> None:
    bet = flop(((1, 1, RAISE, 250),))
    fresh, bluffer, honest = (HeadsUpAgent(seed=1, samples=64) for _ in range(3))
    for _ in range(12):
        bluffer.model.observe_shown("bet", 0.15)
        honest.model.observe_shown("bet", 0.95)
    assert equity_against_reading(bluffer, bet) > equity_against_reading(fresh, bet) + 0.10
    assert equity_against_reading(honest, bet) < equity_against_reading(fresh, bet)


def test_a_showdown_counts_each_bet_by_the_strength_of_the_hand_that_made_it() -> None:
    pre = [(0, 0, RAISE, 250), (0, 1, CALL, 150)]
    bets = [(1, 1, RAISE, 250), (1, 0, CALL, 250), (2, 1, RAISE, 600), (2, 0, CALL, 600)]
    line = [*pre, *bets, (3, 1, CHECK, 0), (3, 0, CHECK, 0)]
    hole, board = parse_cards("Ah 8s"), parse_cards("Kh 8d 3c 2s Jc")
    agent = HeadsUpAgent(seed=1, samples=64)
    agent.observe_hand(line, 0, 0, 100, 10_000, hole, board, parse_cards("3s 3d"))  # bet a set twice
    assert agent.model.shown["bet"] == [0.0, 0.0, 0.0, 0.0, 2.0]
    agent.observe_hand(line, 0, 0, 100, 10_000, hole, board, parse_cards("7c 5c"))  # bet seven-high twice
    assert agent.model.shown["bet"][0] == 2.0
    agent.observe_hand(line, 0, 0, 100, 10_000)  # no cards shown: frequencies only
    assert sum(agent.model.shown["bet"]) == 4.0 and agent.model.hands == 3


def test_a_call_that_ends_the_betting_needs_only_the_price(monkeypatch: pytest.MonkeyPatch) -> None:
    # megaholdem v poker-ai-lab-v5, hand 55: a flop shove for the rest of its stack was folded with hands
    # that had the price, because the margin for bets still to come was added to a call nothing can follow.
    agent = HeadsUpAgent(seed=1, samples=64)
    bet = flop(((1, 1, RAISE, 2_000),))  # the big blind bets 2,000 into 500: 44% needed
    shove = replace(bet, pot=2_500, to_call=2_000, bets=(0, 2_000), stacks=(9_750, 0), can_raise=False,
                    min_raise_to=0, max_raise_to=0)  # fmt: skip
    behind = replace(bet, pot=2_500, to_call=2_000, bets=(0, 2_000), stacks=(9_750, 3_000), min_raise_to=4_000)
    # ... and a bet of 3,000 that covers our 1,500: 1,500 to win 2,000, 43% needed
    covered = replace(bet, pot=3_500, to_call=1_500, bets=(0, 3_000), stacks=(1_500, 4_000), can_raise=False,
                      min_raise_to=0, max_raise_to=0)  # fmt: skip

    monkeypatch.setattr(agent, "_equity", lambda *_a, **_k: 0.46)
    assert agent.act(shove).kind == ActionKind.CALL
    assert agent.act(covered).kind == ActionKind.CALL
    assert agent.act(behind).kind == ActionKind.FOLD  # more bets can follow: the flop margin still applies
    monkeypatch.setattr(agent, "_equity", lambda *_a, **_k: 0.42)
    assert agent.act(shove).kind == ActionKind.FOLD
    assert agent.act(covered).kind == ActionKind.FOLD


@pytest.mark.parametrize("opponent", ["oracle", "blitz", "sponge", "jammer"])
def test_plays_legal_actions_through_the_engine(opponent: str) -> None:
    agent = HeadsUpAgent(seed=4, samples=64)
    for stack in (10_000, 1_500):
        res = run_duel(agent, make_archetype(opponent, 9), 300, seed=11, stack=stack, time_limit_ns=10**12)
        assert res.stats[0].errors == 0 and res.stats[0].illegal == 0


def test_new_opponent_resets_the_model() -> None:
    agent = HeadsUpAgent(seed=1, samples=64)
    agent.observe_hand([(0, 1, RAISE, 250), (0, 0, FOLD, 0)], 0, 1, 100, 10_000)
    assert agent.model.hands == 1
    agent.new_opponent()
    assert agent.model.hands == 0


# ----------------------------------------------------------------------------
# Season 18: the big blind's reply to a raise above 20 big blinds
# ----------------------------------------------------------------------------
def deep_open(hole: str, open_to: int = 200, stack: int = 10_000) -> Observation:
    """Big blind at 50/100 with ``stack`` chips against a button open to ``open_to``."""
    return obs(
        hole,
        seat=1,
        button=0,
        pot=open_to + 100,
        to_call=open_to - 100,
        min_raise_to=2 * open_to - 100,
        max_raise_to=stack,
        stacks=(stack - open_to, stack - 100),
        bets=(open_to, 100),
        history=((0, 0, RAISE, open_to),),
    )


def defend_mix(agent: MicroAgent, open_to: int, stack: int = 10_000) -> dict[ActionKind, float]:
    """Share of the 1,326 starting hands folded, called and re-raised in :func:`deep_open`."""
    mix = dict.fromkeys((ActionKind.FOLD, ActionKind.CALL, ActionKind.RAISE), 0.0)
    for hole, share in starting_hands():
        mix[agent.act(deep_open(hole, open_to, stack)).kind] += share
    return mix


def test_the_big_blind_defends_a_small_raise_by_its_price() -> None:
    # Season 18: megaholdem2 folded 51% of its big blinds to raises of 2.2 big blinds or less above 20 big
    # blinds deep (143 hands), the same share it folds to any size. A minimum raise asks for 25% equity.
    parent, agent = MicroAgent(seed=1, samples=64), HeadsUpAgent(seed=1, samples=64)
    assert defend_mix(parent, 200)[ActionKind.FOLD] > 0.40  # the parent folds 45% of hands to any size
    by_size = [defend_mix(agent, open_to)[ActionKind.FOLD] for open_to in (200, 220, 250, 300, 400)]
    assert by_size == sorted(by_size)  # the worse the price, the more it folds
    assert by_size[0] <= 0.15
    assert 0.30 <= by_size[2] <= 0.45
    assert by_size[4] >= 0.55
    assert agent.act(deep_open("Td 6c", 200)).kind == ActionKind.CALL
    assert agent.act(deep_open("7d 2c", 200)).kind == ActionKind.FOLD
    assert agent.act(deep_open("Td 6c", 400)).kind == ActionKind.FOLD
    # The best hands still re-raise, as the parent has them do.
    assert agent.act(deep_open("As Ad", 200)) == parent.act(deep_open("As Ad", 200))
    assert defend_mix(agent, 200)[ActionKind.RAISE] == pytest.approx(defend_mix(parent, 200)[ActionKind.RAISE])


def test_the_big_blind_folds_more_to_a_seat_that_seldom_raises() -> None:
    agent, tight = HeadsUpAgent(seed=1, samples=64), HeadsUpAgent(seed=1, samples=64)
    for i in range(40):  # the button limps four hands in five and raises the fifth
        first = (0, 0, RAISE, 250) if i % 5 == 0 else (0, 0, CALL, 50)
        tight.observe_hand([first, (0, 1, FOLD if i % 5 == 0 else CHECK, 0)], 1, 0, 100, 10_000)
    assert tight.model.rate("sb_open") < 0.35
    assert defend_mix(tight, 250)[ActionKind.FOLD] > defend_mix(agent, 250)[ActionKind.FOLD] + 0.15
    assert agent.act(deep_open("Jd 8c", 250)).kind == ActionKind.CALL
    assert tight.act(deep_open("Jd 8c", 250)).kind == ActionKind.FOLD


def test_deep_reply_leaves_other_spots_to_the_rules_they_had() -> None:
    assert HeadsUpAgent._is_deep_reply(deep_open("9d 7c", 250))
    assert not HeadsUpAgent._is_deep_reply(short_open("9d 7c", 20))  # the short-stack reply
    assert not HeadsUpAgent._is_deep_reply(obs("9d 7c"))  # small blind, first in
    shove = replace(deep_open("9d 7c", 10_000), stacks=(0, 9_900), to_call=9_900)
    assert not HeadsUpAgent._is_deep_reply(shove)
    limp_raise = replace(deep_open("9d 7c", 400), history=((0, 0, CALL, 50), (0, 1, RAISE, 300), (0, 0, RAISE, 900)))
    assert not HeadsUpAgent._is_deep_reply(limp_raise)  # our raise was re-raised
    # A raise large enough to count as a shove is left to the parent, which re-raises its best hands or folds.
    big = deep_open("Td 6c", 1_600)
    assert not HeadsUpAgent._is_deep_reply(big)
    assert HeadsUpAgent(seed=1, samples=64).act(big) == MicroAgent(seed=1, samples=64).act(big)


# ----------------------------------------------------------------------------
# Season 18: raises that answer raises
# ----------------------------------------------------------------------------
MERCURY = ((0, 0, CALL, 50), (0, 1, CHECK, 0), (1, 1, RAISE, 124), (1, 0, RAISE, 334))


def limped_flop(hole: str, history: tuple[tuple[int, int, int, int], ...], **kw: object) -> Observation:
    """Big blind on a jack-seven-deuce flop after the button limped; ``history`` is the whole hand so far."""
    board = tuple(parse_cards("Jd 2s 7h"))
    return obs(hole, seat=1, button=0, street=1, board=board, history=history, **kw)


def test_tied_hands_do_not_stop_a_second_raise_from_narrowing_the_range() -> None:
    # After one raise the best hands left often tie; they stood below the line for "always raises" as a
    # group, so a second and a third raise scaled every hand alike and changed nothing.
    agent = HeadsUpAgent(seed=1, samples=64)
    lines = [MERCURY, (*MERCURY, (1, 1, RAISE, 901), (1, 0, RAISE, 1_499))]
    lines.append((*lines[1], (1, 1, RAISE, 4_047), (1, 0, RAISE, 6_595)))
    equity = [equity_against_reading(agent, limped_flop("9h 7s", line)) for line in lines]
    assert equity[0] > equity[1] + 0.05 and equity[1] > equity[2] + 0.05
    share = []  # of the range held by its best tenth, as it stood before any raise
    for line in lines:
        read = agent._reading(line, 1, 0, parse_cards("9h 7s"), parse_cards("Jd 2s 7h"))
        cards = np.asarray([[*agent._hands[row], *parse_cards("Jd 2s 7h")] for row in read.hands], dtype=np.int32)
        strength = _core.evaluate_batch(cards)
        best = strength >= np.sort(strength)[-len(strength) // 10]
        share.append(float(read.weights[best].sum() / read.weights.sum()))
    assert share[0] < share[1] < share[2]


def test_a_limp_can_hide_a_strong_hand() -> None:
    # MercuryRetrograde limped king-jack. The limp was read as hands ranked 70% to 82% and nothing else,
    # so no jack better than jack-four was possible and no number of raises could put one there.
    agent = HeadsUpAgent(seed=1, samples=64)
    hole, board = parse_cards("9h 7s"), parse_cards("Jd 2s 7h")
    read = agent._reading(MERCURY[:2], 1, 0, hole, board)
    weight = dict(zip((tuple(sorted(agent._hands[row])) for row in read.hands), read.weights, strict=True))
    king_jack = weight[tuple(sorted(parse_cards("Kh Js")))]
    limp = max(weight.values())
    assert 0.0 < king_jack < 0.25 * limp
    raised = agent._reading(MERCURY, 1, 0, hole, board)
    after = dict(zip((tuple(sorted(agent._hands[row])) for row in raised.hands), raised.weights, strict=True))
    assert after[tuple(sorted(parse_cards("Kh Js")))] / max(after.values()) > king_jack / limp


def test_middle_pair_does_not_answer_a_raise_with_a_raise() -> None:
    # megaholdem2 v MercuryRetrograde, 10 December, hand 1: nine-seven in the big blind of a limped pot led
    # 124 on jack-seven-deuce, was raised to 334, and raised three more times until 10,000 chips were in with
    # 20% equity against king-jack. Its equity against the range it read was 76% after every raise.
    twice = (*MERCURY, (1, 1, RAISE, 901), (1, 0, RAISE, 1_499))
    thrice = (*twice, (1, 1, RAISE, 4_047), (1, 0, RAISE, 6_595))
    first = limped_flop("9h 7s", MERCURY, pot=658, to_call=210, stacks=(9_566, 9_776), bets=(334, 124),
                        min_raise_to=544, max_raise_to=9_900)  # fmt: skip
    second = limped_flop("9h 7s", twice, pot=2_600, to_call=598, stacks=(8_401, 8_999), bets=(1_499, 901),
                         min_raise_to=2_097, max_raise_to=9_900)  # fmt: skip
    third = limped_flop("9h 7s", thrice, pot=10_842, to_call=2_548, stacks=(3_305, 5_853), bets=(6_595, 4_047),
                        min_raise_to=9_143, max_raise_to=9_900)  # fmt: skip
    sevens = parse_cards("7c 7d")
    for seed in range(8):
        agent = HeadsUpAgent(seed=seed, samples=2_000)
        assert agent.act(first).kind == ActionKind.CALL
        assert agent.act(second).kind != ActionKind.RAISE
        assert agent.act(third).kind == ActionKind.FOLD
        # A set of sevens is still raised, and raised again.
        assert agent.act(replace(first, hole=(sevens[0], sevens[1]))).kind == ActionKind.RAISE
        assert agent.act(replace(second, hole=(sevens[0], sevens[1]))).kind == ActionKind.RAISE


# ----------------------------------------------------------------------------
# the last two seats of a larger table
# ----------------------------------------------------------------------------
def seated(o: Observation, seats: tuple[int, int] = (2, 4), n: int = 6, button: int = 0) -> Observation:
    """``o``, a two-seat observation, as it reads at a table of ``n`` seats where every other seat has busted."""

    def spread(values: tuple[object, ...], empty: object) -> tuple[object, ...]:
        out = [empty] * n
        for k, seat in enumerate(seats):
            out[seat] = values[k]
        return tuple(out)

    return replace(
        o,
        seat=seats[o.seat],
        stacks=spread(o.stacks, 0),  # type: ignore[arg-type]
        bets=spread(o.bets, 0),  # type: ignore[arg-type]
        in_hand=spread(o.in_hand, False),  # type: ignore[arg-type]
        button=button,
        history=tuple((st, seats[seat], kind, amount) for st, seat, kind, amount in o.history),
    )


def mirrored(o: Observation) -> Observation:
    """A two-seat observation with the two seats' numbers exchanged: the same hand from the same player."""
    return replace(
        o,
        seat=1 - o.seat,
        stacks=o.stacks[::-1],
        bets=o.bets[::-1],
        in_hand=o.in_hand[::-1],
        button=1 - o.button,
        history=tuple((st, 1 - seat, kind, amount) for st, seat, kind, amount in o.history),
    )


def last_two_spots() -> list[Observation]:
    first = limped_flop("9h 7s", MERCURY, pot=658, to_call=210, stacks=(9_566, 9_776), bets=(334, 124),
                        min_raise_to=544, max_raise_to=9_900)  # fmt: skip
    return [
        small_blind("Kd 7c", 15),
        small_blind("9d 6c", 40),
        deep_open("Td 4c"),
        deep_open("9d 6d"),
        short_open("Qd Tc", 15),
        short_open("Kd 4d", 12),
        flop(()),
        flop(((1, 1, CHECK, 0),)),
        flop(((1, 1, RAISE, 250), (1, 0, CALL, 250), (2, 1, RAISE, 600)), street=2),
        first,
    ]


def test_two_seats_left_at_a_larger_table_read_as_a_heads_up_table() -> None:
    # A busted seat keeps its chair on Chipzen, so the last two players of a six-seat table still sit at six
    # seats. The small blind acts first before the flop there and last after it, as at a two-seat table.
    for o in last_two_spots():
        assert last_two_view(o) is None  # already two seats
        for seats, button in (((2, 4), 0), ((0, 5), 5), ((1, 2), 3), ((3, 4), 4)):
            assert last_two_view(seated(o, seats, button=button)) == o
        assert last_two_view(seated(o, n=3, seats=(0, 2), button=1)) == o
        # The small blind in the higher seat: the two keep their table order, so the button is seat 1.
        for seats, button in (((4, 2), 2), ((5, 0), 3), ((3, 1), 1)):
            view = last_two_view(seated(o, seats, button=button))
            assert view == mirrored(o) and view is not None and view.button == 1
    o = deep_open("Td 4c")
    # A third seat that still has chips, in the hand or folded, is a third player.
    folded = seated(o)
    folded = replace(folded, stacks=(0, 3_000, *folded.stacks[2:]), history=((0, 1, 0, 0), *folded.history))
    assert last_two_view(folded) is None
    live = replace(folded, in_hand=(False, True, *folded.in_hand[2:]), n_in_hand=3, history=folded.history[1:])
    assert last_two_view(live) is None
    # A third seat that is all-in is still in the hand.
    allin = replace(live, stacks=(0, 0, *live.stacks[2:]), bets=(0, 100, *live.bets[2:]))
    assert last_two_view(allin) is None


def test_the_last_two_seats_are_played_by_the_heads_up_rules() -> None:
    changed = 0
    for o in last_two_spots():
        for seed in range(3):
            two, six = HeadsUpAgent(seed=seed, samples=400), HeadsUpAgent(seed=seed, samples=400)
            action = two.act(o)
            assert six.act(seated(o)) == action
            assert six.decisions == two.decisions == 1
            # ... whichever of the two seats has the small blind.
            assert HeadsUpAgent(seed=seed, samples=400).act(seated(o, seats=(4, 2))) == action
            changed += MicroAgent(seed=seed, samples=400).act(seated(o)) != action
    assert changed >= 6  # the parent folds the two big blinds and plays the flop without a reading
    # What the model has learned about the opponent is used there too.
    for seed in range(3):
        two, six = HeadsUpAgent(seed=seed, samples=64), HeadsUpAgent(seed=seed, samples=64)
        for agent in (two, six):
            for _ in range(30):  # an opponent that never raises its button
                agent.observe_hand(((0, 0, CALL, 50), (0, 1, CHECK, 0)), 1, 0, 100, 10_000)
        mix = [defend_mix(agent, 250) for agent in (two, HeadsUpAgent(seed=seed, samples=64))]
        assert mix[0][ActionKind.FOLD] > mix[1][ActionKind.FOLD] + 0.1
        for hole, _weight in starting_hands()[::9]:
            assert six.act(seated(deep_open(hole, 250))) == two.act(deep_open(hole, 250))


def test_a_short_stack_opens_small_when_the_ante_is_counted_in_its_bet() -> None:
    # microholdem's engine puts the ante in the street bet, so the small blind's bet is 60 at 50/100 with an
    # ante of 10. The short open looked for a bet of exactly the small blind and folded these hands.
    plain = small_blind("Qs 2s", 15)
    ante = replace(plain, ante=10, pot=170, bets=(60, 110), stacks=(1_440, 1_390))
    assert HeadsUpAgent._is_short_open(plain) and HeadsUpAgent._is_short_open(ante)
    assert HeadsUpAgent._is_short_open(replace(plain, ante=10))  # Chipzen keeps an ante out of the bets
    for seed in range(3):
        assert HeadsUpAgent(seed=seed, samples=64).act(ante) == HeadsUpAgent(seed=seed, samples=64).act(plain)
        assert HeadsUpAgent(seed=seed, samples=64).act(seated(ante)) == HeadsUpAgent(seed=seed, samples=64).act(plain)
    assert not HeadsUpAgent._is_short_open(replace(ante, bets=(110, 110), to_call=0))


def test_a_payout_structure_keeps_the_last_two_seats_with_the_parent() -> None:
    for o in last_two_spots():
        paid = replace(seated(o), payouts=(50.0, 30.0, 20.0))
        assert HeadsUpAgent(seed=3, samples=64).act(paid) == MicroAgent(seed=3, samples=64).act(paid)
