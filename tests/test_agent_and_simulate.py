import random

import pytest

from microholdem.agent import MicroAgent
from microholdem.archetypes import all_archetypes, make_archetype
from microholdem.cards import parse_cards
from microholdem.engine import ActionKind, Bot, Observation
from microholdem.headsup import HeadsUpAgent, callable_view
from microholdem.simulate import SngConfig, latency_summary, run_duel, run_ring, run_sng

LATENCY_LIMIT_US = 1000.0


def lineup(seed: int) -> list[Bot]:
    return [make_archetype(n, seed + i) for i, n in enumerate(all_archetypes())]


def test_agent_plays_legal_actions_fast_in_sng() -> None:
    agent = MicroAgent(seed=1)
    stats = []
    points_total = 0.0
    for t in range(12):
        bots: list[Bot] = [agent, *lineup(t)]
        random.Random(t).shuffle(bots)
        res = run_sng(bots, seed=100 + t)
        idx = bots.index(agent)
        st = res.stats[idx]
        assert st.errors == 0 and st.illegal == 0
        assert sorted(res.finish) == list(range(1, 9))
        assert sum(res.points) == pytest.approx(100.0)
        assert res.hands <= SngConfig().hands_cap
        points_total += res.points[idx]
        stats.append(st)
    # Wall-clock rule: allow 1% timeouts over all tables for scheduler stalls on shared CI runners.
    assert sum(s.timeouts for s in stats) <= 1 + sum(s.actions for s in stats) // 100
    lat = latency_summary(stats)
    assert lat["actions"] > 500
    assert lat["p99_us"] < LATENCY_LIMIT_US
    assert points_total / 12 > 100.0 / 8  # better than an average seat


def test_agent_heads_up_duel() -> None:
    agent = MicroAgent(seed=2)
    res = run_duel(agent, make_archetype("oracle", 3), 600, seed=7)
    st = res.stats[0]
    assert st.errors == 0 and st.illegal == 0
    assert st.timeouts <= 1 + st.actions // 100  # 1% for stalls on shared CI runners
    lat = latency_summary(res.stats, [0])
    assert lat["p99_us"] < LATENCY_LIMIT_US
    assert res.hands == 600


def test_agent_decides_on_hand_crafted_observations() -> None:
    agent = MicroAgent(seed=3)
    agent.reset(0, 2, 1)

    def obs(**kw: object) -> Observation:
        base = dict(
            seat=0,
            hole=(51, 47),  # As Ks
            board=(),
            street=0,
            pot=150,
            to_call=50,
            min_raise_to=200,
            max_raise_to=1000,
            can_raise=True,
            stacks=(950, 900),
            bets=(50, 100),
            in_hand=(True, True),
            button=0,
            small_blind=50,
            big_blind=100,
            ante=0,
            n_in_hand=2,
            hand_number=0,
            history=(),
            payouts=(),
        )
        base.update(kw)
        return Observation(**base)  # type: ignore[arg-type]

    # 10 BB effective heads-up with AKs: the Nash chart jams.
    a = agent.act(obs())
    assert a.kind == ActionKind.RAISE and a.amount == 1000
    # 72o at 15 BB heads-up folds.
    a = agent.act(obs(hole=(20, 1), stacks=(1450, 1400), max_raise_to=1500))
    assert a.kind == ActionKind.FOLD
    # Deep stack AKs opens for a raise.
    a = agent.act(obs(stacks=(9950, 9900), max_raise_to=10000))
    assert a.kind == ActionKind.RAISE and 200 <= a.amount <= 300
    # Facing an all-in with AA under ICM: call.
    a = agent.act(
        obs(
            hole=(51, 50),
            to_call=900,
            stacks=(950, 0),
            bets=(50, 1000),
            pot=1050,
            can_raise=False,
            min_raise_to=0,
            max_raise_to=0,
            history=((0, 1, 3, 1000),),
            payouts=(50.0, 30.0, 20.0),
        )
    )
    assert a.kind == ActionKind.CALL
    # River heads-up with the nuts facing a pot bet: never folds.
    a = agent.act(
        obs(
            hole=(51, 47),
            board=(50, 46, 2, 7, 13),  # Ad Kd 2h 3s 5d: two pair aces and kings
            street=3,
            pot=600,
            to_call=300,
            stacks=(2000, 1700),
            bets=(0, 300),
            min_raise_to=600,
            max_raise_to=2000,
            history=(
                (0, 0, 3, 200),
                (0, 1, 2, 100),
                (1, 1, 1, 0),
                (1, 0, 1, 0),
                (2, 1, 1, 0),
                (2, 0, 1, 0),
                (3, 1, 3, 300),
            ),
        )
    )
    assert a.kind in (ActionKind.CALL, ActionKind.RAISE)


def test_archetypes_run_in_ring_and_duel() -> None:
    bots = lineup(1)
    net, stats = run_ring(bots, 150, seed=3)
    assert sum(net) == 0
    assert all(s.errors == 0 for s in stats)
    assert sum(s.timeouts for s in stats) <= 1 + sum(s.actions for s in stats) // 1000  # scheduler stalls
    res = run_duel(make_archetype("blitz", 1), make_archetype("granite", 2), 200, seed=4)
    assert res.hands == 200
    assert res.wins[0] + res.wins[1] + res.wins[2] == 200


def test_sng_hand_cap_allocates_points_by_icm() -> None:
    bots: list[Bot] = [make_archetype("passenger", i) for i in range(8)]
    res = run_sng(bots, seed=1, cfg=SngConfig(hands_cap=20))
    assert res.capped
    assert sum(res.points) == pytest.approx(100.0)
    assert res.hands == 20
    assert sorted(res.finish) == list(range(1, 9))


def _allin_obs(stacks: tuple[int, ...], bets: tuple[int, ...], payouts: tuple[float, ...]) -> Observation:
    pot = sum(bets)
    return Observation(
        seat=0,
        hole=(51, 50),
        board=(),
        street=0,
        pot=pot,
        to_call=min(max(bets) - bets[0], stacks[0]),
        min_raise_to=0,
        max_raise_to=0,
        can_raise=False,
        stacks=stacks,
        bets=bets,
        in_hand=tuple(True for _ in stacks),
        button=1,
        small_blind=50,
        big_blind=100,
        ante=0,
        n_in_hand=len(stacks),
        hand_number=0,
        history=((0, 1, 3, max(bets)),),
        payouts=payouts,
    )


def test_icm_call_values_the_place_hero_finishes_in_when_busting() -> None:
    agent = MicroAgent(seed=3)
    agent.reset(0, 2, 1)
    obs = _allin_obs((2900, 0), (100, 5000), (50.0, 30.0))  # heads-up, hero covered
    assert agent._icm_call_allin(obs, 0.60, 1)
    assert not agent._icm_call_allin(obs, 0.40, 1)
    # With two players ICM is linear in chips, so the break-even equals the chip break-even 2900/6000.
    lo, hi = 0.0, 1.0
    for _ in range(20):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if agent._icm_call_allin(obs, mid, 1) else (mid, hi)
    assert abs(hi - 2900 / 6000) < 0.01
    obs3 = _allin_obs((2900, 0, 7000), (100, 5000, 0), (50.0, 30.0, 20.0))  # three-handed, hero covered
    assert agent._icm_call_allin(obs3, 0.60, 1)


def test_icm_stack_vectors_conserve_the_chips_in_play() -> None:
    agent = MicroAgent(seed=4)
    agent.reset(0, 3, 1)
    seen: list[float] = []
    original = agent._icm

    def recording(stacks: list[float], payouts: tuple[float, ...], hero: int) -> float:
        seen.append(sum(stacks))
        return original(stacks, payouts, hero)

    agent._icm = recording  # type: ignore[method-assign]
    obs = _allin_obs((2900, 0, 7000), (100, 5000, 50), (50.0, 30.0, 20.0))
    agent._icm_call_allin(obs, 0.5, 1)
    jam_obs = Observation(
        seat=0,
        hole=(51, 47),
        board=(),
        street=0,
        pot=150,
        to_call=100,
        min_raise_to=200,
        max_raise_to=1500,
        can_raise=True,
        stacks=(1500, 1950, 1900),
        bets=(0, 50, 100),
        in_hand=(True, True, True),
        button=0,
        small_blind=50,
        big_blind=100,
        ante=0,
        n_in_hand=3,
        hand_number=0,
        history=(),
        payouts=(50.0, 30.0, 20.0),
    )
    agent._icm_jam_vs_fold(jam_obs, 150, 15.0, 2)
    assert len(seen) == 3 + 2 * 2 + 2  # fold, win, lose; then fold, two callers (win, lose each), no call
    assert all(total == pytest.approx(sum(obs.stacks) + obs.pot) for total in seen[:3])
    assert all(total == pytest.approx(sum(jam_obs.stacks) + jam_obs.pot) for total in seen[3:])


def test_fixed_sample_agent_plays_deterministically() -> None:
    def run() -> tuple[list[float], list[int]]:
        agent = MicroAgent(seed=5, samples=120)
        bots: list[Bot] = [agent, *lineup(9)]
        res = run_sng(bots, seed=77, cfg=SngConfig(time_limit_ns=10**12))  # no wall-clock folds
        return res.points, res.finish

    assert run() == run()


def test_sng_follows_the_dead_button_rule() -> None:
    from microholdem.engine import next_live

    checked = dead_small_blinds = 0
    for seed in range(4):
        bots: list[Bot] = [*lineup(seed), make_archetype("jammer", 50 + seed)]
        res = run_sng(bots, seed=seed, cfg=SngConfig(record_hands=True))
        for prev, cur in zip(res.history, res.history[1:], strict=False):
            alive = [s > 0 for s in prev.end_stacks]
            if sum(alive) <= 2:
                break
            assert cur.bb_seat == next_live(prev.bb_seat, alive)
            assert cur.sb_seat == (prev.bb_seat if alive[prev.bb_seat] else None)
            if prev.sb_seat is not None:
                assert cur.button == prev.sb_seat
            checked += 1
            dead_small_blinds += cur.sb_seat is None
    assert checked > 50 and dead_small_blinds > 0


# ----------------------------------------------------------------------------
# Season 18, six-handed tables
# ----------------------------------------------------------------------------
def _table(hole: str, **kw: object) -> Observation:
    """Six seats at 200/400: the button is seat 0, hero is the cutoff (seat 5) and the first two seats folded."""
    cards = parse_cards(hole)
    base: dict[str, object] = dict(
        seat=5,
        hole=(cards[0], cards[1]),
        board=(),
        street=0,
        pot=600,
        to_call=400,
        min_raise_to=800,
        max_raise_to=7_920,
        can_raise=True,
        stacks=(13_858, 5_425, 7_553, 16_569, 8_075, 7_920),
        bets=(0, 200, 400, 0, 0, 0),
        in_hand=(True, True, True, False, False, True),
        button=0,
        small_blind=200,
        big_blind=400,
        ante=0,
        n_in_hand=4,
        hand_number=85,
        history=((0, 3, 0, 0), (0, 4, 0, 0)),
        payouts=(),
    )
    base.update(kw)
    return Observation(**base)  # type: ignore[arg-type]


def test_a_short_stack_opens_small_at_a_full_table() -> None:
    # megaholdem2, 8 December, hand 85: ace-ten suited shoved for 19.8 big blinds from the cutoff into aces.
    # 9 December, second table, hand 42: ace-four suited shoved for 19.4 from the button into queens. With 20
    # big blinds or fewer the parent only shoves or folds, and folds every hand the solved game does not shove.
    parent, agent = MicroAgent(seed=1, samples=64), HeadsUpAgent(seed=1, samples=64)
    assert parent.act(_table("As Ts")).amount == 7_920
    assert parent.act(_table("Kd Jc")).kind == ActionKind.FOLD
    small = agent.act(_table("As Ts"))
    assert small.kind == ActionKind.RAISE and small.amount == 800
    button: dict[str, object] = dict(
        seat=5, button=5, pot=3_000, to_call=2_000, min_raise_to=4_000, max_raise_to=38_822, small_blind=1_000,
        big_blind=2_000, stacks=(0, 0, 14_502, 42_683, 4_125, 38_822), bets=(0, 0, 1_000, 2_000, 0, 0),
        in_hand=(False, False, True, True, False, True), n_in_hand=3, history=((0, 4, 0, 0),),
    )  # fmt: skip
    assert agent.act(_table("Ad 4d", **button)).amount == 4_000
    assert agent.act(_table("As Ad")).amount == 800  # the best hands open small at any depth
    assert agent.act(_table("Kd Jc")).amount == 800  # in the cutoff's opening range, not a hand the solved game shoves
    assert agent.act(_table("7d 2c")).kind == ActionKind.FOLD
    # From 10 to 15 big blinds the hands the solved game shoves are still shoved; at 10 or fewer nothing changes.
    twelve = dict(max_raise_to=4_800, stacks=(13_858, 5_425, 7_553, 16_569, 8_075, 4_800))
    assert agent.act(_table("As Ts", **twelve)).amount == 4_800
    assert agent.act(_table("Kd Jc", **twelve)).amount in (800, 4_800)
    ten = dict(max_raise_to=4_000, stacks=(13_858, 5_425, 7_553, 16_569, 8_075, 4_000))
    assert agent.act(_table("As Ts", **ten)).amount == 4_000
    assert agent.act(_table("As Ad", **ten)).amount == 4_000
    # A limp ahead, the big blind's option and a payout structure are all left to the parent.
    limped = _table("Kd Jc", history=((0, 3, 0, 0), (0, 4, 2, 400)), pot=1_000, bets=(0, 200, 400, 0, 400, 0),
                    in_hand=(True, True, True, False, True, True), n_in_hand=5)  # fmt: skip
    assert not HeadsUpAgent._is_short_open(limped)
    option = _table("Kd Jc", seat=2, to_call=0, history=((0, 3, 0, 0), (0, 4, 0, 0), (0, 5, 2, 400)))
    assert not HeadsUpAgent._is_short_open(option)
    paid = _table("Kd Jc", payouts=(50.0, 30.0, 20.0))
    assert HeadsUpAgent(seed=1, samples=64).act(paid) == MicroAgent(seed=1, samples=64).act(paid)


def test_a_small_open_is_given_up_to_a_shove_without_the_price() -> None:
    # The hand of 8 December as it would now go: open to 800, the button shoves 13,858.
    shoved: dict[str, object] = dict(
        pot=600 + 800 + 13_858, to_call=7_120, min_raise_to=0, max_raise_to=0, can_raise=False,
        stacks=(0, 5_425, 7_553, 16_569, 8_075, 7_120), bets=(13_858, 200, 400, 0, 0, 800),
        history=((0, 3, 0, 0), (0, 4, 0, 0), (0, 5, 3, 800), (0, 0, 3, 13_858)),
    )  # fmt: skip
    agent = HeadsUpAgent(seed=1, samples=64)
    assert agent.act(callable_view(_table("As Ts", **shoved))).kind == ActionKind.FOLD
    assert agent.act(callable_view(_table("As Ad", **shoved))).kind == ActionKind.CALL


def test_a_shove_over_a_raise_and_a_reraise_is_a_stronger_range() -> None:
    # megaholdem2, 11 December, final table, hand 30: it opened ace-queen offsuit to 3,000, was re-raised to
    # 9,000, the big blind shoved 24,901 cold and it called 21,901 with the re-raiser still to act.
    cold: dict[str, object] = dict(
        seat=1, button=4, pot=37_501, to_call=21_901, min_raise_to=30_730, max_raise_to=30_730, small_blind=600,
        big_blind=1_200, stacks=(0, 27_730, 0, 29_089, 22_324, 33_356), bets=(24_901, 3_000, 0, 0, 9_000, 600),
        in_hand=(True, True, False, False, True, False), n_in_hand=3, hand_number=30,
        history=((0, 1, 3, 3_000), (0, 3, 0, 0), (0, 4, 3, 9_000), (0, 5, 0, 0), (0, 0, 3, 24_901)),
    )  # fmt: skip
    assert MicroAgent(seed=1, samples=64).act(_table("Ah Qc", **cold)).kind == ActionKind.CALL
    agent = HeadsUpAgent(seed=1, samples=64)
    assert agent.act(_table("Ah Qc", **cold)).kind == ActionKind.FOLD
    assert agent.act(_table("Ks Kd", **cold)).kind != ActionKind.FOLD
    # One raise and a shove over it is still called as before.
    one: dict[str, object] = dict(
        cold, pot=28_501, bets=(24_901, 3_000, 0, 0, 0, 600), in_hand=(True, True, False, False, False, False),
        n_in_hand=2, stacks=(0, 27_730, 0, 29_089, 31_324, 33_356),
        history=((0, 1, 3, 3_000), (0, 3, 0, 0), (0, 4, 0, 0), (0, 5, 0, 0), (0, 0, 3, 24_901)),
    )  # fmt: skip
    assert agent.act(_table("Ah Qc", **one)).kind == ActionKind.CALL


def test_a_small_reraise_is_not_answered_with_a_shove_on_the_price_of_a_call() -> None:
    # The cutoff opens to 800 with 7,920 and the big blind re-raises to 1,600. Calling costs 800 into 2,600,
    # and the parent, having that price against the best tenth of hands, shoves: every hand that opened.
    # A called shove puts 7,120 more into a pot of 16,040, which asks for 44%. A hand without that calls on
    # the price of the call, unless the call puts a third of the stack in.
    opened = (*_table("As Ts").history, (0, 5, 3, 800), (0, 0, 0, 0), (0, 1, 0, 0))

    def reraised(to: int, **kw: object) -> dict[str, object]:
        base: dict[str, object] = dict(
            history=(*opened, (0, 2, 3, to)), pot=1_000 + to, to_call=to - 800, min_raise_to=2 * to - 800,
            max_raise_to=7_920, bets=(0, 200, to, 0, 0, 800), stacks=(13_858, 5_425, 7_953 - to, 16_569, 8_075, 7_120),
            in_hand=(False, False, True, False, False, True), n_in_hand=2,
        )  # fmt: skip
        return dict(base, **kw)

    small, larger, third = reraised(1_600), reraised(2_400), reraised(3_200)
    # A re-raise that is all-in is a call or a fold, as it was.
    allin = reraised(7_953, pot=8_953, to_call=7_120, min_raise_to=0, max_raise_to=0, can_raise=False)
    # With more than 20 big blinds the parent's deep rules decide.
    deep = dict(small, stacks=(13_858, 5_425, 16_353, 16_569, 8_075, 17_120), max_raise_to=17_920)
    assert HeadsUpAgent._is_short_reraise(_table("As Ts", **small))
    assert not HeadsUpAgent._is_short_reraise(_table("As Ts", **allin))
    assert not HeadsUpAgent._is_short_reraise(_table("As Ts", **deep))
    for seed in range(4):
        parent, agent = MicroAgent(seed=seed, samples=64), HeadsUpAgent(seed=seed, samples=64)

        def kind(hole: str, spot: dict[str, object], agent: HeadsUpAgent = agent) -> ActionKind:
            return ActionKind(agent.act(callable_view(_table(hole, **spot))).kind)

        for hole in ("4c 4d", "As Ts", "Kd 9c", "Tc 8c"):
            assert parent.act(_table(hole, **small)).amount == 7_920
            assert kind(hole, small) == ActionKind.CALL
        for hole in ("Qs Qd", "As Kd"):
            assert agent.act(callable_view(_table(hole, **small))).amount == 7_920
            assert agent.act(callable_view(_table(hole, **third))).amount == 7_920
        # 1,600 more into 3,400 asks for more than king-seven suited has; ace-ten suited still calls.
        assert kind("Kc 7c", larger) == ActionKind.FOLD and kind("As Ts", larger) == ActionKind.CALL
        # A call of 2,400 more would leave 3,200 of 7,920 in the pot: no call, and no hand short of the shove.
        assert kind("As Ts", third) == ActionKind.FOLD and kind("4c 4d", third) == ActionKind.FOLD
        for hole in ("4c 4d", "Qs Qd"):
            assert kind(hole, allin) == parent.act(_table(hole, **allin)).kind
        assert agent.act(callable_view(_table("As Ts", **deep))) == parent.act(_table("As Ts", **deep))


def test_a_shove_over_our_own_reraise_is_not_a_cold_shove() -> None:
    # Six seats with 4,000 each at 50/100. The cutoff opens to 250, the big blind re-raises to 875 and the
    # cutoff shoves. That answers our re-raise; it is not a third seat shoving over two raises.
    def shoved(hole: str) -> Observation:
        return _table(
            hole, seat=2, pot=4_925, to_call=3_125, min_raise_to=0, max_raise_to=0, can_raise=False,
            stacks=(4_000, 3_950, 3_125, 4_000, 4_000, 0), bets=(0, 50, 875, 0, 0, 4_000), small_blind=50,
            big_blind=100, in_hand=(False, False, True, False, False, True), n_in_hand=2,
            history=((0, 3, 0, 0), (0, 4, 0, 0), (0, 5, 3, 250), (0, 0, 0, 0), (0, 1, 0, 0), (0, 2, 3, 875),
                     (0, 5, 3, 4_000)),
        )  # fmt: skip

    assert not HeadsUpAgent._is_cold_shove(shoved("Ah Qh"))
    for seed in range(4):
        parent, agent = MicroAgent(seed=seed, samples=64), HeadsUpAgent(seed=seed, samples=64)
        assert parent.act(shoved("Ah Qh")).kind == ActionKind.CALL  # which the 4% range would fold
        for hole in ("Ah Qh", "As Js", "Kh Qh", "Jh Jd", "7c 2d"):
            assert agent.act(callable_view(shoved(hole))) == parent.act(shoved(hole))


def test_no_raise_on_the_river_as_a_bluff() -> None:
    # megaholdem2, 13 December, hand 13: ace-jack of hearts called a flop and a turn bet on ten-seven-six,
    # eight, missed, and raised a 2,340 river bet all-in for 6,860 with ace high. A straight called.
    river: dict[str, object] = dict(
        seat=4, button=0, street=3, board=tuple(parse_cards("Th 7c 6s 8h 6c")), pot=5_460, to_call=2_340,
        min_raise_to=4_680, max_raise_to=6_860, small_blind=50, big_blind=100, hand_number=13,
        stacks=(9_970, 6_850, 9_010, 10_950, 6_860, 10_900), bets=(0, 2_340, 0, 0, 0, 0),
        in_hand=(False, True, False, False, True, False), n_in_hand=2,
        history=((0, 3, 0, 0), (0, 4, 3, 250), (0, 5, 0, 0), (0, 0, 0, 0), (0, 1, 2, 200), (0, 2, 0, 0),
                 (1, 1, 3, 300), (1, 4, 2, 300), (2, 1, 3, 960), (2, 4, 2, 960), (3, 1, 3, 2_340)),
    )  # fmt: skip
    parent = {MicroAgent(seed=seed, samples=400).act(_table("Ah Jh", **river)).kind for seed in range(200)}
    assert ActionKind.RAISE in parent
    kinds = {HeadsUpAgent(seed=seed, samples=400).act(_table("Ah Jh", **river)).kind for seed in range(200)}
    assert ActionKind.RAISE not in kinds and ActionKind.FOLD in kinds
    # Four sixes still raise.
    quads = {HeadsUpAgent(seed=seed, samples=400).act(_table("6h 6d", **river)).kind for seed in range(40)}
    assert ActionKind.RAISE in quads
