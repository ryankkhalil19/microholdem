"""Tests for the Chipzen adapter in bot.py.

Run from this folder, in an environment with microholdem and chipzen-bot installed:

    python -m pytest -q test_bot.py
"""

from __future__ import annotations

import random
from typing import Any

import pytest
from bot import MicroholdemBot, to_chipzen, to_observation
from chipzen import GameState

from microholdem.agent import MicroAgent
from microholdem.archetypes import make_archetype
from microholdem.cards import card_str, parse_cards
from microholdem.engine import CALL, CHECK, FOLD, ActionKind, HandConfig, Observation, play_hand
from microholdem.engine import Action as AgentAction
from microholdem.engine import Bot as EngineBot
from microholdem.headsup import OpponentModel

PHASES = ("preflop", "flop", "turn", "river")
NAMES = {
    int(ActionKind.FOLD): "fold",
    int(ActionKind.CHECK): "check",
    int(ActionKind.CALL): "call",
    int(ActionKind.RAISE): "raise",
}


def entry(seat: int, action: str, amount: int, phase: str = "preflop") -> dict[str, Any]:
    return {"seat": seat, "action": action, "amount": amount, "phase": phase, "is_timeout": False}


def turn_request(
    *,
    seat: int,
    dealer: int,
    phase: str,
    board: list[str],
    hole: list[str],
    pot: int,
    stacks: list[int],
    to_call: int,
    min_raise: int,
    max_raise: int,
    valid: list[str],
    history: list[dict[str, Any]],
    hand_number: int = 1,
) -> GameState:
    """A GameState parsed from a two-layer turn_request, as the SDK builds it."""
    message = {
        "type": "turn_request",
        "seat": seat,
        "request_id": "req_test",
        "valid_actions": valid,
        "state": {
            "hand_number": hand_number,
            "phase": phase,
            "board": board,
            "your_hole_cards": hole,
            "pot": pot,
            "your_stack": stacks[seat],
            "opponent_stacks": [s for i, s in enumerate(stacks) if i != seat],
            "to_call": to_call,
            "min_raise": min_raise,
            "max_raise": max_raise,
            "action_history": history,
        },
    }
    return GameState.from_turn_request(message, your_seat=seat, dealer_seat=dealer)


# ----------------------------------------------------------------------------
# The full-hand example in POKER-GAME-STATE-PROTOCOL section 4
# ----------------------------------------------------------------------------
PREFLOP = [entry(0, "post_small_blind", 5), entry(1, "post_big_blind", 10)]


def test_protocol_example_preflop_small_blind() -> None:
    state = turn_request(  # Message 4
        seat=0, dealer=0, phase="preflop", board=[], hole=["As", "Kh"], pot=15, stacks=[995, 990],
        to_call=5, min_raise=20, max_raise=1000, valid=["fold", "call", "raise"], history=PREFLOP,
    )  # fmt: skip
    obs = to_observation(state, 5, 10, 0)
    assert obs.bets == (5, 10)
    assert obs.stacks == (995, 990)
    assert obs.to_call == 5
    assert (obs.min_raise_to, obs.max_raise_to, obs.can_raise) == (20, 1000, True)
    assert obs.history == ()
    assert obs.in_hand == (True, True)
    assert [card_str(c) for c in obs.hole] == ["As", "Kh"]


def test_protocol_example_flop_facing_a_raise() -> None:
    history = [
        *PREFLOP,
        entry(0, "raise", 30),
        entry(1, "call", 20),
        entry(1, "check", 0, "flop"),
        entry(0, "raise", 40, "flop"),
    ]
    state = turn_request(  # Message 17
        seat=1, dealer=0, phase="flop", board=["Qs", "7h", "3d"], hole=["Jd", "Tc"], pot=100, stacks=[930, 970],
        to_call=40, min_raise=80, max_raise=970, valid=["fold", "call", "raise"], history=history,
    )  # fmt: skip
    obs = to_observation(state, 5, 10, 0)
    assert obs.street == 1
    assert obs.bets == (40, 0)
    assert obs.pot == 100
    assert obs.to_call == 40
    assert obs.history == ((0, 0, 3, 30), (0, 1, 2, 20), (1, 1, 1, 0), (1, 0, 3, 40))
    assert (obs.button, obs.small_blind, obs.big_blind) == (0, 5, 10)
    assert [card_str(c) for c in obs.board] == ["Qs", "7h", "3d"]


# ----------------------------------------------------------------------------
# Multiway tables, busted seats, short blinds
# ----------------------------------------------------------------------------
def test_multiway_with_busted_folded_and_all_in_seats() -> None:
    # Six chairs, seats 1 and 5 busted. Seat 2 posts the small blind and later calls all-in;
    # seat 4 raises, seat 0 folds, and the big blind (seat 3) must act.
    history = [
        entry(2, "post_small_blind", 50),
        entry(3, "post_big_blind", 100),
        entry(4, "raise", 300),
        entry(0, "fold", 0),
        entry(2, "call", 250),
    ]
    state = turn_request(
        seat=3, dealer=0, phase="preflop", board=[], hole=["Qh", "Qd"], pot=700, stacks=[1000, 0, 0, 900, 700, 0],
        to_call=200, min_raise=500, max_raise=1000, valid=["fold", "call", "raise"], history=history,
    )  # fmt: skip
    obs = to_observation(state, 50, 100, 0)
    assert obs.bets == (0, 0, 300, 100, 300, 0)
    assert obs.in_hand == (False, False, True, True, True, False)
    assert obs.n_in_hand == 3
    assert obs.to_call == 200


def test_blinds_read_from_the_hand_when_config_is_unknown() -> None:
    state = turn_request(
        seat=0, dealer=0, phase="preflop", board=[], hole=["2c", "7d"], pot=15, stacks=[995, 990],
        to_call=5, min_raise=20, max_raise=1000, valid=["fold", "call", "raise"], history=PREFLOP,
    )  # fmt: skip
    obs = to_observation(state)
    assert (obs.small_blind, obs.big_blind) == (5, 10)


def test_short_all_in_big_blind_keeps_the_posted_amount() -> None:
    # Protocol 5.1: the big blind posts 3 all-in, but to_call is still measured against the full 10.
    history = [entry(0, "post_small_blind", 5), entry(1, "post_big_blind", 3)]
    state = turn_request(
        seat=0, dealer=0, phase="preflop", board=[], hole=["Ah", "Ad"], pot=8, stacks=[995, 0],
        to_call=5, min_raise=20, max_raise=1000, valid=["fold", "call"], history=history,
    )  # fmt: skip
    obs = to_observation(state, 5, 10, 0)
    assert obs.bets == (5, 3)
    assert obs.to_call == 5
    assert obs.in_hand == (True, True)
    assert obs.big_blind == 10


def test_antes_stay_out_of_the_street_bets() -> None:
    history = [*PREFLOP, entry(0, "post_ante", 1), entry(1, "post_ante", 1)]
    state = turn_request(
        seat=0, dealer=0, phase="preflop", board=[], hole=["9s", "9h"], pot=17, stacks=[994, 989],
        to_call=5, min_raise=20, max_raise=999, valid=["fold", "call", "raise"], history=history,
    )  # fmt: skip
    obs = to_observation(state, 5, 10, 1)
    assert obs.bets == (5, 10)
    assert obs.ante == 1
    assert obs.history == ()


def test_a_state_without_blind_entries_still_shows_a_bet_to_match() -> None:
    # The SDK validator's smoke test sends a preflop state with an empty action_history.
    state = turn_request(
        seat=0, dealer=0, phase="preflop", board=[], hole=["Ah", "Kd"], pot=150, stacks=[9900, 9850],
        to_call=50, min_raise=200, max_raise=9900, valid=["fold", "call", "raise"], history=[],
    )  # fmt: skip
    obs = to_observation(state)
    assert max(obs.bets) == obs.bet + 50
    assert obs.big_blind == 100


# ----------------------------------------------------------------------------
# Mapping the agent's action onto valid_actions
# ----------------------------------------------------------------------------
FLOP_HISTORY = [*PREFLOP, entry(0, "raise", 30), entry(1, "call", 20), entry(1, "check", 0, "flop")]


def flop_state(valid: list[str], to_call: int = 0) -> GameState:
    return turn_request(
        seat=0, dealer=0, phase="flop", board=["Qs", "7h", "3d"], hole=["As", "Kh"], pot=60, stacks=[970, 970],
        to_call=to_call, min_raise=10, max_raise=970, valid=valid, history=FLOP_HISTORY,
    )  # fmt: skip


@pytest.mark.parametrize(
    ("agent_action", "valid", "to_call", "expected"),
    [
        (FOLD, ["check", "raise"], 0, ("check", 0)),  # a free check is never folded
        (CHECK, ["fold", "call", "raise"], 20, ("fold", 0)),  # checking is not possible facing a bet
        (CALL, ["check", "raise"], 0, ("check", 0)),
        (AgentAction.raise_to(5000), ["check", "raise"], 0, ("raise", 970)),  # clamped to the all-in
        (AgentAction.raise_to(20), ["fold", "call", "raise"], 20, ("call", 0)),  # not above the current bet
        (AgentAction.raise_to(40), ["fold", "call"], 20, ("call", 0)),  # raising is not offered
    ],
)
def test_action_mapping(agent_action: AgentAction, valid: list[str], to_call: int, expected: tuple[str, int]) -> None:
    state = flop_state(valid, to_call)
    action = to_chipzen(agent_action, to_observation(state, 5, 10, 0), state)
    assert (action.action, action.amount) == expected


def test_raise_below_the_minimum_is_raised_to_the_minimum() -> None:
    state = flop_state(["check", "raise"])
    obs = to_observation(state, 5, 10, 0)
    action = to_chipzen(AgentAction(ActionKind.RAISE, 8), obs, state)
    assert (action.action, action.amount) == ("raise", 10)


def test_bot_returns_a_legal_action_on_every_example() -> None:
    bot = MicroholdemBot()
    bot.on_match_start(
        {"your_seat": 0, "game_config": {"small_blind": 5, "big_blind": 10, "ante": 0, "num_players": 2}}
    )
    for valid, to_call in ((["check", "raise"], 0), (["fold", "call", "raise"], 20)):
        state = flop_state(valid, to_call)
        action = bot.decide(state)
        assert action.action in valid
        if action.action == "raise":
            assert min(state.min_raise, state.max_raise) <= action.amount <= state.max_raise


# ----------------------------------------------------------------------------
# Round trip against microholdem's own engine
# ----------------------------------------------------------------------------
class Recorder:
    """Plays like ``inner`` and keeps every Observation the engine hands it."""

    def __init__(self, inner: EngineBot) -> None:
        self.inner = inner
        self.name = inner.name
        self.seen: list[Observation] = []

    def reset(self, seat: int, n_seats: int, seed: int) -> None:
        self.inner.reset(seat, n_seats, seed)

    def act(self, obs: Observation) -> AgentAction:
        self.seen.append(obs)
        return self.inner.act(obs)


def as_chipzen_state(obs: Observation, blinds: list[dict[str, Any]]) -> GameState:
    """The turn_request a Chipzen server would send for the engine's Observation."""
    history = [
        *blinds,
        *(entry(seat, NAMES[kind], amount, PHASES[street]) for street, seat, kind, amount in obs.history),
    ]
    valid = (["check"] if obs.to_call == 0 else ["fold", "call"]) + (["raise"] if obs.can_raise else [])
    return turn_request(
        seat=obs.seat,
        dealer=obs.button,
        phase=PHASES[obs.street],
        board=[card_str(c) for c in obs.board],
        hole=[card_str(c) for c in obs.hole],
        pot=obs.pot,
        stacks=list(obs.stacks),
        to_call=obs.to_call,
        min_raise=obs.min_raise_to,
        max_raise=obs.max_raise_to,
        valid=valid,
        history=history,
        hand_number=obs.hand_number,
    )


def test_every_engine_observation_survives_the_round_trip() -> None:
    rng = random.Random(20261121)
    sb, bb = 5, 10
    pool: list[EngineBot] = [MicroAgent(seed=1, samples=64), MicroAgent(seed=2, samples=64)]
    pool += [
        make_archetype(name, seed=i)
        for i, name in enumerate(["granite", "jammer", "oracle", "blitz", "sponge", "scatter"])
    ]
    checked = 0
    for hand_number in range(1, 401):
        n = rng.randint(2, 6)
        stacks = [rng.choice([0, rng.randint(1, 25), rng.randint(25, 300), rng.randint(300, 3000)]) for _ in range(n)]
        for i in range(2):
            stacks[i] = stacks[i] or rng.randint(5, 2000)
        rng.shuffle(stacks)
        button = rng.choice([i for i in range(n) if stacks[i] > 0])
        bots = [Recorder(rng.choice(pool)) for _ in range(n)]
        cfg = HandConfig(small_blind=sb, big_blind=bb, time_limit_ns=10**9, record_latency=False)
        result = play_hand(bots, stacks, button, cfg, rng, hand_number)

        blinds = []
        if result.sb_seat is not None:
            blinds.append(entry(result.sb_seat, "post_small_blind", min(sb, result.start_stacks[result.sb_seat])))
        blinds.append(entry(result.bb_seat, "post_big_blind", min(bb, result.start_stacks[result.bb_seat])))
        for bot in bots:
            for obs in bot.seen:
                assert to_observation(as_chipzen_state(obs, blinds), sb, bb, 0) == obs
                checked += 1
    assert checked > 1500


# ----------------------------------------------------------------------------
# Blind levels, the opponent model and the local arena
# ----------------------------------------------------------------------------
MATCH_START = {"your_seat": 0, "game_config": {"small_blind": 50, "big_blind": 100, "ante": 0, "num_players": 2}}


def level_state(sb_post: int, bb_post: int, stacks: list[int]) -> GameState:
    history = [entry(0, "post_small_blind", sb_post), entry(1, "post_big_blind", bb_post)]
    return turn_request(
        seat=0, dealer=0, phase="preflop", board=[], hole=["As", "Kh"], pot=sb_post + bb_post, stacks=stacks,
        to_call=300 - sb_post, min_raise=600, max_raise=stacks[0] + sb_post, valid=["fold", "call", "raise"],
        history=history,
    )  # fmt: skip


def test_blinds_follow_the_hand_after_the_level_rises() -> None:
    # match_start named 50/100, but Chipzen raises the blinds every 20 hands: this hand posts 150/300.
    obs = to_observation(level_state(150, 300, [9_850, 9_700]), 50, 100, 0)
    assert (obs.small_blind, obs.big_blind) == (150, 300)
    assert obs.effective_stack / obs.big_blind == pytest.approx(10_000 / 300)


def test_bot_keeps_the_level_when_a_short_stack_posts_less() -> None:
    bot = MicroholdemBot()
    bot.on_match_start(MATCH_START)
    bot.decide(level_state(150, 300, [9_850, 9_700]))
    assert (bot.small_blind, bot.big_blind) == (150, 300)
    # Next hand the big blind is all-in for 120: the level is still 150/300.
    obs = to_observation(level_state(150, 120, [19_730, 0]), bot.small_blind, bot.big_blind, 0)
    assert obs.big_blind == 300


def test_finished_hands_reach_the_opponent_model() -> None:
    bot = MicroholdemBot()
    bot.on_match_start(MATCH_START)
    prior = bot.agent.model.rate("sb_open")
    for hand in range(1, 11):  # the opponent (seat 1) opens its button ten times; we fold
        bot.on_round_start({"round_number": hand, "state": {"hand_number": hand, "stacks": [10_000, 10_000]}})
        history = [
            entry(1, "post_small_blind", 50),
            entry(0, "post_big_blind", 100),
            entry(1, "raise", 250),
            entry(0, "fold", 0),
        ]
        bot.on_round_result({"result": {"hand_number": hand, "action_history": history}})
    assert bot.agent.model.hands == 10
    assert bot.agent.model.rate("sb_open") > prior + 0.1


def river_bet_called(bot: MicroholdemBot, showdown: Any) -> None:
    """The opponent (seat 1) opens, we call, three checks each way, then it bets the river and we call."""
    history = [
        entry(1, "post_small_blind", 50),
        entry(0, "post_big_blind", 100),
        entry(1, "raise", 250),
        entry(0, "call", 150),
        *(entry(seat, "check", 0, phase) for phase in ("flop", "turn") for seat in (0, 1)),
        entry(0, "check", 0, "river"),
        entry(1, "raise", 300, "river"),
    ]
    bot.on_round_start({"round_number": 1, "state": {"hand_number": 1, "stacks": [10_000, 10_000]}})
    bot.decide(
        turn_request(
            seat=0, dealer=1, phase="river", board=["Kh", "8d", "3c", "2s", "Jc"], hole=["Ah", "8s"], pot=800,
            stacks=[9_750, 9_450], to_call=300, min_raise=600, max_raise=9_750, valid=["fold", "call", "raise"],
            history=history,
        )
    )  # fmt: skip
    result = {"hand_number": 1, "action_history": [*history, entry(0, "call", 300, "river")], "showdown": showdown}
    bot.on_round_result({"result": result})


def test_cards_shown_at_showdown_reach_the_opponent_model() -> None:
    bot = MicroholdemBot()
    bot.on_match_start(MATCH_START)
    ours = {"seat": 0, "hole_cards": ["Ah", "8s"], "hand_rank": "Pair", "best_hand": []}
    theirs = {"seat": 1, "hole_cards": ["Ks", "Kd"], "hand_rank": "Three of a Kind", "best_hand": []}
    river_bet_called(bot, [ours, theirs])
    assert bot.agent.model.shown["bet"] == [0.0, 0.0, 0.0, 0.0, 1.0]  # it bet the river with top set
    river_bet_called(bot, [ours, {**theirs, "hole_cards": ["7c", "5c"], "hand_rank": "High Card"}])
    assert bot.agent.model.shown["bet"] == [1.0, 0.0, 0.0, 0.0, 1.0]  # ... and with seven-high
    for showdown in ([], None, [ours], [ours, {"seat": 1, "hole_cards": ["Ks"]}], [ours, {"seat": 1}], "x"):
        river_bet_called(bot, showdown)  # won by a fold, or malformed: the hand counts, no cards do
    assert sum(bot.agent.model.shown["bet"]) == 2.0
    assert bot.agent.model.hands == 8


SIX_SEATS = {"your_seat": 4, "game_config": {"small_blind": 50, "big_blind": 100, "ante": 0, "num_players": 6}}


def test_the_last_two_seats_of_a_larger_table_reach_the_opponent_model() -> None:
    # A busted seat keeps its chair with a stack of 0: the last two players of a six-seat table are seats
    # 2 and 4 here, and the seat left with us is the opponent the model describes.
    bot = MicroholdemBot()
    bot.on_match_start(SIX_SEATS)
    prior = bot.agent.model.rate("sb_open")
    opens = [entry(2, "post_small_blind", 50), entry(4, "post_big_blind", 100), entry(2, "raise", 250)]
    for hand in range(1, 6):  # three seats still have chips: nothing is counted
        stacks = [0, 9_000, 20_000, 0, 31_000, 0]
        bot.on_round_start({"round_number": hand, "state": {"hand_number": hand, "stacks": stacks}})
        history = [entry(1, "fold", 0), *opens, entry(4, "fold", 0)]
        bot.on_round_result({"result": {"hand_number": hand, "action_history": history}})
    assert bot.agent.model.hands == 0
    for hand in range(6, 16):  # the opponent (seat 2) opens its button ten times; we fold
        stacks = [0, 0, 29_000, 0, 31_000, 0]
        bot.on_round_start({"round_number": hand, "state": {"hand_number": hand, "stacks": stacks}})
        bot.on_round_result({"result": {"hand_number": hand, "action_history": [*opens, entry(4, "fold", 0)]}})
    assert bot.agent.model.hands == 10
    assert bot.agent.model.rate("sb_open") > prior + 0.1


def test_the_model_keeps_the_two_seats_apart_whichever_has_the_button() -> None:
    # We are seat 1 and the opponent seat 4. Its opens from the small blind are counted; ours are not.
    bot = MicroholdemBot()
    bot.on_match_start({**SIX_SEATS, "your_seat": 1})
    prior = bot.agent.model.rate("sb_open")
    stacks = [0, 31_000, 0, 0, 29_000, 0]
    ours = [
        entry(1, "post_small_blind", 50),
        entry(4, "post_big_blind", 100),
        entry(1, "raise", 250),
        entry(4, "fold", 0),
    ]
    for hand in range(1, 11):
        bot.on_round_start({"round_number": hand, "state": {"hand_number": hand, "stacks": stacks}})
        bot.on_round_result({"result": {"hand_number": hand, "action_history": ours}})
    assert bot.agent.model.hands == 10
    assert bot.agent.model.rate("sb_open") == prior  # our own opens say nothing about the opponent
    assert bot.agent.model.rate("bb_fold") > OpponentModel.PRIORS["bb_fold"][0] + 0.1  # its folds to them do
    theirs = [
        entry(4, "post_small_blind", 50),
        entry(1, "post_big_blind", 100),
        entry(4, "raise", 250),
        entry(1, "fold", 0),
    ]
    for hand in range(11, 21):
        bot.on_round_start({"round_number": hand, "state": {"hand_number": hand, "stacks": stacks}})
        bot.on_round_result({"result": {"hand_number": hand, "action_history": theirs}})
    assert bot.agent.model.rate("sb_open") > prior + 0.1


def test_cards_shown_by_the_last_opponent_of_a_larger_table_reach_the_model() -> None:
    # The opponent (seat 2) opens, we (seat 4) call, three checks each way, then it bets the river and we call.
    bot = MicroholdemBot()
    bot.on_match_start(SIX_SEATS)
    history = [
        entry(2, "post_small_blind", 50),
        entry(4, "post_big_blind", 100),
        entry(2, "raise", 250),
        entry(4, "call", 150),
        *(entry(seat, "check", 0, phase) for phase in ("flop", "turn") for seat in (4, 2)),
        entry(4, "check", 0, "river"),
        entry(2, "raise", 300, "river"),
    ]
    bot.on_round_start({"round_number": 1, "state": {"hand_number": 1, "stacks": [0, 0, 30_000, 0, 30_000, 0]}})
    action = bot.decide(
        turn_request(
            seat=4, dealer=2, phase="river", board=["Kh", "8d", "3c", "2s", "Jc"], hole=["Ah", "8s"], pot=800,
            stacks=[0, 0, 29_450, 0, 29_750, 0], to_call=300, min_raise=600, max_raise=29_750,
            valid=["fold", "call", "raise"], history=history,
        )
    )  # fmt: skip
    assert action.action in ("fold", "call", "raise")
    ours = {"seat": 4, "hole_cards": ["Ah", "8s"], "hand_rank": "Pair", "best_hand": []}
    theirs = {"seat": 2, "hole_cards": ["Ks", "Kd"], "hand_rank": "Three of a Kind", "best_hand": []}
    result = {"action_history": [*history, entry(4, "call", 300, "river")], "showdown": [ours, theirs]}
    bot.on_round_result({"result": result})
    assert bot.agent.model.hands == 1
    assert bot.agent.model.shown["bet"] == [0.0, 0.0, 0.0, 0.0, 1.0]  # it bet the river with top set


@pytest.mark.parametrize(
    "message", [{}, {"result": None}, {"result": {"action_history": "x"}}, {"result": {"action_history": [None, 7]}}]
)
def test_a_malformed_round_result_is_ignored(message: dict[str, Any]) -> None:
    bot = MicroholdemBot()
    bot.on_match_start(MATCH_START)
    bot.on_round_start({"state": {"stacks": [10_000, 10_000]}})
    bot.on_round_result(message)
    assert bot.agent.model.hands == 0


def test_a_new_match_clears_the_opponent_model_and_a_reconnect_keeps_it() -> None:
    bot = MicroholdemBot()
    bot.on_match_start(MATCH_START)
    bot.on_round_start({"state": {"stacks": [10_000, 10_000]}})
    history = [
        entry(1, "post_small_blind", 50),
        entry(0, "post_big_blind", 100),
        entry(1, "raise", 250),
        entry(0, "fold", 0),
    ]
    bot.on_round_result({"result": {"action_history": history}})
    assert bot.agent.model.hands == 1
    bot.on_reconnected(MATCH_START)  # same match, same opponent
    assert bot.agent.model.hands == 1
    bot.on_match_start(MATCH_START)  # the instance is reused for another match
    assert bot.agent.model.hands == 0


def test_arena_matches_depend_only_on_the_seed() -> None:
    from arena import _pair, make_seat, play_match

    def match(seed: int) -> tuple[int, int]:
        result = play_match([make_seat("bot.py", 11, 64), make_seat("barreler", 12, 64)], seed)
        return result.winner, result.hands

    assert match(7) == match(7)
    assert _pair(("bot.py", "minraiser", 3, 64)) == _pair(("bot.py", "minraiser", 3, 64))
    assert len({match(seed) for seed in range(4)}) > 1  # different seeds, different matches


def test_arena_plays_the_chipzen_format_to_a_winner() -> None:
    from arena import ChipzenSeat, blinds_for_hand, make_opponent, play_match

    assert [blinds_for_hand(h) for h in (0, 19, 20, 100)] == [(50, 100), (50, 100), (75, 150), (300, 600)]
    bot = MicroholdemBot()
    bot.agent.samples = 64
    result = play_match([ChipzenSeat(bot), make_opponent("minraiser", 3)], seed=5)
    assert result.winner in (0, 1)
    assert result.illegal == (0, 0)
    assert bot.agent.model.hands == result.hands
    # The bot saw the blinds rise: it is within one level of where the match ended.
    assert bot.big_blind >= blinds_for_hand(max(0, result.hands - 21))[1]


def test_pool_opponents_differ_in_how_they_answer_a_shove() -> None:
    from arena import make_opponent

    # The button opened to 645 at 150/300 and the big blind shoved 5,700: Chatterbox called this with king-eight.
    hole = parse_cards("Kh 8s")
    shoved = Observation(
        seat=0, hole=(hole[0], hole[1]), board=(), street=0, pot=6_345, to_call=5_055, min_raise_to=10_755,
        max_raise_to=14_300, can_raise=True, stacks=(13_655, 0), bets=(645, 5_700), in_hand=(True, True), button=0,
        small_blind=150, big_blind=300, ante=0, n_in_hand=2, hand_number=71,
        history=((0, 0, int(ActionKind.RAISE), 645), (0, 1, int(ActionKind.RAISE), 5_700)), payouts=(),
    )  # fmt: skip
    assert make_opponent("sticky", 1).act(shoved) == CALL
    assert make_opponent("regular", 1).act(shoved) == FOLD


def test_honest_bets_strong_hands_and_bully_mostly_weak_ones() -> None:
    from arena import make_opponent

    def bets(name: str, hole: str) -> float:
        """How often the seat bets the flop when checked to with ``hole``."""
        cards, board = parse_cards(hole), parse_cards("Kh 8d 3c")
        checked_to = Observation(
            seat=0, hole=(cards[0], cards[1]), board=(board[0], board[1], board[2]), street=1, pot=500, to_call=0,
            min_raise_to=100, max_raise_to=9_750, can_raise=True, stacks=(9_750, 9_750), bets=(0, 0),
            in_hand=(True, True), button=0, small_blind=50, big_blind=100, ante=0, n_in_hand=2, hand_number=1,
            history=((0, 0, int(ActionKind.RAISE), 250), (0, 1, int(ActionKind.CALL), 150), (1, 1, 1, 0)), payouts=(),
        )  # fmt: skip
        seat = make_opponent(name, 1)
        return sum(seat.act(checked_to).kind == ActionKind.RAISE for _ in range(200)) / 200

    assert bets("honest", "Ks Kd") == 1.0 and bets("honest", "7c 5c") == 0.0
    assert bets("bully", "Ks Kd") == 1.0 and 0.1 < bets("bully", "7c 5c") < 0.4
    assert bets("honest", "Kc 9s") == 1.0 and bets("bully", "Kc 9s") < 0.6  # top pair: a bet for one only


def test_chip_sessions_are_zero_sum_and_depend_only_on_the_seed() -> None:
    from arena import _session_pair, make_seat, play_session

    def session(seed: int) -> list[float]:
        return play_session([make_seat("bot.py", 11, 64), make_seat("regular", 12, 64)], seed)

    first = session(3)
    assert first == session(3) and first != session(4)
    assert first[0] + first[1] == pytest.approx(0.0)
    assert _session_pair(("bot.py", "station", 5, 64)) == _session_pair(("bot.py", "station", 5, 64))
