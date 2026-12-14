"""Heads-up agent with a per-opponent frequency model.

:class:`HeadsUpAgent` plays two-seat tables. With more seats it plays as :class:`MicroAgent` does,
with the four changes listed last. At two seats it keeps the parent's preflop opening ranges and
changes seven things.

Pot odds use only the chips that can be won.
    :func:`callable_view` caps every bet at what the acting seat can match, so a shove that
    covers it is priced on the callable part, not on the whole stack pushed forward.

A re-raise is answered by price.
    The parent folds almost every hand to a re-raise. Here the re-raiser is given the top slice
    of hands matching how often this opponent has re-raised (:class:`OpponentModel`), and the
    agent continues when ``equity * realisation >= pot odds``.

A short stack answers an open by expected value.
    With 20 big blinds or fewer the parent prices a reply to a small open as a call of that
    open and then shoves the whole stack, which shoves every hand. Here folding, calling and
    shoving are each valued in chips, the shove against how often this opponent has folded its
    open to one, and the best of the three is played (:meth:`HeadsUpAgent._facing_open_short`).

The big blind answers a raise by its price.
    Above 20 big blinds the parent calls the same 43% of hands whatever the raise costs, so it
    folds as much to a minimum raise as to one three times the size. Here the raiser holds the
    share of hands this opponent has opened, and every hand the parent does not re-raise calls
    when ``equity * realisation >= pot odds`` (:meth:`HeadsUpAgent._facing_open_deep`).

A short stack opens small.
    With 20 big blinds or fewer the parent's small blind only shoves or folds, which folds about
    half its hands from 12 to 20 big blinds. Here, above 10 big blinds, the hands the solved
    game shoves are still shoved and every other hand in the opening range raises to two big
    blinds instead of folding (:meth:`HeadsUpAgent._open_short`).

Postflop decisions read the opponent's range hand by hand.
    Every hand the opponent can hold is weighted by what it did this hand: a bet from a seat that
    bets a fraction ``a`` of the time keeps the best of its range and scales the rest down, a
    check does the reverse, and a call of our bet drops the hands that would have folded. The
    agent's equity against those weighted hands, with the cards still to come, is compared with
    the pot odds. It therefore calls a frequent bettor lightly and a rare bettor tightly, a draw
    keeps its chance to improve, and its own value bets and bluffs follow how often the opponent
    has folded.

What a bet contains is learned from showdowns.
    Each bet or raise whose hand is later shown is counted by where that hand stood in the range
    (:meth:`OpponentModel.observe_shown`), and the shares move the assumed content of the next
    bet: towards bluffs for a seat that shows them, towards strong hands for one that does not.

A postflop decision costs one evaluation of the opponent's hands per street it acted on and one
C++ equity call: about a millisecond at 600 samples.

With more than two seats, and no payout structure, four of the parent's rules change. Once only two
seats of such a table still hold chips, the hand is played by the two-seat rules above
(:func:`last_two_view`), and the hands played from then on are the opponent model's.

A short stack opens small there too.
    First in with more than 10 and at most 20 big blinds, the parent shoves what the solved
    shove-or-fold game shoves and folds the rest, 86% of hands four-handed at 20 big blinds. Here
    the opening range for the seat raises to two big blinds, and with two or more seats still to
    act the solved shoves do the same above 15 big blinds: risking 20 big blinds to win the blinds
    is a rule of the shove-or-fold game, not of this one (:meth:`HeadsUpAgent._open_short`).

A re-raise that is not all-in is answered on two prices.
    With 20 big blinds or fewer the parent prices the call of the re-raise and then shoves, which
    after a small open is a shove with every hand. Here the shove needs the equity that a called
    shove pays for, and a hand without it calls on the call's own price or folds
    (:meth:`HeadsUpAgent._facing_reraise_short`).

A shove over a raise and a re-raise is called tightly.
    The parent gives every shove that follows a raise the best tenth of hands. A cold shove over
    two raises is given the best 4%, and each seat that can still call asks for more equity
    (:meth:`HeadsUpAgent._facing_cold_shove`).

No raise on the river as a bluff.
    The parent's river strategy mixes raises with hands that have little equity. When it picks a
    raise with less than half the pot's equity, the decision is made on the price instead
    (:meth:`HeadsUpAgent._river_cfr`).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt

from . import _core
from .agent import OPEN_BY_BEHIND, OPEN_HU, PUSHFOLD_MAX_BB, MicroAgent
from .cards import class_combos, class_index
from .engine import CALL, CHECK, FOLD, Action, ActionKind, Observation, Street
from .equity import Range

__all__ = ["HeadsUpAgent", "OpponentModel", "callable_view"]

History = Sequence[tuple[int, int, int, int]]  # (street, seat, kind, amount), as in Observation.history

_RAISE = int(ActionKind.RAISE)
_CALL = int(ActionKind.CALL)
_FOLD = int(ActionKind.FOLD)

SHORT_BB = 25.0  # at or below this effective stack a re-raise is a shove
REALISATION_IP = 0.92  # share of preflop equity realised when calling in position
REALISATION_OOP = 0.76  # ... and out of position
RERAISE_EQUITY = 0.60  # re-raise for value at this equity against the raiser's range
JAM_OVERSIZE_BB = 16.0  # a preflop raise to at least this many big blinds is treated as a shove
SHOVE_GAME_ROUNDS = 40  # rounds of fictitious play in HeadsUpAgent._shove_game
COMMITTED = 0.33  # with this share of its stack in the pot a seat does not fold: a call reaching it is a shove or fold
COMMIT_EQUITY = 0.50  # equity for that shove against a seat that re-raises as often as the prior says ...
COMMIT_EQUITY_MIN = 0.40  # ... down to this against one that re-raises far more: more of its hands fold to the shove
COMMIT_EQUITY_SLOPE = 0.25  # equity dropped per unit of re-raise frequency above the prior
SHORT_OPEN_MIN_BB = 10.0  # at or below this the small blind only shoves or folds, as the parent does
SHORT_OPEN_STRONG = 0.10  # the best share of hands raise small at any short depth: they want a call
SHORT_JAM_MAX_BB = 15.0  # with two or more seats still to act, a first-in shove above this depth is a small raise
COLD_SHOVE_RANGE = 0.04  # the share of hands that shove over a raise and a re-raise
RIVER_RAISE_EQUITY = 0.50  # at a table with more seats, a river raise needs this equity: no raise as a bluff
MARGIN_FLOP = 0.04  # extra equity needed to call a flop bet: more bets may follow
MARGIN_TURN = 0.02
MARGIN_STACK = 0.02  # extra equity needed to call half the stack or more
SHAPE_BINS = 5  # the content of a bet or a raise is learned per fifth of the range
SHAPE_WEIGHT = 12.0  # weight of the assumed content, in bets or raises whose hand was shown
SLOWPLAY = 0.3  # a hand strong enough to bet every time is still checked this often
OFF_RANGE = 0.05  # a hand outside the range read from the preflop line keeps this weight, against 1 for one inside;
# the hands weaker than the range keep at most this share of it between them
VALUE_RAISE = 0.75  # raise a postflop bet at this equity against the range that made it


def callable_view(obs: Observation) -> Observation:
    """``obs`` with every bet capped at what the acting seat can match.

    ``Observation.pot`` counts an all-in in full, including the part a shorter stack cannot call
    and the bettor gets back. Pot odds taken from it make calling a covering shove look far
    cheaper than it is.
    """
    limit = obs.bet + obs.stack
    excess = sum(max(0, b - limit) for b in obs.bets)
    if excess == 0:
        return obs
    return replace(obs, pot=obs.pot - excess, bets=tuple(min(b, limit) for b in obs.bets))


def last_two_view(obs: Observation) -> Observation | None:
    """``obs`` as a two-seat table, when it has more seats and only two of them still hold chips; else ``None``.

    A seat that has busted keeps its chair (Chipzen protocol 5.9): it has no chips and is not in
    the hand. Between the two seats left the small blind acts first before the flop and last
    after it, so the hand is a heads-up hand in all but its seat numbers. The two seats become
    seats 0 and 1 in table order, and the button is the seat that acted first before the flop,
    which is the acting seat when nobody has acted yet. A third seat that folded this hand, or
    is all-in, is still a player: the table is then not read as two seats.
    """
    live = [i for i, chips in enumerate(obs.stacks) if chips > 0 or obs.in_hand[i]]
    if len(obs.stacks) == 2 or len(live) != 2 or obs.seat not in live:
        return None
    index = {seat: k for k, seat in enumerate(live)}
    history = tuple((st, index[seat], kind, amount) for st, seat, kind, amount in obs.history if seat in index)
    hero = index[obs.seat]
    return replace(
        obs,
        seat=hero,
        stacks=tuple(obs.stacks[i] for i in live),
        bets=tuple(obs.bets[i] for i in live),
        in_hand=tuple(obs.in_hand[i] for i in live),
        button=next((seat for st, seat, _kind, _amount in history if st == 0), hero),
        n_in_hand=sum(obs.in_hand[i] for i in live),
        history=history,
    )


class OpponentModel:
    """Smoothed frequencies of one heads-up opponent, updated once per finished hand.

    Each statistic is ``(prior_mean * prior_weight + hits) / (prior_weight + opportunities)``:
    with no data it is the prior, and the prior fades as hands accumulate.
    """

    # statistic: (prior mean, prior weight in opportunities)
    PRIORS: dict[str, tuple[float, float]] = {
        "sb_open": (0.70, 8.0),  # raises first in from the small blind
        "sb_limp": (0.12, 8.0),  # limps first in from the small blind
        "bb_fold": (0.35, 8.0),  # folds the big blind to an open
        "bb_3bet": (0.12, 10.0),  # re-raises an open, shoves included
        "bb_jam_deep": (0.03, 12.0),  # shoves over an open with more than 25 big blinds
        "bb_jam_short": (0.15, 8.0),  # shoves over an open with 25 big blinds or fewer
        "fold_to_3bet": (0.50, 6.0),  # folds its open to a re-raise
        "fold_to_jam": (0.50, 6.0),  # folds its open to a shove; the agent replaces the mean by the price
        "bet": (0.50, 5.0),  # bets postflop when first to act or checked to
        "raise": (0.12, 5.0),  # raises a postflop bet
        "fold_to_bet": (0.42, 5.0),  # folds to a postflop bet or raise
    }

    def __init__(self) -> None:
        self.hits: dict[str, float] = dict.fromkeys(self.PRIORS, 0.0)
        self.seen: dict[str, float] = dict.fromkeys(self.PRIORS, 0.0)
        # Postflop bets and raises whose hand was shown, counted by where the hand stood in the range.
        self.shown: dict[str, list[float]] = {"bet": [0.0] * SHAPE_BINS, "raise": [0.0] * SHAPE_BINS}
        self.hands = 0

    def rate(self, stat: str, mean: float | None = None) -> float:
        """The smoothed frequency; ``mean`` replaces the prior mean when the spot implies a better one."""
        prior, weight = self.PRIORS[stat]
        return ((prior if mean is None else mean) * weight + self.hits[stat]) / (weight + self.seen[stat])

    def observe_shown(self, kind: str, standing: float) -> None:
        """Count a ``kind`` ("bet" or "raise") made with a hand that beat ``standing`` of the range it came from."""
        self.shown[kind][min(SHAPE_BINS - 1, max(0, int(standing * SHAPE_BINS)))] += 1.0

    def content(self, kind: str, assumed: Sequence[float]) -> list[float]:
        """Per fifth of the range, weakest first: the share of this opponent's bets found there over the assumed share.

        ``assumed`` is the share of its bets (or raises) expected from each fifth before any hand is
        shown. Shown hands move each share as counts move a frequency, so every factor starts at 1.
        """
        counts = self.shown[kind]
        n = sum(counts)
        return [
            (SHAPE_WEIGHT * a + c) / ((SHAPE_WEIGHT + n) * a) if a > 0.0 else 1.0
            for a, c in zip(assumed, counts, strict=True)
        ]

    def _count(self, stat: str, hit: bool) -> None:
        self.seen[stat] += 1.0
        if hit:
            self.hits[stat] += 1.0

    def observe_hand(self, history: History, hero: int, button: int, big_blind: int, effective_stack: int) -> None:
        """Count one finished heads-up hand. ``history`` is every action; ``button`` posted the small blind."""
        if big_blind <= 0:
            return
        self.hands += 1
        villain = 1 - hero
        shove_size = min(JAM_OVERSIZE_BB * big_blind, 0.8 * effective_stack)
        pre = [(seat, kind, amount) for st, seat, kind, amount in history if st == 0]
        if pre:
            seat, kind, amount = pre[0]
            jam = kind == _RAISE and amount >= shove_size
            if seat == villain and button == villain and not jam:
                self._count("sb_open", kind == _RAISE)
                self._count("sb_limp", kind == _CALL)
                if kind == _RAISE and len(pre) > 2 and pre[1][:2] == (hero, _RAISE):
                    self._count("fold_to_3bet", pre[2][1] == _FOLD)
                    if pre[1][2] >= shove_size:
                        self._count("fold_to_jam", pre[2][1] == _FOLD)
            elif seat == hero and button == hero and kind == _RAISE and not jam and len(pre) > 1:
                _s, reply, reply_amount = pre[1]
                self._count("bb_fold", reply == _FOLD)
                self._count("bb_3bet", reply == _RAISE)
                short = effective_stack <= SHORT_BB * big_blind
                self._count("bb_jam_short" if short else "bb_jam_deep", reply == _RAISE and reply_amount >= shove_size)
        for street in (1, 2, 3):
            bettor = -1  # seat whose bet or raise is outstanding
            for st, seat, kind, _amount in history:
                if st != street:
                    continue
                if seat == villain:
                    if bettor == hero:
                        self._count("fold_to_bet", kind == _FOLD)
                        self._count("raise", kind == _RAISE)
                    elif bettor == -1:
                        self._count("bet", kind == _RAISE)
                if kind == _RAISE:
                    bettor = seat


@dataclass(slots=True)
class Reading:
    """The opponent's possible hands after its actions this hand; see :meth:`HeadsUpAgent._reading`."""

    hands: npt.NDArray[np.intp]  # rows of ``HeadsUpAgent._hands``
    weights: npt.NDArray[np.float64]  # how likely each is, up to a constant
    marks: list[tuple[str, float]]  # for a shown hand: each bet or raise it made and where the hand stood


class HeadsUpAgent(MicroAgent):
    """See the module docstring. Feed finished hands to :meth:`observe_hand` to adapt to the opponent."""

    name = "micro-hu"

    def __init__(self, seed: int = 0, **kwargs: object) -> None:
        super().__init__(seed, **kwargs)  # type: ignore[arg-type]
        self.model = OpponentModel()
        self._slices: dict[tuple[int, int], tuple[_core.CompiledRange, npt.NDArray[np.float64]]] = {}
        self._floors: dict[tuple[int, int], npt.NDArray[np.float64]] = {}
        self._combos = np.array([len(class_combos(c)) for c in range(len(self.tb.rank_hu))], dtype=np.float64)
        self._cond_equity: npt.NDArray[np.float64] = self.tb.cond * self.tb.class_equity  # row: hero class
        self._shove_folds: dict[tuple[int, ...], float] = {}
        self._bands: dict[tuple[int, int], npt.NDArray[np.float64]] = {}
        pairs = [(c, pair) for c in range(len(self.tb.rank_hu)) for pair in class_combos(c)]
        self._hands = np.asarray([pair for _c, pair in pairs], dtype=np.int32)  # every two-card hand
        self._hand_class = np.asarray([c for c, _pair in pairs], dtype=np.intp)
        self._hand_row = {(min(pair), max(pair)): row for row, (_c, pair) in enumerate(pairs)}
        self._holds = np.zeros((52, len(pairs)), dtype=bool)  # row: card; column: hand containing it
        for column in (0, 1):
            self._holds[self._hands[:, column], np.arange(len(pairs))] = True

    def new_opponent(self) -> None:
        """Forget what was learned; call when the seat across the table changes."""
        self.model = OpponentModel()

    def observe_hand(
        self,
        history: History,
        hero: int,
        button: int,
        big_blind: int,
        effective_stack: int,
        hole: Sequence[int] = (),
        board: Sequence[int] = (),
        shown: Sequence[int] = (),
    ) -> None:
        """Count a finished hand. With our ``hole`` cards, the ``board`` and the opponent's ``shown`` cards,
        each bet and raise the opponent made after the flop is also counted by how strong its hand was."""
        if len(hole) == 2 and len(shown) == 2 and len(board) >= 3:
            for kind, standing in self._reading(history, hero, button, hole, board, shown).marks:
                self.model.observe_shown(kind, standing)
        self.model.observe_hand(history, hero, button, big_blind, effective_stack)

    # ------------------------------------------------------------------
    # ranges
    # ------------------------------------------------------------------
    def _slice(self, lo: float, hi: float) -> tuple[_core.CompiledRange, npt.NDArray[np.float64]]:
        """Hands ranked between the top ``lo`` and the top ``hi`` fraction, on a 5% grid."""
        a = max(0, min(19, round(lo * 20)))
        b = max(a + 1, min(20, round(hi * 20)))
        found = self._slices.get((a, b))
        if found is None:
            order = [int(x) for x in self.tb.order_hu]
            weights = Range.top_fraction(order, b / 20).weights - Range.top_fraction(order, a / 20).weights
            weights = np.clip(weights, 0.0, 1.0)
            found = (Range(weights).compile(), weights)
            self._slices[(a, b)] = found
        return found

    def _floor(self, lo: float, hi: float) -> npt.NDArray[np.float64]:
        """Per class, the weight a hand outside the slice from ``lo`` to ``hi`` keeps in a reading.

        Each keeps ``OFF_RANGE``, a twentieth of a hand inside: a stronger hand was played more
        slowly than the frequencies say (only a limp or a call leaves such hands out), a weaker one
        more loosely. The weaker hands are held to a twentieth of the range between them as
        well, which matters when the range is narrow: at a twentieth each they would be half of
        a range of 5% of hands, and a hand would read as a favourite against a seat that has
        raised twice before the flop.
        """
        a = max(0, min(19, round(lo * 20)))
        b = max(a + 1, min(20, round(hi * 20)))
        found = self._floors.get((a, b))
        if found is None:
            stronger = Range.top_fraction([int(x) for x in self.tb.order_hu], a / 20).weights
            weaker = OFF_RANGE * min(1.0, (b - a) / (20 - b)) if b < 20 else 0.0
            found = OFF_RANGE * stronger + weaker * (1.0 - stronger)
            self._floors[(a, b)] = found
        return found

    def _villain_slice(self, history: History, hero: int, button: int) -> tuple[float, float]:
        """The opponent's preflop range as a slice of the ranking, from its line this hand."""
        m = self.model
        villain = 1 - hero
        pre = [(seat, kind) for st, seat, kind, _a in history if st == 0]
        villain_raises = sum(1 for seat, kind in pre if seat == villain and kind == _RAISE)
        hero_raises = sum(1 for seat, kind in pre if seat == hero and kind == _RAISE)
        open_rate = min(1.0, max(0.15, m.rate("sb_open")))
        if button == villain:  # the opponent was the small blind
            if pre and pre[0] == (villain, _CALL):  # it limped
                if villain_raises:
                    return 0.0, 0.08
                top = min(0.9, open_rate)
                return top, min(1.0, top + max(0.1, m.rate("sb_limp")) * (0.7 if hero_raises else 1.0))
            if villain_raises >= 2:
                return 0.0, 0.05
            if hero_raises:
                return 0.0, max(0.1, open_rate * (1.0 - m.rate("fold_to_3bet")))  # called a re-raise
            return 0.0, open_rate
        three = min(0.6, max(0.03, m.rate("bb_3bet")))
        if villain_raises >= 2:
            return 0.0, 0.05
        if villain_raises == 1:
            return 0.0, three
        if hero_raises == 0:
            return 0.0, 1.0  # checked its option
        return three, max(three + 0.1, 1.0 - m.rate("bb_fold"))  # called an open

    # ------------------------------------------------------------------
    # entry point
    # ------------------------------------------------------------------
    def act(self, obs: Observation) -> Action:
        if len(obs.stacks) != 2:
            two = None if obs.payouts else last_two_view(obs)
            if two is None:
                return self._act_table(obs)
            obs = two  # the last two seats of a larger table play a heads-up hand
        t0 = time.perf_counter_ns()
        self.decisions += 1
        obs = callable_view(obs)
        if obs.street != Street.PREFLOP:
            action = self._postflop_hu(obs, t0)
        elif any(st == 0 and seat == obs.seat and kind == _RAISE for st, seat, kind, _a in obs.history):
            action = self._facing_reraise(obs)
        elif self._is_short_reply(obs):
            action = self._facing_open_short(obs)
        elif self._is_short_open(obs):
            action = self._open_short(obs)
        elif self._is_deep_reply(obs):
            action = self._facing_open_deep(obs, t0)
        else:
            action = self._preflop(obs, t0)
        self.last_latency_ns = time.perf_counter_ns() - t0
        return action

    # ------------------------------------------------------------------
    # preflop: our raise was re-raised
    # ------------------------------------------------------------------
    def _facing_reraise(self, obs: Observation) -> Action:
        m = self.model
        bb = obs.big_blind
        villain = 1 - obs.seat
        cls = class_index(obs.hole[0], obs.hole[1])
        eff_bb = obs.effective_stack / bb
        raises = [(seat, amount) for st, seat, kind, amount in obs.history if st == 0 and kind == _RAISE]
        on_button = obs.button == obs.seat
        all_in = obs.stacks[villain] == 0 or obs.to_call >= obs.stack
        shove = all_in or raises[-1][1] >= JAM_OVERSIZE_BB * bb
        opened = on_button and raises[0][0] == obs.seat and len(raises) == 2
        if not opened:
            fraction = 0.05  # a limp-raise, or a raise over our re-raise
        elif shove:
            fraction = max(0.03, m.rate("bb_jam_short" if eff_bb <= SHORT_BB else "bb_jam_deep"))
        else:
            fraction = min(0.6, max(0.04, m.rate("bb_3bet")))
        eq = self.tb.equity_vs_class_range(cls, self._slice(0.0, fraction)[1])
        need = obs.to_call / (obs.pot + obs.to_call)
        if all_in:
            # Heads-up to the last chip, chips are equity: call whenever the price is there.
            return CALL if eq >= need + 0.01 else FOLD

        short = eff_bb <= SHORT_BB
        if obs.can_raise and eq >= (RERAISE_EQUITY - 0.04 if short else RERAISE_EQUITY):
            if short or shove:
                return self._shove(obs)
            action = self._raise_multiple(obs, 2.6 if on_button else 3.3)
            # A raise that puts in a third of the stack leaves no room to fold: shove instead.
            return self._shove(obs) if action.amount - obs.bet >= COMMITTED * obs.stack else action
        if eq * (REALISATION_IP if on_button else REALISATION_OOP) >= need:
            # Commitment is measured on the stack the hand began with, chips already in included.
            if obs.bet + obs.to_call >= COMMITTED * (obs.stack + obs.bet):  # calling commits the stack: shove or fold
                often = fraction - OpponentModel.PRIORS["bb_3bet"][0]
                bar = min(COMMIT_EQUITY, max(COMMIT_EQUITY_MIN, COMMIT_EQUITY - COMMIT_EQUITY_SLOPE * often))
                return self._shove(obs) if eq >= bar else FOLD
            return CALL
        return FOLD

    # ------------------------------------------------------------------
    # preflop: first in from the small blind with a short stack
    # ------------------------------------------------------------------
    @staticmethod
    def _is_short_open(obs: Observation) -> bool:
        """Preflop, first in (nobody has called or raised), with more than 10 and at most 20 big blinds."""
        entered = any(st == 0 and kind in (_CALL, _RAISE) for st, _s, kind, _a in obs.history)
        first_in = obs.to_call > 0 and not entered
        if len(obs.stacks) == 2:
            # microholdem's engine counts an ante in the bet; Chipzen leaves it out.
            first_in = first_in and obs.bet in (obs.small_blind, obs.small_blind + obs.ante)
        bb = obs.big_blind
        return first_in and obs.can_raise and SHORT_OPEN_MIN_BB * bb < obs.effective_stack <= PUSHFOLD_MAX_BB * bb

    def _open_short(self, obs: Observation) -> Action:
        """Shove what the solved game shoves; raise small with the rest of the opening range.

        The parent folds every hand the shove-or-fold solution does not shove. Those hands are
        too weak to shove 10 to 20 big blinds but not to raise two, so they open small, and the
        strongest hands open small as well so that a small raise is not always a weak one.

        Against one seat that is the whole rule. With two or more seats still to act, the
        opening range is the parent's for that many seats, and above 15 big blinds the hands the
        solved game shoves raise small as well.
        """
        cls = class_index(obs.hole[0], obs.hole[1])
        behind = obs.n_in_hand - 1
        if behind == 1:
            rank, opening = float(self.tb.rank_hu[cls]), OPEN_HU
        else:
            rank, opening = float(self.tb.rank_multi[cls]), OPEN_BY_BEHIND[min(7, behind)]
        eff_bb = obs.effective_stack / obs.big_blind
        small = self._clamp_raise(obs, max(2 * obs.big_blind, obs.min_raise_to))
        if rank <= SHORT_OPEN_STRONG * opening / OPEN_HU:
            return small
        if self.rng.random() < self.tb.pushfold_jam(eff_bb, cls, behind + 1):
            return self._shove(obs) if behind == 1 or eff_bb <= SHORT_JAM_MAX_BB else small
        return small if rank <= opening else FOLD

    # ------------------------------------------------------------------
    # preflop: a raise we have not answered yet, with a short stack
    # ------------------------------------------------------------------
    @staticmethod
    def _is_short_reply(obs: Observation) -> bool:
        """Preflop, facing a raise that is not all-in, at the depth where the parent only shoves or folds."""
        villain = 1 - obs.seat
        raised = any(st == 0 and seat == villain and kind == _RAISE for st, seat, kind, _a in obs.history)
        all_in = obs.stacks[villain] == 0 or obs.to_call >= obs.stack
        return raised and not all_in and obs.effective_stack <= PUSHFOLD_MAX_BB * obs.big_blind

    def _band(self, lo: float, hi: float) -> npt.NDArray[np.float64]:
        """Class weights of the hands ranked between the top ``lo`` and the top ``hi`` fraction, to 0.5%."""
        key = (round(200 * lo), round(200 * hi))
        found = self._bands.get(key)
        if found is None:
            order = [int(x) for x in self.tb.order_hu]
            top = Range.top_fraction(order, key[1] / 200).weights
            found = self._bands[key] = np.clip(top - Range.top_fraction(order, key[0] / 200).weights, 0.0, 1.0)
        return found

    def _reply_values(
        self, obs: Observation, opens: npt.NDArray[np.float64], callers: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Chips won by shoving and by calling with each of the 169 classes; folding is worth zero.

        ``opens`` is the raiser's range and ``callers`` the part of it that calls a shove, both as
        class weights. A shove wins the pot when the raiser folds and otherwise plays for both
        effective stacks; how often it is called, and by what, allows for the cards we hold. A call
        is worth the hand's equity against the whole range, discounted for playing the hand out,
        and is not offered when it would commit the stack.
        """
        effective = obs.effective_stack
        risk = effective - obs.bet  # chips a called shove adds to the pot
        cond = self.tb.cond
        mass_open = cond @ opens
        mass_call = cond @ callers
        p_call = mass_call / mass_open
        eq_called = np.divide(
            self._cond_equity @ callers, mass_call, out=np.full_like(mass_call, 0.5), where=mass_call > 0
        )
        shove = (1.0 - p_call) * obs.pot + p_call * (eq_called * 2 * effective - risk)
        call = np.zeros_like(shove)
        if obs.to_call < COMMITTED * obs.stack:
            realisation = REALISATION_IP if obs.button == obs.seat else REALISATION_OOP
            eq_open = (self._cond_equity @ opens) / mass_open
            call = eq_open * realisation * (obs.pot + obs.to_call) - obs.to_call
        return shove, call

    def _shove_game(self, obs: Observation, opens: npt.NDArray[np.float64]) -> float:
        """Share of its opening range the raiser folds to a shove when both sides play the spot well.

        Fictitious play on the zero-sum game left once the open is made: we shove the hands for
        which :meth:`_reply_values` prefers it, the raiser calls with the hands that have the pot
        odds against the hands we shove, and each side replies to the other's average so far.
        """
        villain = 1 - obs.seat
        effective = obs.effective_stack
        need = (effective - obs.bets[villain]) / (2.0 * effective)
        cond = self.tb.cond
        shoves = np.full_like(opens, 0.5)
        callers = opens.copy()
        for n in range(2, SHOVE_GAME_ROUNDS + 2):
            shove, call = self._reply_values(obs, opens, callers)
            mass = cond @ shoves
            eq_raiser = np.divide(self._cond_equity @ shoves, mass, out=np.full_like(mass, 0.5), where=mass > 0)
            shoves += ((shove > np.maximum(call, 0.0)) - shoves) / n
            callers += (opens * (eq_raiser >= need) - callers) / n
        return 1.0 - float((callers * self._combos).sum() / (opens * self._combos).sum())

    def _fold_to_shove(self, obs: Observation, lo: float, hi: float) -> float:
        """How often the raiser folds to a shove: the well-played rate, moved by what it has done.

        With no shoves seen this is the fold rate of :meth:`_shove_game`, so a shorter stack,
        which lays the raiser a better price, is called more often. Each shove this opponent
        answers moves the rate towards its own frequency.
        """
        villain = 1 - obs.seat
        effective = obs.effective_stack
        if obs.bets[villain] >= COMMITTED * effective:
            return 0.0
        bb = obs.big_blind
        key = (
            round(2 * effective / bb),
            round(4 * obs.bets[villain] / bb),
            round(100 * lo),
            round(100 * hi),
            int(obs.button == obs.seat),
        )
        found = self._shove_folds.get(key)
        if found is None:
            found = self._shove_folds[key] = self._shove_game(obs, self._band(lo, hi))
        return self.model.rate("fold_to_jam", mean=found)

    def _facing_open_short(self, obs: Observation) -> Action:
        """Fold, call or shove against a raise, whichever :meth:`_reply_values` makes worth most.

        The raiser holds its opening range, folds to a shove at the rate of :meth:`_fold_to_shove`
        and calls with the best of the range.
        """
        cls = class_index(obs.hole[0], obs.hole[1])
        lo, hi = self._villain_slice(obs.history, obs.seat, obs.button)
        fold = self._fold_to_shove(obs, lo, hi)
        shove, call = self._reply_values(obs, self._band(lo, hi), self._band(lo, lo + (hi - lo) * (1.0 - fold)))
        if obs.can_raise and shove[cls] > max(call[cls], 0.0):
            return self._shove(obs)
        return CALL if call[cls] > 0.0 else FOLD

    # ------------------------------------------------------------------
    # preflop: the small blind's opening raise, above the short-stack depth
    # ------------------------------------------------------------------
    @staticmethod
    def _is_deep_reply(obs: Observation) -> bool:
        """Preflop in the big blind, facing the small blind's first raise, with more than 20 big blinds.

        A raise that is all-in, or large enough to count as a shove, is left to the parent.
        """
        villain = 1 - obs.seat
        bb = obs.big_blind
        pre = [(seat, kind) for st, seat, kind, _a in obs.history if st == 0]
        return (
            pre == [(villain, _RAISE)]
            and obs.button == villain
            and 0 < obs.to_call < obs.stack
            and obs.stacks[villain] > 0
            and obs.bets[villain] < JAM_OVERSIZE_BB * bb
            and obs.effective_stack > PUSHFOLD_MAX_BB * bb
        )

    def _facing_open_deep(self, obs: Observation, t0: int) -> Action:
        """Re-raise what the parent re-raises; call with every other hand that has the price.

        The raiser holds the top share of hands that this opponent has opened, so a seat that
        seldom raises is given a strong range and called tightly. The call is out of position:
        the hand's equity against that range is discounted before it is compared with the pot odds.
        """
        action = self._preflop(obs, t0)
        if action.kind == ActionKind.RAISE:
            return action
        cls = class_index(obs.hole[0], obs.hole[1])
        lo, hi = self._villain_slice(obs.history, obs.seat, obs.button)
        eq = self.tb.equity_vs_class_range(cls, self._band(lo, hi))
        need = obs.to_call / (obs.pot + obs.to_call)
        return CALL if eq * REALISATION_OOP >= need else FOLD

    # ------------------------------------------------------------------
    # tables with more than two seats
    # ------------------------------------------------------------------
    def _act_table(self, obs: Observation) -> Action:
        """The parent's play, with a short stack's opens, a re-raise at that depth and a cold shove decided here.

        With a payout structure every decision is the parent's, which values them in prize money.
        """
        if obs.payouts or obs.street != Street.PREFLOP:
            return super().act(obs)  # postflop the parent decides; its river raises pass through _river_cfr
        t0 = time.perf_counter_ns()
        self.decisions += 1
        if self._is_short_open(obs):
            action = self._open_short(obs)
        elif self._is_cold_shove(obs):
            action = self._facing_cold_shove(obs)
        elif self._is_short_reraise(obs):
            action = self._facing_reraise_short(obs)
        else:
            action = self._preflop(obs, t0)
        self.last_latency_ns = time.perf_counter_ns() - t0
        return action

    @staticmethod
    def _is_cold_shove(obs: Observation) -> bool:
        """Preflop, facing an all-in that is the third raise or later, over a re-raise that was not ours.

        We may have made the first raise. A shove that answers our own re-raise is left to the parent.
        """
        raises = [seat for st, seat, kind, _a in obs.history if st == 0 and kind == _RAISE]
        allin = obs.to_call > 0 and (obs.stacks[raises[-1]] == 0 or obs.to_call >= obs.stack) if raises else False
        return len(raises) >= 3 and allin and obs.seat not in raises[1:]

    def _facing_cold_shove(self, obs: Observation) -> Action:
        """Call a shove over a raise and a re-raise on its price against the best 4% of hands.

        Every other seat that is still in and has chips can call behind us with a hand that
        re-raised: each one adds two points to the equity needed, as the parent adds for seats
        that have not acted. A hand well ahead of the shoving range shoves over it to play one opponent.
        """
        cls = class_index(obs.hole[0], obs.hole[1])
        shover = [seat for st, seat, kind, _a in obs.history if st == 0 and kind == _RAISE][-1]
        live = sum(
            1 for i, stack in enumerate(obs.stacks) if obs.in_hand[i] and stack > 0 and i not in (obs.seat, shover)
        )
        eq = self.tb.equity_vs_class_range(cls, self._class_range(COLD_SHOVE_RANGE))
        if eq <= obs.to_call / (obs.pot + obs.to_call) + 0.02 * live:
            return FOLD
        if live and obs.can_raise and obs.stack > obs.to_call and eq > 0.55:
            return self._shove(obs)
        return CALL

    @staticmethod
    def _is_short_reraise(obs: Observation) -> bool:
        """Preflop with 20 big blinds or fewer, facing a second raise or later that is not all-in."""
        raises = [seat for st, seat, kind, _a in obs.history if st == 0 and kind == _RAISE]
        return (
            len(raises) >= 2
            and obs.can_raise
            and 0 < obs.to_call < obs.stack
            and obs.stacks[raises[-1]] > 0
            and obs.effective_stack <= PUSHFOLD_MAX_BB * obs.big_blind
        )

    def _facing_reraise_short(self, obs: Observation) -> Action:
        """Answer a re-raise by two prices: the stack's for a shove, the call's for a call.

        The parent takes the price of calling the re-raise and then shoves. A raise to two big
        blinds that is re-raised to four is offered better than four to one on that call, so
        every hand that opened would shove 20 big blinds. The price for a shove is the one it gets
        when the re-raiser calls it: the chips still to go in against the pot with both stacks in
        it. A hand without that price calls when the call has its own, with the discount for
        playing the hand out, unless the call would put a third of the stack in the pot, where
        folding later is not possible. The re-raiser holds the best tenth of hands, the best 4%
        when its raise is the third or later, and each other seat that can still act adds two
        points to either price.
        """
        cls = class_index(obs.hole[0], obs.hole[1])
        raises = [seat for st, seat, kind, _a in obs.history if st == 0 and kind == _RAISE]
        raiser = raises[-1]
        stack = min(obs.stack + obs.bet, obs.stacks[raiser] + obs.bets[raiser])  # what the two can play for
        need = (stack - obs.bet) / (obs.pot - obs.bet - obs.bets[raiser] + 2 * stack)
        others = [i for i, chips in enumerate(obs.stacks) if obs.in_hand[i] and i not in (obs.seat, raiser)]
        margin = 0.02 * sum(1 for i in others if obs.stacks[i] > 0)
        eq = self.tb.equity_vs_class_range(cls, self._class_range(0.10 if len(raises) == 2 else COLD_SHOVE_RANGE))
        if eq > need + margin:
            return self._shove(obs)
        if obs.bet + obs.to_call >= COMMITTED * (obs.stack + obs.bet):
            return FOLD
        seats = len(obs.stacks)
        last = all((obs.seat - obs.button - 1) % seats > (i - obs.button - 1) % seats for i in (raiser, *others))
        realisation = REALISATION_IP if last else REALISATION_OOP
        return CALL if eq * realisation >= obs.to_call / (obs.pot + obs.to_call) + margin else FOLD

    def _river_cfr(self, obs: Observation, eq: float) -> Action | None:
        """The parent's river strategy, less the raises it makes as bluffs.

        ``None`` hands the decision to the parent's thresholds, which fold or call on the price.
        """
        action = super()._river_cfr(obs, eq)
        bluff = action is not None and action.kind == ActionKind.RAISE and obs.to_call > 0 and eq < RIVER_RAISE_EQUITY
        return None if bluff and not obs.payouts else action

    # ------------------------------------------------------------------
    # postflop
    # ------------------------------------------------------------------
    def _odds(
        self, kind: str, below: npt.NDArray[np.float64], tied: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """How often the opponent bets (``kind`` "bet") or raises a bet ("raise") with each hand.

        ``below`` is the share of its range a hand beats and ``tied`` the share it ties with, itself
        included (:meth:`_standings`). Until hands are shown, a seat that bets with frequency ``a``
        is taken to bet the top ``a * (1 - bluffs)`` of its range every time and anything weaker
        with one fixed probability. Hands that tie across that line bet every time for the part of
        them above it: taken whole at their middle, a large tie at the top of a range (the usual
        case once a raise has cut the range down) falls below the line and is never a value hand.
        Each fifth of the range is then scaled by :meth:`OpponentModel.content`: up where this
        opponent's shown bets have come from, down where they have not.
        """
        m = self.model
        if kind == "bet":
            rate = min(0.95, max(0.08, m.rate("bet")))
            value = rate * (1.0 - min(0.5, 0.10 + 0.45 * rate))
        else:
            rate = min(0.6, max(0.03, m.rate("raise")))
            value = rate * 0.8
        bluff = (rate - value) / (1.0 - value)
        edges = np.linspace(0.0, 1.0, SHAPE_BINS + 1)
        always = np.clip(edges[1:] - np.maximum(edges[:-1], 1.0 - value), 0.0, None)  # part of each fifth always bet
        assumed = (always + (1.0 / SHAPE_BINS - always) * bluff) / rate
        factor = np.asarray(m.content(kind, assumed.tolist()))
        fifth = np.minimum(SHAPE_BINS - 1, ((below + 0.5 * tied) * SHAPE_BINS).astype(np.intp))
        always = self._above(below, tied, 1.0 - value)
        odds: npt.NDArray[np.float64] = np.minimum(1.0, (bluff + (1.0 - bluff) * always) * factor[fifth])
        return odds

    @staticmethod
    def _above(below: npt.NDArray[np.float64], tied: npt.NDArray[np.float64], line: float) -> npt.NDArray[np.float64]:
        """The part of each hand's tie that stands above ``line``, from 0 to 1."""
        part: npt.NDArray[np.float64] = np.clip((below + tied - line) / np.maximum(tied, 1e-12), 0.0, 1.0)
        return part

    @staticmethod
    def _standings(
        weights: npt.NDArray[np.float64], groups: npt.NDArray[np.intp]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """For each hand, the share of the weighted range it beats and the share it ties with, itself included.

        ``groups`` numbers the hands' ranks, weakest first. A hand's standing is the first plus half the second.
        """
        mass = np.bincount(groups, weights=weights)
        total = float(mass.sum())
        if total <= 0.0:
            return np.zeros(len(weights)), np.ones(len(weights))
        return ((np.cumsum(mass) - mass) / total)[groups], (mass / total)[groups]

    def _reading(
        self,
        history: History,
        hero: int,
        button: int,
        hole: Sequence[int],
        board: Sequence[int],
        shown: Sequence[int] = (),
    ) -> Reading:
        """The opponent's possible hands, weighted by what it did this hand.

        It starts with its preflop range (:meth:`_villain_slice`) less the cards in view. Hands
        outside that range are kept at a small weight (:meth:`_floor`): the range is a guess from
        frequencies, and an opponent that limps a strong hand or calls with one it would be expected
        to raise must stay possible, or no later action can bring the hand back. At each of its
        actions after the flop the hands are ordered by what they make on that street's board, and
        each is scaled by how often a hand standing there takes the action: a bet or raise by
        :meth:`_odds`, a check by the chance it does not bet, and a call of our bet drops the
        weakest hands, which would have folded. A draw therefore sits among the weak hands, where a
        bet with it is a bluff, and keeps its chance to improve when equity is taken against the
        result. ``shown`` is the opponent's hand when it was revealed: every bet and raise it made
        is then marked with where that hand stood.
        """
        lo, hi = self._villain_slice(history, hero, button)
        weights = np.maximum(self._slice(lo, hi)[1], self._floor(lo, hi))[self._hand_class]
        hands = np.flatnonzero(~self._holds[[*hole, *board]].any(axis=0))
        w = weights[hands]
        track = -1
        if shown:
            row = self._hand_row[(min(shown), max(shown))]
            at = int(np.searchsorted(hands, row))
            track = at if at < len(hands) and hands[at] == row else -1
        fold_rate = min(0.9, max(0.05, self.model.rate("fold_to_bet")))
        marks: list[tuple[str, float]] = []
        groups: npt.NDArray[np.intp] = np.zeros(0, dtype=np.intp)
        street = ranked = 0
        bettor = -1
        for st, seat, kind, _a in history:
            if st == 0:
                continue
            if st != street:
                if len(board) < 2 + st:
                    break
                street, bettor = st, -1
            if seat != hero:
                if ranked != street:
                    cards = np.empty((len(hands), 4 + street), dtype=np.int32)
                    cards[:, :2] = self._hands[hands]
                    cards[:, 2:] = board[: 2 + street]
                    groups = np.unique(_core.evaluate_batch(cards), return_inverse=True)[1]
                    ranked = street
                below, tied = self._standings(w, groups)
                scaled = w
                if kind == _RAISE:
                    which = "raise" if bettor == hero else "bet"
                    if track >= 0:
                        marks.append((which, float(below[track] + 0.5 * tied[track])))
                    scaled = w * self._odds(which, below, tied)
                elif kind == _CALL and bettor == hero:
                    scaled = w * self._above(below, tied, fold_rate)
                elif bettor == -1:  # checked with the option to bet
                    scaled = w * np.maximum(SLOWPLAY, 1.0 - self._odds("bet", below, tied))
                if scaled.any():
                    w = scaled
            if kind == _RAISE:
                bettor = seat
        return Reading(hands, w, marks)

    def _postflop_hu(self, obs: Observation, t0: int) -> Action:
        read = self._reading(obs.history, obs.seat, obs.button, obs.hole, obs.board)
        live = read.weights > 0.0
        villain = _core.CompiledRange(self._hands[read.hands[live]], read.weights[live])
        q = self._equity(obs, t0, [villain])  # equity against the opponent's range as it now stands
        fold_rate = self.model.rate("fold_to_bet")
        river = obs.street == Street.RIVER

        if obs.to_call == 0:
            if not obs.can_raise:
                return CHECK
            # Value: ahead of half the hands that call. A seat that rarely folds calls with more.
            if q >= min(0.80, max(0.56, 1.0 - (1.0 - fold_rate) / 2.0)):
                return self._bet_pot_fraction(obs, 0.75 if fold_rate < 0.30 else 0.62)
            # Bluff: a half-pot bet shows a profit once the opponent folds more than a third of the time.
            weak = q < (0.20 if river else 0.35)
            if weak and self.rng.random() < min(0.9, max(0.0, 3.0 * (fold_rate - 0.30))):
                return self._bet_pot_fraction(obs, 0.5)
            # A middling hand can take the pot too, more often the more the opponent folds.
            if not weak and not river and self.rng.random() < min(0.85, max(0.0, 2.5 * (fold_rate - 0.33))):
                return self._bet_pot_fraction(obs, 0.4)
            return CHECK

        need = obs.to_call / (obs.pot + obs.to_call)
        if obs.to_call >= obs.stack or obs.stacks[1 - obs.seat] == 0:
            # One of the two stacks is all-in, so no bet can follow this call: the price alone decides.
            return CALL if q >= need else FOLD
        if obs.can_raise and q >= VALUE_RAISE:
            action = self._raise_multiple(obs, 2.7)
            return self._shove(obs) if action.amount - obs.bet >= 0.45 * obs.stack else action
        margin = 0.0 if river else (MARGIN_FLOP if obs.street == Street.FLOP else MARGIN_TURN)
        if obs.to_call >= 0.5 * obs.stack:
            margin += MARGIN_STACK
        return CALL if q >= need + margin else FOLD
