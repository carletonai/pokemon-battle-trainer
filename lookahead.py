"""A look a few turns ahead for the Player in Gen 1 OU, played on pkmn/engine.

guess() turns what a player sees into whole battles: what it cannot see (the opponent's other
Pokémon and moves, its exact HP, how long sleep and confusion last, the luck) is drawn anew in
each. search() plays the network's likeliest actions in such battles for a few turns and asks the
network who is winning afterwards.
"""

from __future__ import annotations

import ctypes

import numpy as np

import fast_env
from fast_env import ACTIONS, ACTIVE, ASLEEP, BOOST, CHARGING, CONFUSED, CONVERTED, DATA, DISABLED
from fast_env import FEATURES, FOCUSENERGY, FORM, HERE, HP, LASTMOVE, LEECHSEED, LEVEL, LIGHTSCREEN
from fast_env import LOCKED, MAXHP, MIST, MOVE, PP, RECHARGE, REFLECT, RESTING, SPECIES, STAT
from fast_env import STATUS, SUBSTITUTE, TOKENS, TOXIC, TRAPPING, USED, ou_sets, ou_teams

LIB = ctypes.CDLL(str(HERE / "libfast_env.so"))
# where things sit in fast_env.c's Env: in the engine's battle at its start, then in the rest
SIZE, SIDE, ACTIVE_AT, ORDER_AT, TURN_AT, LAST_AT, SEED_AT = 624, 184, 144, 176, 368, 372, 376
SHOWN_AT, SHOWN, KIND_AT = 392, 104, 600
if LIB.fe_size() != SIZE:
    raise OSError("libfast_env.so does not fit fast_env.py: build it again")
DEPTH, WORLDS = 6, 8  # turns to look ahead, in this many guesses at what is hidden
LEAST, MOST = 0.03, 4  # the actions tried: those the network gives 3% or more, four at most
TEMPERATURE = 0.03  # how far the look moves the scores: by 1 for every 0.03 of value

NS, NM = len(fast_env.SPECIES_NAMES), len(fast_env.MOVE_NAMES)
_TYPE = {name: i for i, name in enumerate(fast_env._TYPES)}
TYPES = np.zeros(NS, np.uint8)
for _name, _types in DATA["types"].items():
    TYPES[fast_env._SPECIES[_name]] = _TYPE[_types[0]] | _TYPE[_types[-1]] << 4
FULL_PP = np.zeros(NM, np.int64)
for _name, _pp in DATA["pp"].items():
    FULL_PP[fast_env._MOVES[_name]] = _pp
SET_CHANCE, SET_MOVES = ou_sets()
SETS = SET_CHANCE.shape[1]
SET_HAS = np.zeros((NS, SETS, NM), bool)
SET_HAS[:, :, 0] = True
for _s, _j in zip(*np.nonzero(SET_CHANCE)):
    SET_HAS[_s, _j, SET_MOVES[_s, _j]] = True
TEAMS = None  # the teams people bring [teams, 6, 5], a species and its four moves: see teams()
_tables = None  # what guess() needs of them, worked out once
_fits = {}  # what an opponent has shown -> the teams that have it
STATUS_BYTE = np.array([0, 0, 8, 16, 32, 64, 136, 0])  # by STATUSES; sleep holds its turns left
STAGES = np.array([25, 28, 33, 40, 50, 66, 100, 150, 200, 250, 300, 350, 400])
CONFUSED_FOR = np.array([4, 4, 3, 2, 1]) / 14  # turns left 1..5, when nobody counted
FLAGS = [(CONFUSED, 7), (MIST, 8), (FOCUSENERGY, 9), (SUBSTITUTE, 10), (RECHARGE, 11)]
FLAGS += [(LEECHSEED, 13), (LIGHTSCREEN, 15), (REFLECT, 16)]  # a column and its volatiles bit


def teams() -> np.ndarray:
    """TEAMS, read from ou_teams() unless something set it before."""
    global TEAMS
    if TEAMS is None:
        mons = ou_teams().reshape(-1, 6, 24)
        TEAMS = np.concatenate([mons[:, :, 21:22], mons[:, :, 10:18:2]], -1)
    return TEAMS


def tables():
    """The teams' species [teams + 1, 6] and moves [teams + 1, 6, 4] with an empty team at the
    end, which Pokémon each has [teams, species], and the log of how often people use each."""
    global _tables
    if _tables is None:
        all_ = np.concatenate([teams(), np.zeros((1, 6, 5), np.uint8)]).astype(np.int64)
        has = np.zeros((len(all_) - 1, NS), bool)
        has[np.arange(len(has))[:, None], all_[:-1, :, 0]] = True
        with np.errstate(divide="ignore"):
            usage = np.log(np.bincount(all_[:-1, :, 0].ravel(), minlength=NS) + 0.0)
        usage[0] = -np.inf
        _tables = all_[:, :, 0], all_[:, :, 1:], has, usage
    return _tables


def fitting(species, moves, rng):
    """For each row of shown species [n, 6] and moves [n, 6, 4], a team people bring that has
    those Pokémon, with those moves if any team does: its index, or -1 when none has them."""
    t_species, t_moves, t_has, _ = tables()
    out = np.full(len(species), -1)
    for i in range(len(species)):
        key = species[i].tobytes() + moves[i].tobytes()
        found = _fits.get(key)
        if found is None:
            found = np.flatnonzero(t_has[:, species[i][species[i] > 0]].all(1))
            strict = np.ones(len(found), bool)
            for s, shown in zip(species[i], moves[i]):
                if shown.any():
                    theirs = t_moves[found, (t_species[found] == s).argmax(1)]
                    strict &= ((shown[:, None] == theirs[:, None]).any(-1) | (shown == 0)).all(-1)
            found = found[strict] if strict.any() else found
            if len(_fits) > 50000:
                _fits.clear()
            _fits[key] = found
        if len(found):
            out[i] = found[rng.integers(len(found))]
    return out


def _bits(x, at):
    return x.astype(np.uint64) << np.uint64(at)


def plain(obs: np.ndarray) -> np.ndarray:
    """Which of obs [n, 12, FEATURES] guess() covers: no move that carries on, Disable,
    Transform or Conversion on either side."""
    odd = obs[..., [CHARGING, DISABLED, LOCKED, TRAPPING, CONVERTED]].any((-1, -2))
    return ~odd & ((obs[..., FORM] == obs[..., SPECIES]) | (obs[..., ACTIVE] == 0)).all(-1)


def guess(obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Battles [n, SIZE] that look like obs [n, 12, FEATURES] to their player, who is side 0."""
    obs = obs.astype(np.int64)
    n, rows = len(obs), np.arange(len(obs))
    state = np.zeros((n, SIZE), np.uint8)
    state[:, TURN_AT] = 1
    state[:, SEED_AT : SEED_AT + 8] = rng.integers(0, 256, (n, 8), dtype=np.uint8)
    waiting = np.zeros((n, 2), bool)  # for a new Pokémon
    for p in range(2):
        t = obs[:, 6 * p : 6 * p + 6]
        species, seen = t[:, :, SPECIES], t[:, :, SPECIES] > 0
        moves, used = t[:, :, MOVE : MOVE + 4], t[:, :, USED : USED + 4]
        fainted = t[:, :, STATUS] == 7
        out = np.where(t[:, :, ACTIVE].any(1), t[:, :, ACTIVE].argmax(1), fainted.argmax(1))
        waiting[:, p] = ~t[:, :, ACTIVE].any(1)
        pp = (FULL_PP[moves] - used).clip(0)
        if p == 0:
            stats = np.concatenate([t[:, :, MAXHP, None], t[:, :, STAT : STAT + 4]], -1)
            hp = t[:, :, HP]
            listed = t[rows, out, PP : PP + 4]
            pp[rows, out] = np.where(listed.any(1, keepdims=True), listed, pp[rows, out])
        else:
            # the Pokémon not seen yet: the rest of a team people bring that has the ones seen,
            # or, when no team has them, others by how often people use them
            t_species, t_moves, _, usage = tables()
            score = usage[None] + rng.gumbel(size=(n, NS))
            score[rows[:, None], species] = -np.inf
            rank = (np.cumsum(~seen, 1) - 1).clip(0)
            team = fitting(species, moves, rng)  # a whole human team with what was shown, or -1
            theirs = t_species[team]
            known = (theirs[:, :, None] == species[:, None, :]).any(-1) | (theirs == 0)
            rest = np.take_along_axis(theirs, np.argsort(known, 1, kind="stable"), 1)
            rest = np.where(np.sort(known, 1), 0, rest)  # its members not shown yet, then zeros
            drawn = np.where((team >= 0)[:, None], rest, np.argsort(-score, 1)[:, :6])
            species = np.where(seen, species, drawn[rows[:, None], rank])
            stats = fast_env.OU_STATS[species].astype(np.int64)
            # their HP: anything that shows as the same percentage
            most, shown = stats[:, :, 0], t[:, :, HP]
            low = most * (shown - 1) // 100 + 1
            high = np.where(shown >= 99, most - 1, most * shown // 100)
            hp = low + (rng.random((n, 6)) * (high - low + 1)).astype(np.int64)
            hp = np.where(~seen | (shown == 100), most, np.where(fainted, 0, hp))
            # the moves not shown yet: from a set that has the ones shown
            chance = SET_CHANCE[species].astype(np.float64)
            fits = chance.copy()
            for k in range(4):
                fits *= SET_HAS[species[:, :, None], np.arange(SETS), moves[:, :, k, None]]
            fits = np.where(fits.sum(-1, keepdims=True) > 0, fits, chance).cumsum(-1)
            pick = (fits > rng.random((n, 6, 1)) * fits[..., -1:]).argmax(-1)
            offer = SET_MOVES[species, pick].astype(np.int64)
            # where the team's own set has every move shown, the rest of that set
            at = (theirs[:, None, :] == species[:, :, None]).argmax(-1)
            own = t_moves[team[:, None], at]
            has = (theirs[:, None, :] == species[:, :, None]).any(-1) & (species > 0)
            has &= ((moves[..., None] == own[..., None, :]).any(-1) | (moves == 0)).all(-1)
            offer = np.where((has & (team >= 0)[:, None])[..., None], own, offer)
            new = (offer > 0) & ~(offer[..., None] == moves[..., None, :]).any(-1)
            empty = moves == 0  # the k-th empty slot takes the set's k-th move not shown
            match = empty[..., None] & new[..., None, :]
            match &= empty.cumsum(-1)[..., None] == new.cumsum(-1)[..., None, :]
            drawn = (match * offer[..., None, :]).sum(-1)
            moves, pp = np.where(empty, drawn, moves), np.where(empty, FULL_PP[drawn], pp)
        # sleep lasts 1 to 7 turns, so 1 to 7 - k more after k turns asleep; Rest lasts 2
        slept = t[:, :, ASLEEP]
        left = 1 + (rng.random((n, 6)) * (7 - slept).clip(1)).astype(np.int64)
        left = np.where(t[:, :, RESTING] > 0, 128 | (2 - slept).clip(1), left)
        status = np.where(t[:, :, STATUS] == 1, left, STATUS_BYTE[t[:, :, STATUS]])

        side = np.zeros((n, SIDE), np.uint8)
        mons = np.zeros((n, 6, 24), np.uint8)
        mons[:, :, 0:10] = stats.astype("<u2").view(np.uint8).reshape(n, 6, 10)
        mons[:, :, 10:18:2], mons[:, :, 11:18:2] = moves, pp
        mons[:, :, 18:20] = hp.astype("<u2")[..., None].view(np.uint8)
        mons[:, :, 20], mons[:, :, 21], mons[:, :, 22] = status, species, TYPES[species]
        mons[:, :, 23] = np.where(seen, t[:, :, LEVEL], 100)
        mons[species == 0] = 0
        side[:, :144] = mons.reshape(n, 144)

        # the Pokémon in battle: its stats after boosts, paralysis and burn. What paralysis did
        # to its Speed before (it stays after Rest, and comes again when a stat is lowered) is
        # not in obs, so in about one position in twenty the wrong side is the faster one here
        a = t[rows, out]
        now = stats[rows, out]
        stages = STAGES[a[:, BOOST : BOOST + 4] + 6]
        now[:, 1:] = (now[:, 1:] * stages // 100).clip(1, 999)
        now[:, 1] = np.where(a[:, STATUS] == 3, (now[:, 1] // 2).clip(1), now[:, 1])
        now[:, 3] = np.where(a[:, STATUS] == 5, (now[:, 3] // 4).clip(1), now[:, 3])
        active = side[:, ACTIVE_AT : ACTIVE_AT + 32]
        active[:, 0:10] = now.astype("<u2").view(np.uint8)
        active[:, 10], active[:, 11] = mons[rows, out, 21], mons[rows, out, 22]
        boosts = a[:, BOOST : BOOST + 6] & 15
        active[:, 12:15] = boosts[:, 0::2] | boosts[:, 1::2] << 4
        v = sum(_bits(a[:, column] > 0, bit) for column, bit in FLAGS)
        v |= _bits((a[:, CONFUSED] > 0) * (1 + rng.choice(5, n, p=CONFUSED_FOR)), 18)
        # a Substitute has a quarter of the Pokémon's HP and 1 more; how much is left is hidden
        v |= _bits((a[:, SUBSTITUTE] > 0) * (stats[rows, out, 0] // 4 + 1).clip(0, 255), 40)
        v |= _bits(a[:, TOXIC] > 0, 14) | _bits((a[:, TOXIC] - 1).clip(0), 59)
        active[:, 16:24] = v.astype("<u8")[:, None].view(np.uint8)
        active[:, 24:32] = mons[rows, out, 10:18]
        order = np.concatenate([out[:, None], np.arange(5) + (np.arange(5) >= out[:, None])], 1)
        side[:, ORDER_AT : ORDER_AT + 6] = np.where(species[rows[:, None], order] > 0, order + 1, 0)
        # the move its side picked last and that move's slot, which the engine goes by when the
        # Pokémon has no choice. In a real battle that can be a move of the Pokémon before it
        slot = (a[:, LASTMOVE, None] == mons[rows, out, 10:18:2]).argmax(1)
        side[:, 182], side[:, 183] = mons[rows, out, 10 + 2 * slot], a[:, LASTMOVE]
        state[:, LAST_AT + 2 * p] = 1 + slot
        state[:, SIDE * p : SIDE * (p + 1)] = side

        # what it has shown its opponent
        shown = np.zeros((n, SHOWN), np.uint8)
        if p == 0:  # which of its own the opponent has seen is not in obs: those with a trace
            seen = t[:, :, [ACTIVE, STATUS]].any(-1) | (hp < stats[:, :, 0]) | used.any(-1)
            first = np.argsort(used == 0, -1, kind="stable")
            moves = np.take_along_axis(np.where(used > 0, moves, 0), first, -1)
            used = np.take_along_axis(used, first, -1)
        else:
            moves = t[:, :, MOVE : MOVE + 4]
        shown[:, 0:6], shown[:, 6] = np.where(seen, np.cumsum(seen, 1), 0), seen.sum(1)
        shown[:, 7:31], shown[:, 31:55] = moves.reshape(n, 24), used.reshape(n, 24).clip(0, 255)
        shown[:, 55:61], shown[:, 61], shown[:, 62] = slept, a[:, LASTMOVE], a[:, RECHARGE]
        state[:, SHOWN_AT + SHOWN * p : SHOWN_AT + SHOWN * (p + 1)] = shown
    # the engine wants a move from both, or a new Pokémon from whoever has none in battle
    state[:, KIND_AT] = np.where(waiting[:, 0], 2, 1)
    state[:, KIND_AT + 1] = np.where(waiting[:, 0], 2 * waiting[:, 1], 1)
    return state


def draw(scores: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """An action for each row of scores [n, ACTIONS], drawn as in training."""
    return np.where(np.isfinite(scores), scores + rng.gumbel(size=scores.shape), -np.inf).argmax(-1)


def search(run, obs, mask, scores, rng, depth=DEPTH, worlds=WORLDS):
    """The network's scores [n, ACTIONS] for obs [n, 12, FEATURES] with mask [n, ACTIONS], after
    a look `depth` turns ahead, and which rows were looked at.

    The actions tried are those the network gives LEAST or more, MOST at most. In each of
    `worlds` guesses at what is hidden, each is played against an action drawn for the opponent
    from the network in its seat; then both sides draw from the network for the other turns. An
    action's new score is the log of its chance plus the average of the network's value at the
    end (or the battle's result) over TEMPERATURE. run(obs, mask) gives the network's scores and
    values. A row keeps its scores when there is one action to try, when it is not plain(), or
    when a guess does not look just like obs to its player.
    """
    out = scores.astype(np.float64)
    chance = np.exp(out - out.max(-1, keepdims=True)) * mask
    chance /= chance.sum(-1, keepdims=True).clip(1e-30)
    tried = (chance >= LEAST) & (np.argsort(np.argsort(-chance, 1), 1) < MOST)
    looked = (tried.sum(1) > 1) & plain(obs)
    rows = np.flatnonzero(looked)
    if not len(rows):
        return out, looked
    t = np.repeat(rows, worlds)  # the row each guess belongs to
    state = guess(obs[t], rng)
    seen = np.zeros((len(t), 2, TOKENS, FEATURES), np.int16)
    legal = np.zeros((len(t), 2, ACTIONS), bool)
    LIB.fe_observe(state.ctypes, len(t), seen.ctypes, legal.ctypes)
    same = (seen[:, 0] == obs[t]).all((1, 2)) & (legal[:, 0] == mask[t]).all(1)
    looked[rows] = same.reshape(-1, worlds).all(1)
    w, mine = np.nonzero(tried[t] & looked[t, None])  # a guess and an action to try in it
    if not len(w):
        return out, looked
    theirs = legal[:, 1].copy()
    theirs[~theirs.any(1), 0] = True  # nothing to choose: a stand-in action
    its = draw(run(seen[:, 1], theirs)[0], rng)
    state = state[w]
    actions = np.stack([mine, its[w]], 1).astype(np.uint8)
    seen = np.zeros((len(w), 2, TOKENS, FEATURES), np.int16)
    legal = np.zeros((len(w), 2, ACTIONS), bool)
    result = np.zeros(len(w), np.uint8)
    value = np.full(len(w), np.nan)  # who won, once a battle is over
    for turn in range(depth):
        step = state.ctypes, len(w), actions.ctypes, seen.ctypes, legal.ctypes, result.ctypes
        LIB.fe_step(*step, 0)
        looked[t[w[result == 4]]] = False  # the engine refused a choice
        over = np.isnan(value) & (result > 0)
        value[over] = (result[over] == 1) * 1.0 - (result[over] == 2)
        on = np.flatnonzero(np.isnan(value))
        if turn == depth - 1 or not len(on):
            break
        both = run(seen[on].reshape(-1, TOKENS, FEATURES), legal[on].reshape(-1, ACTIONS))[0]
        actions[on] = draw(both, rng).reshape(-1, 2)  # the engine leaves a finished battle alone
    if len(on):
        value[on] = run(seen[on, 0], legal[on, 0])[1]
    expected = np.zeros(out.shape)
    np.add.at(expected, (t[w], mine), value / worlds)
    new = np.where(tried, np.log(chance.clip(1e-30)) + expected / TEMPERATURE, -np.inf)
    out[looked] = new[looked]
    return out, looked
