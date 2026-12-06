"""Gen 1 random battles for self-play, played inside Python instead of on the battle server.

FastEnv plays many battles at once on pkmn/engine: see "Build the fast engine" in the README.

Each player sees only what Showdown would show them. An observation is 12 rows of FEATURES
numbers. Rows 0-5 are the player's own team in team order; rows 6-11 are the opponent's Pokémon
in the order they appeared, all zeros until seen. The columns:

    SPECIES, LEVEL  Pokédex number and level
    HP, MAXHP       exact for the player's own team, a percentage of 100 for the opponent's
    STATUS          an index into STATUSES
    ASLEEP          turns it has spent asleep (how long it will sleep is hidden: 1 to 7 turns)
    RESTING         1 if it put itself to sleep with Rest, which lasts exactly 2 turns
    ACTIVE          1 for the Pokémon in battle
    MOVE to MOVE+3  move numbers: the player's own moves, or the ones an opponent has shown
    PP to PP+3      PP of the own active Pokémon's moves, when Showdown lists them
    STAT to STAT+3  own Attack, Defense, Speed and Special, before boosts
    and for the Pokémon in battle only:
    BOOST to BOOST+5  stages of Attack, Defense, Speed, Special, accuracy and evasion
    CONFUSED, SUBSTITUTE, REFLECT, LIGHTSCREEN, RECHARGE, CHARGING  0 or 1
    FORM            the species it looks like, which Transform changes
    LASTMOVE        the last move it used since it came in

SPECIES_NAMES and MOVE_NAMES turn the numbers into Showdown's ids. An action is 0-3 for a move
slot of Showdown's request, or 4-9 to switch to that slot of the team.
"""

from __future__ import annotations

import ctypes
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
DATA = json.loads((HERE / "gen1_data.json").read_text())

TOKENS, FEATURES, ACTIONS = 12, 34, 10
SPECIES, LEVEL, HP, MAXHP, STATUS, ASLEEP, RESTING, ACTIVE = range(8)
MOVE, PP, STAT, BOOST = 8, 12, 16, 20
CONFUSED, SUBSTITUTE, REFLECT, LIGHTSCREEN, RECHARGE, CHARGING, FORM, LASTMOVE = range(26, 34)
STATUSES = ["", "slp", "psn", "brn", "frz", "par", "tox", "fnt"]

SPECIES_NAMES = ["", *DATA["species"]]  # index = number
MOVE_NAMES = ["", *DATA["moves"]]
_SPECIES = {name: i for i, name in enumerate(SPECIES_NAMES)}
_MOVES = {name: i for i, name in enumerate(MOVE_NAMES)}
_TYPES = "Normal Fighting Flying Poison Ground Rock Bug Ghost Fire Water Grass Electric Psychic Ice"
_TYPES = [*_TYPES.split(), "Dragon"]  # in the engine's order
_WEAK = ["Electric", "Psychic", "Water", "Ice", "Ground", "Fire"]

# Every set a random-battle Pokémon can have, indexed by species number then set:
# its chance, its moves and its stats (HP, Attack, Defense, Speed, Special).
MAX_SETS = max(len(p["sets"]) for p in DATA["pokemon"].values())
SET_CHANCE = np.zeros((len(SPECIES_NAMES), MAX_SETS), np.float32)
SET_MOVES = np.zeros((len(SPECIES_NAMES), MAX_SETS, 4), np.int16)
SET_STATS = np.zeros((len(SPECIES_NAMES), MAX_SETS, 5), np.int16)
# _SET_HAS[species, set, move]: does the set have the move? Move 0 is no move: always yes.
_SET_HAS = np.zeros((len(SPECIES_NAMES), MAX_SETS, len(MOVE_NAMES)), bool)
_SET_HAS[:, :, 0] = True
for _name, _pokemon in DATA["pokemon"].items():
    for _k, _set in enumerate(_pokemon["sets"]):
        _moves = [_MOVES[m] for m in _set["moves"]]
        SET_CHANCE[_SPECIES[_name], _k] = _set["chance"]
        SET_MOVES[_SPECIES[_name], _k, : len(_moves)] = _moves
        SET_STATS[_SPECIES[_name], _k] = _set["stats"]
        _SET_HAS[_SPECIES[_name], _k, _moves] = True


def beliefs(obs: np.ndarray) -> np.ndarray:
    """How likely each set is for each of the opponent's Pokémon, given the moves it has shown.

    obs is [..., 12, FEATURES]; the result is [..., 6, MAX_SETS], lined up with SET_MOVES[species]
    and all zeros for a Pokémon not seen yet.
    """
    opponent = obs[..., 6:, :]
    species = opponent[..., SPECIES, None]
    chance = SET_CHANCE[species[..., 0]]
    for k in range(4):
        chance = chance * _SET_HAS[species, np.arange(MAX_SETS), opponent[..., MOVE + k, None]]
    total = chance.sum(-1, keepdims=True)
    return np.divide(chance, total, out=np.zeros_like(chance), where=total > 0)


def _engine_tables() -> tuple[np.ndarray, np.ndarray]:
    """The same data as rows of numbers for fast_env.c, which documents the columns."""
    species, sets = [], []
    for name, pokemon in DATA["pokemon"].items():
        types = [_TYPES.index(t) for t in pokemon["types"]]
        weak = sum(1 << _WEAK.index(t) for t in pokemon["weak"])
        types = types[0] | types[-1] << 4
        species.append([_SPECIES[name], pokemon["level"], types, weak, len(sets)])
        total = 0.0
        for s in pokemon["sets"]:
            total += s["chance"]
            moves = [_MOVES[m] for m in s["moves"]] + [0] * (4 - len(s["moves"]))
            pp = [DATA["pp"][m] for m in s["moves"]] + [0] * (4 - len(s["moves"]))
            sets.append([*moves, *pp, *s["stats"], round(total * 2**30)])
        sets[-1][-1] = 2**30
    return np.array(species, np.int32), np.array(sets, np.int32)


class FastEnv:
    """n battles at once, both players in each.

    reset() and step(actions) return obs [n, 2, 12, FEATURES] and mask [n, 2, ACTIONS]: mask says
    which actions each player may take, and is all False for a player who has nothing to choose
    (the other player is replacing a fainted Pokémon). step also returns reward [n], +1 when
    player 0 wins and -1 when player 1 does, and done [n]. A finished battle is replaced by a new
    one at once, so its obs is the new battle's first. An action the mask rules out is played as
    the first one it allows. The arrays are reused: copy what you keep.
    """

    def __init__(self, n: int, seed: int = 0):
        try:
            self.lib = ctypes.CDLL(str(HERE / "libfast_env.so"))
        except OSError:
            raise OSError('No libfast_env.so. See "Build the fast engine" in the README.') from None
        self.tables = _engine_tables()  # the library keeps pointers to these
        self.lib.fe_tables(self.tables[0].ctypes, len(self.tables[0]), self.tables[1].ctypes)
        self.n = n
        self.state = np.zeros((n, self.lib.fe_size()), np.uint8)
        self.battles = self.state[:, :384]  # the engine's own bytes; [:, 368:370] is the turn
        seeds = np.random.SeedSequence(seed).generate_state(n, np.uint64)
        self.state[:, 384:392] = seeds.view(np.uint8).reshape(n, 8)
        self.obs = np.zeros((n, 2, TOKENS, FEATURES), np.int16)
        self.mask = np.zeros((n, 2, ACTIONS), bool)
        self.result = np.zeros(n, np.uint8)

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        self.lib.fe_reset(self.state.ctypes, self.n, self.obs.ctypes, self.mask.ctypes)
        return self.obs, self.mask

    def step(self, actions) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        actions = np.ascontiguousarray(actions, np.uint8).reshape(self.n, 2)
        obs, mask, result = self.obs.ctypes, self.mask.ctypes, self.result.ctypes
        self.lib.fe_step(self.state.ctypes, self.n, actions.ctypes, obs, mask, result, 1)
        if (self.result == 4).any():
            raise RuntimeError("the engine refused a choice")
        reward = (self.result == 1).astype(np.float32) - (self.result == 2)
        return self.obs, self.mask, reward, self.result > 0
