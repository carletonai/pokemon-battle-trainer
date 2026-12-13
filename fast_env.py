"""Gen 1 battles for self-play, played inside Python instead of on the battle server.

FastEnv plays many battles at once on pkmn/engine: see "Build the fast engine" in the README.
They are random battles, or Gen 1 OU battles between teams drawn from ou_teams(). View builds
the same observation from what Showdown sends a player, so a model trained in FastEnv can play
on the server.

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
    LEECHSEED, MIST, FOCUSENERGY  0 or 1
    TOXIC           0, or 1 + how many times Toxic's growing damage has hit it
    DISABLED        the move it may not use
    LOCKED          1 while it stores up Bide, 2 in a Thrash or Petal Dance, 3 once Rage has it
    TRAPPING        how many turns in a row its Wrap, Bind, Clamp or Fire Spin has hit
    CONVERTED       0, or 1 + its types after Conversion (first type + 16 * second, as in _TYPES)
    and for every Pokémon:
    USED to USED+3  how many times it has picked each of those moves in front of the opponent

LOCKED and TRAPPING, like RECHARGE, are what the opponent can tell from the battle so far.

SPECIES_NAMES and MOVE_NAMES turn the numbers into Showdown's ids. An action is 0-3 for a move
slot of Showdown's request, or 4-9 to switch to that slot of the team.
"""

from __future__ import annotations

import ctypes
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
DATA = json.loads((HERE / "gen1_data.json").read_text())

TOKENS, FEATURES, ACTIONS = 12, 46, 10
SPECIES, LEVEL, HP, MAXHP, STATUS, ASLEEP, RESTING, ACTIVE = range(8)
MOVE, PP, STAT, BOOST = 8, 12, 16, 20
CONFUSED, SUBSTITUTE, REFLECT, LIGHTSCREEN, RECHARGE, CHARGING, FORM, LASTMOVE = range(26, 34)
USED = 34
LEECHSEED, TOXIC, DISABLED, LOCKED, TRAPPING, MIST, FOCUSENERGY, CONVERTED = range(38, 46)
STATUSES = ["", "slp", "psn", "brn", "frz", "par", "tox", "fnt"]
BOOSTS = ["atk", "def", "spe", "spa", "accuracy", "evasion"]

SPECIES_NAMES = ["", *DATA["species"]]  # index = number
MOVE_NAMES = ["", *DATA["moves"]]
_SPECIES = {name: i for i, name in enumerate(SPECIES_NAMES)}
_MOVES = {name: i for i, name in enumerate(MOVE_NAMES)}
_TYPES = "Normal Fighting Flying Poison Ground Rock Bug Ghost Fire Water Grass Electric Psychic Ice"
_TYPES = [*_TYPES.split(), "Dragon"]  # in the engine's order
_WEAK = ["Electric", "Psychic", "Water", "Ice", "Ground", "Fire"]
_FLAGS = {"confusion": CONFUSED, "substitute": SUBSTITUTE, "reflect": REFLECT}
_FLAGS |= {"lightscreen": LIGHTSCREEN, "leechseed": LEECHSEED, "mist": MIST}
_FLAGS["focusenergy"] = FOCUSENERGY
_TRAPPING = {_MOVES[m] for m in ("bind", "wrap", "firespin", "clamp")}
_LOCKING = {_MOVES["thrash"]: 2, _MOVES["petaldance"]: 2, _MOVES["rage"]: 3}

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

    obs is [..., 12, FEATURES], in whole numbers as FastEnv gives it; the result is
    [..., 6, MAX_SETS], lined up with SET_MOVES[species] and all zeros for a Pokémon not seen yet.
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


_TABLES = _engine_tables()  # fast_env.c keeps pointers to these

# Gen 1 OU. Everyone is level 100 with full stats there, so the species gives the stats.
OU_STATS = np.zeros((len(SPECIES_NAMES), 5), np.int16)
for _name, _base in DATA["base"].items():
    OU_STATS[_SPECIES[_name]] = 2 * np.array(_base) + [203, 98, 98, 98, 98]


def ou_teams(path=HERE / "data" / "gen1ou_teams.bin") -> np.ndarray:
    """The teams ou_teams.js wrote, [teams, 144], for FastEnv to draw from."""
    return np.fromfile(path, np.uint8).reshape(-1, 144)


def ou_sets() -> tuple[np.ndarray, np.ndarray]:
    """The sets people give each Pokémon in Gen 1 OU, from gen1ou_sets.json: how often
    [species, set] and the moves [species, set, 4], like SET_CHANCE and SET_MOVES."""
    sets = json.loads((HERE / "gen1ou_sets.json").read_text())
    most = max(map(len, sets.values()))
    chance = np.zeros((len(SPECIES_NAMES), most), np.float32)
    moves = np.zeros((len(SPECIES_NAMES), most, 4), np.int16)
    for name, its_sets in sets.items():
        for k, (share, names) in enumerate(its_sets):
            numbers = [_MOVES[m] for m in names.split(",")]
            chance[_SPECIES[name], k], moves[_SPECIES[name], k, : len(numbers)] = share, numbers
    return chance, moves


class FastEnv:
    """n battles at once, both players in each. With teams, both sides of every battle draw one
    of those; without, they get random-battle teams.

    reset() and step(actions) return obs [n, 2, 12, FEATURES] and mask [n, 2, ACTIONS]: mask says
    which actions each player may take, and is all False for a player who has nothing to choose
    (the other player is replacing a fainted Pokémon). step also returns reward [n], +1 when
    player 0 wins and -1 when player 1 does, and done [n]. A finished battle is replaced by a new
    one at once, so its obs is the new battle's first. An action the mask rules out is played as
    the first one it allows. The arrays are reused: copy what you keep.
    """

    def __init__(self, n: int, seed: int = 0, teams: np.ndarray | None = None):
        try:
            self.lib = ctypes.CDLL(str(HERE / "libfast_env.so"))
        except OSError:
            raise OSError('No libfast_env.so. See "Build the fast engine" in the README.') from None
        self.lib.fe_tables(_TABLES[0].ctypes, len(_TABLES[0]), _TABLES[1].ctypes)
        self.n, self.teams = n, None if teams is None else np.ascontiguousarray(teams, np.uint8)
        self.state = np.zeros((n, self.lib.fe_size()), np.uint8)
        self.battles = self.state[:, :384]  # the engine's own bytes; [:, 368:370] is the turn
        seeds = np.random.SeedSequence(seed).generate_state(n, np.uint64)
        self.state[:, 384:392] = seeds.view(np.uint8).reshape(n, 8)
        self.obs = np.zeros((n, 2, TOKENS, FEATURES), np.int16)
        self.mask = np.zeros((n, 2, ACTIONS), bool)
        self.result = np.zeros(n, np.uint8)

    def _set_teams(self):  # the library keeps one pointer for every FastEnv
        if self.teams is None:
            self.lib.fe_teams(None, 0)
        else:
            self.lib.fe_teams(self.teams.ctypes, len(self.teams))

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        self._set_teams()
        self.lib.fe_reset(self.state.ctypes, self.n, self.obs.ctypes, self.mask.ctypes)
        return self.obs, self.mask

    def step(self, actions) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        self._set_teams()
        actions = np.ascontiguousarray(actions, np.uint8).reshape(self.n, 2)
        obs, mask, result = self.obs.ctypes, self.mask.ctypes, self.result.ctypes
        self.lib.fe_step(self.state.ctypes, self.n, actions.ctypes, obs, mask, result, 1)
        if (self.result == 4).any():
            raise RuntimeError("the engine refused a choice")
        reward = (self.result == 1).astype(np.float32) - (self.result == 2)
        return self.obs, self.mask, reward, self.result > 0


def _id(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _name(ident: str) -> str:
    return ident.split(": ", 1)[1]


def _details(details: str) -> tuple[int, int]:
    """'Mr. Mime, L68' -> species number and level."""
    species, *rest = details.split(", ")
    return _SPECIES[_id(species)], next((int(x[1:]) for x in rest if x[0] == "L"), 100)


def _condition(condition: str) -> tuple[int, int, int]:
    """'207/283 par' -> HP, max HP (0 when fainted) and status."""
    hp, _, status = condition.partition(" ")
    hp, _, top = hp.partition("/")
    return int(hp), int(top or 0), STATUSES.index(status)


class _Side:
    """What one side has shown: fast_env.c keeps the same notes from the engine's log."""

    def __init__(self):
        self.pokemon = {}  # name -> what it has shown, in order of appearance
        self.sent = []  # the name of every Pokémon sent out, in order
        self.active = None
        self.leave()

    def leave(self):
        self.boosts = [0] * 6
        self.flags = dict.fromkeys([*_FLAGS.values(), RECHARGE, CHARGING], 0)
        self.form = self.lastmove = self.thawed = self.transformed = 0
        self.toxic = self.disabled = self.locked = self.wrapped = self.fresh = self.converted = 0
        self.mimic = set()

    def write(self, row):
        """The columns only the Pokémon in battle has."""
        row[BOOST : BOOST + 6] = self.boosts
        for column, value in self.flags.items():
            row[column] = value & 1
        row[FORM], row[LASTMOVE] = self.form, self.lastmove
        row[TOXIC], row[DISABLED], row[LOCKED] = self.toxic, self.disabled, self.locked
        row[TRAPPING], row[CONVERTED] = self.wrapped, self.converted


class View:
    """One player's observation and mask from Showdown's messages and requests.

    Feed it the battle's lines with message(), then the request they end in with see_request(),
    and call observation(). choice(action) is what to send back, after "/choose ".
    """

    def __init__(self):
        self.sides = {"p1": _Side(), "p2": _Side()}
        self.request = None
        self.team = []  # own Pokémon's names in team order

    def see_request(self, request: dict):
        self.request = request
        # A request lists the team with every switch so far applied: each one swapped the
        # Pokémon coming in with the first. Undo them, last first, for the order it started in.
        self.team = [_name(p["ident"]) for p in request["side"]["pokemon"]]
        for earlier in reversed(self.sides[request["side"]["id"]].sent[:-1]):
            k = self.team.index(earlier)
            self.team[0], self.team[k] = self.team[k], self.team[0]

    def message(self, line: list[str]):
        """Takes one line of the battle, split on "|"."""
        kind = line[1] if len(line) > 1 else ""
        if kind == "turn":
            for side in self.sides.values():
                side.thawed = 0
                side.flags[CHARGING] &= 1  # the move did not come out: it hurt itself
        if kind == "-clearallboost":  # Haze
            for side in self.sides.values():
                side.boosts = [0] * 6
        if len(line) < 3 or line[2][:2] not in self.sides or ": " not in line[2]:
            return
        side, name, rest = self.sides[line[2][:2]], _name(line[2]), line[3:]
        other = self.sides["p1" if line[2][:2] == "p2" else "p2"]
        tags = [x for x in rest if x.startswith("[")]
        if kind in ("switch", "drag"):
            if side.active and side.active["status"] == 6:
                side.active["status"] = 2  # Toxic becomes plain poison on the bench
            species, level = _details(rest[0])
            new = {"species": species, "level": level, "moves": [], "asleep": 0, "resting": 0}
            new["used"] = {}  # move -> times picked
            side.active = pokemon = side.pokemon.setdefault(name, new)
            side.sent.append(name)
            side.leave()
            side.form = species
            pokemon["hp"], pokemon["maxhp"], pokemon["status"] = _condition(rest[1])
            return
        pokemon = side.pokemon.get(name)
        if pokemon is None:
            return
        if kind in ("-damage", "-heal", "-sethp"):
            pokemon["hp"], _, pokemon["status"] = _condition(rest[0])
            if "[from] confusion" in tags:  # it hurt itself: that ends all but Rage
                side.locked, side.wrapped = side.locked // 3 * 3, 0
            elif side.toxic and {"[from] psn", "[from] brn", "[from] Leech Seed"} & set(tags):
                side.toxic += 1
        elif kind == "faint":
            pokemon["hp"], pokemon["status"] = 0, 7
        elif kind == "move":
            # A move shows what the Pokémon knows unless something else chose it: Mirror Move, the
            # second turn of a charging move, Transform, Mimic, Struggle, or thawing mid-turn
            # (the Pokémon then uses whatever its side picked last)
            move = _MOVES[_id(rest[0])]
            called = any(t.startswith("[from]") for t in tags) or side.flags[CHARGING]
            called = called or side.transformed or side.thawed or move in side.mimic
            if not called and move != _MOVES["struggle"]:
                if move not in pokemon["moves"] and len(pokemon["moves"]) < 4:
                    pokemon["moves"].append(move)
                if move in pokemon["moves"]:
                    pokemon["used"][move] = min(255, pokemon["used"].get(move, 0) + 1)
            side.lastmove, side.flags[CHARGING] = move, 0
            # not a later turn of the same move
            side.fresh = int(f"[from] move: {rest[0]}" not in tags)
            side.locked = _LOCKING.get(move, 0)
            side.wrapped = 0 if move not in _TRAPPING else 1 if side.fresh else side.wrapped + 1
            if move in _TRAPPING:  # even a miss spares the target its recharge
                other.flags[RECHARGE] = 0
        elif kind == "cant":
            if rest[0] == "slp":
                pokemon["asleep"] += 1
            elif rest[0] in ("par", "Disable"):
                side.flags[CHARGING] = 0
            elif rest[0] in ("partiallytrapped", "flinch", "recharge"):
                side.flags[RECHARGE] = 0
            if rest[0] == "par":  # that ends Bide and Thrash too
                side.locked = side.locked // 3 * 3
            side.wrapped = 0
        elif kind == "-miss":  # Rage only locks once it lands
            side.locked, side.wrapped = side.locked * (side.locked < 3 or not side.fresh), 0
        elif kind == "-immune" and other.fresh and other.locked == 3:
            other.locked = 0
        elif kind == "-status":
            pokemon["status"] = STATUSES.index(rest[0])
            if rest[0] == "tox":
                side.toxic = 1
            if rest[0] == "slp":
                pokemon["asleep"], pokemon["resting"] = 0, int("[from] move: Rest" in tags)
                side.flags[RECHARGE] = 0
        elif kind == "-curestatus":
            pokemon["status"] = pokemon["asleep"] = pokemon["resting"] = 0
            if rest[0] == "frz":
                side.thawed = 1
        elif kind in ("-boost", "-unboost"):
            if rest[0] in BOOSTS:
                k, by = BOOSTS.index(rest[0]), int(rest[1]) * (1 if kind == "-boost" else -1)
                side.boosts[k] = max(-6, min(6, side.boosts[k] + by))
        elif kind == "-prepare":
            side.flags[CHARGING] = 1
        elif kind == "-activate" and rest[0] == "confusion" and side.flags[CHARGING]:
            # unless the move comes out now, the Pokémon hurt itself and lost it. The log does
            # not always say which (not when the Pokémon has a Substitute)
            side.flags[CHARGING] = 2
        elif kind == "-mustrecharge":
            side.flags[RECHARGE] = 1
        elif kind in ("-start", "-end"):
            what, start = _id(rest[0].replace("move: ", "")), kind == "-start"
            if what == "mimic":
                side.mimic.add(_MOVES[_id(rest[1])])
            elif what in _FLAGS:
                side.flags[_FLAGS[what]] = int(start)
            elif what == "disable":
                side.disabled = _MOVES[_id(rest[1])] if start else 0
            elif what == "toxiccounter":
                side.toxic = 0
            elif what == "typechange":
                types = [_TYPES.index(t) for t in rest[1].split("/")]
                side.converted = 1 + (types[0] | types[-1] << 4)
            elif what == "bide" and (start or side.locked == 1):
                side.locked = int(start)
            if what == "confusion" and "[silent]" in tags and start and side.locked == 2:
                side.locked = 0  # Thrash ends in confusion
            if what == "substitute" and not start and other.fresh and other.locked == 3:
                other.locked = 0  # nor does Rage lock when it breaks a Substitute
        elif kind == "-transform":
            side.transformed, side.form, side.boosts = 1, other.form, list(other.boosts)
            side.converted = other.converted

    def observation(self) -> tuple[np.ndarray, np.ndarray]:
        obs, mask = np.zeros((TOKENS, FEATURES), np.int16), np.zeros(ACTIONS, bool)
        request = self.request
        me = request["side"]["id"]
        mine, theirs = self.sides[me], self.sides["p2" if me == "p1" else "p1"]
        active = (request.get("active") or [{}])[0]
        switches = []
        for pokemon in request["side"]["pokemon"]:
            name = _name(pokemon["ident"])
            row = obs[self.team.index(name)]
            shown = mine.pokemon.get(name, {})
            row[SPECIES], row[LEVEL] = _details(pokemon["details"])
            row[HP], top, row[STATUS] = _condition(pokemon["condition"])
            row[MAXHP] = top or shown["maxhp"]  # a fainted Pokémon's condition is just "0 fnt"
            moves = [_MOVES[m] for m in pokemon["moves"]]
            row[MOVE : MOVE + len(moves)] = moves
            row[USED : USED + len(moves)] = [shown.get("used", {}).get(m, 0) for m in moves]
            row[STAT : STAT + 4] = [pokemon["stats"][k] for k in ("atk", "def", "spe", "spa")]
            if not row[HP]:
                continue
            row[ASLEEP], row[RESTING] = shown.get("asleep", 0), shown.get("resting", 0)
            if pokemon["active"]:
                row[ACTIVE] = 1
                for k, move in enumerate(active.get("moves", [])):
                    row[PP + k] = move.get("pp", 0)
                mine.write(row)
            else:
                switches.append(4 + self.team.index(name))
        for row, pokemon in zip(obs[6:], theirs.pokemon.values()):
            row[SPECIES], row[LEVEL] = pokemon["species"], pokemon["level"]
            row[HP], row[MAXHP], row[STATUS] = pokemon["hp"], 100, pokemon["status"]
            row[MOVE : MOVE + len(pokemon["moves"])] = pokemon["moves"]
            row[USED : USED + len(pokemon["moves"])] = [pokemon["used"][m] for m in pokemon["moves"]]
            if pokemon["hp"]:
                row[ASLEEP], row[RESTING] = pokemon["asleep"], pokemon["resting"]
                if pokemon is theirs.active:
                    row[ACTIVE] = 1
                    theirs.write(row)
        if request.get("forceSwitch"):
            mask[switches] = True
        elif not request.get("wait"):
            mask[: len(active["moves"])] = [not m.get("disabled") for m in active["moves"]]
            if not active.get("trapped"):
                mask[switches] = True
        return obs, mask

    def choice(self, action: int) -> str:
        if action < 4:
            return f"move {action + 1}"
        order = [_name(p["ident"]) for p in self.request["side"]["pokemon"]]
        return f"switch {order.index(self.team[action - 4]) + 1}"


_views = {}  # per battle object: the battle, its View and how many lines the View has read


def observe(battle) -> tuple[np.ndarray, np.ndarray, View]:
    """Observation, mask and View for a poke-env battle.

    Call it from choose_move, and answer SingleBattleOrder("/choose " + view.choice(action)).
    """
    _, view, read = _views.pop(id(battle), (battle, View(), 0))
    for key in [key for key, (other, _, _) in _views.items() if other.finished]:
        del _views[key]
    for line in battle._replay_data[read:]:
        view.message(line)
    _views[id(battle)] = (battle, view, len(battle._replay_data))
    view.see_request(battle.last_request)
    return (*view.observation(), view)
