"""Check the fast engine against Showdown, game by game.

Showdown plays seeded random battles (parity.js). The fast engine replays each one with the same
teams, seed and choices, and after every update these must agree: the engine's state and random
numbers with Showdown's, and FastEnv's observations and legal actions with the ones View builds
from what Showdown sent each player. Run it again after updating Showdown or the engine:

    python parity.py                  2,000 games, about half a minute
    python parity.py --games 100000
    python parity.py --stress         small teams built around the rare cases
    python parity.py --teams          the team builder against Showdown's, on 40,000 battles
    python parity.py --ou             Gen 1 OU: level 100, any moves a Pokémon can learn there
    python parity.py --ou --any       any Pokémon with any moves, the ones OU bans too
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import fast_env
from fast_env import (
    ACTIONS,
    ACTIVE,
    CHARGING,
    DATA,
    HERE,
    LOCKED,
    MOVE_NAMES,
    RECHARGE,
    SPECIES,
    SPECIES_NAMES,
    TRAPPING,
    FastEnv,
    View,
)

# Showdown's name for the engine's volatile bits that should agree after every update
VOLATILES = {"bide": 0, "lockedmove": 1, "twoturnmove": 4}
VOLATILES |= {"invulnerability": 6, "confusion": 7, "mist": 8, "focusenergy": 9, "substitute": 10}
VOLATILES |= {"mustrecharge": 11, "rage": 12, "leechseed": 13, "lightscreen": 15, "reflect": 16}
VOLATILES |= {"residualdmg": 14}
TRANSFORMED = 17
STATUS_BITS = {7: "slp", 8: "psn", 16: "brn", 32: "frz", 64: "par"}
COLUMNS = "SPECIES LEVEL HP MAXHP STATUS ASLEEP RESTING ACTIVE".split() + ["MOVE"] * 4 + ["PP"] * 4
COLUMNS += ["STAT"] * 4 + ["BOOST"] * 6
COLUMNS += "CONFUSED SUBSTITUTE REFLECT LIGHTSCREEN RECHARGE CHARGING FORM LASTMOVE".split()
COLUMNS += ["USED"] * 4
COLUMNS += "LEECHSEED TOXIC DISABLED LOCKED TRAPPING MIST FOCUSENERGY CONVERTED".split()


def pokemon_bytes(species, level, stats, moves, status="", types=None) -> np.ndarray:
    """One Pokémon the way the engine stores it. moves is a list of (id, PP)."""
    b = np.zeros(24, np.uint8)
    b[:10].view("<u2")[:] = stats
    for k, (move, pp) in enumerate(moves):
        b[10 + 2 * k], b[11 + 2 * k] = fast_env._MOVES[move], pp
    b[18:20] = b[:2]  # full HP
    types = [fast_env._TYPES.index(t) for t in types or DATA["pokemon"][species]["types"]]
    b[20] = 0x20 if status == "frz" else 0
    b[21:] = fast_env._SPECIES[species], types[0] | types[-1] << 4, level
    return b


def engine_battle(game: dict) -> np.ndarray:
    """The start of a Showdown game as the engine's 384 bytes."""
    raw = np.zeros(384, np.uint8)
    for side, team in zip((0, 184), game["teams"]):
        for i, p in enumerate(team):
            mon = pokemon_bytes(*(p[k] for k in "species level stats moves status types".split()))
            raw[side + 24 * i : side + 24 * i + 24] = mon
            raw[side + 176 + i] = i + 1
    raw[376:].view("<u2")[:] = game["seed"][::-1]
    return raw


def status_name(b: int) -> str:
    name = next((name for bits, name in STATUS_BITS.items() if b & bits), "")
    return "tox" if name == "psn" and b & 128 else name


def state_differences(step: dict, raw: np.ndarray) -> list:
    """Where the engine's state differs from Showdown's, as (what, Showdown, engine)."""
    d = []
    turn = int(raw[368:370].view("<u2")[0])
    if step["turn"] != turn:
        d.append(("turn", step["turn"], turn))
    for s, showdown in enumerate(step["state"]):
        side = raw[184 * s : 184 * s + 184]
        order = [int(x) - 1 for x in side[176:182]][: len(showdown["order"])]
        if showdown["order"] != order:
            d.append((f"p{s + 1} order", showdown["order"], order))
        for i, (hp, status, pp) in enumerate(showdown["pokemon"]):
            mon = side[24 * i : 24 * i + 24]
            mine = int(mon[18:20].view("<u2")[0]), status_name(mon[20]), mon[11:19:2].tolist()
            if hp != mine[0] or (hp and (status, pp) != (mine[1], mine[2][: len(pp)])):
                d.append((f"p{s + 1} pokemon {i}", (hp, status, pp), mine))
        if not showdown["pokemon"][showdown["order"][0]][0]:
            continue  # fainted: what is left of the active Pokémon means nothing
        active = side[144:176]
        volatiles = int(active[16:24].view("<u8")[0])
        boosts = [int(active[12 + k // 2]) >> 4 * (k % 2) & 15 for k in range(6)]
        mine = {
            "moves": [[MOVE_NAMES[m], int(pp)] for m, pp in active[24:32].reshape(4, 2) if m],
            "boosts": [b - 16 if b > 7 else b for b in boosts],
            "stats": active[2:10].view("<u2").tolist(),
            "volatiles": sorted(v for v, bit in VOLATILES.items() if volatiles >> bit & 1),
            "disabled": bool(volatiles >> 56 & 7),
            "species": SPECIES_NAMES[active[10]],
            "transformed": bool(volatiles >> TRANSFORMED & 1),
        }
        theirs = dict(showdown, stats=showdown["stats"] or mine["stats"])
        theirs["volatiles"] = sorted(v for v in showdown["volatiles"] if v in VOLATILES)
        theirs["disabled"] = "disable" in showdown["volatiles"]
        d += [(f"p{s + 1} active {k}", theirs[k], v) for k, v in mine.items() if theirs[k] != v]
    return d


def visible(log: list, player: str) -> list:
    """The lines of Showdown's log that one player is sent: only their own HP is exact."""
    out, i = [], 0
    while i < len(log):
        if log[i].startswith("|split|"):
            out.append(log[i + 1] if log[i][7:] == player else log[i + 2])
            i += 3
        else:
            out.append(log[i])
            i += 1
    return out


def check(env: FastEnv, game: dict, stats: Counter, random_sets=True) -> dict | None:
    """Replays one Showdown game in the engine. Returns the first difference, or None."""
    lib, state, obs, mask, result = env.lib, env.state.ctypes, env.obs, env.mask, env.result

    def fail(kind, step, detail):
        return {"game": game["game"], "kind": kind, "step": step, "detail": detail}

    # the set table must describe every random-battle Pokémon Showdown built; note which set
    # each one has
    truth = {}, {}
    for side, team in zip(truth, game["teams"] if random_sets else []):
        for p in team:
            sets = DATA["pokemon"][p["species"]]["sets"]
            moves = sorted(m for m, _ in p["moves"])
            real = [k for k, s in enumerate(sets) if sorted(s["moves"]) == moves]
            pp_ok = all(DATA["pp"][m] == pp for m, pp in p["moves"])
            if not real or sets[real[0]]["stats"] != p["stats"] or not pp_ok:
                return fail("gen1_data.json is out of date", 0, [p])
            side[fast_env._SPECIES[p["species"]]] = real[0]

    env.battles[0], result[0] = engine_battle(game), 0
    lib.fe_start(state)
    env.battles[0, 368:370].view("<u2")[:] = game["steps"][0]["turn"]  # 1, or a late start
    lib.fe_observe(state, 1, obs.ctypes, mask.ctypes)
    views = View(), View()
    for i, step in enumerate(game["steps"]):
        if i:
            actions = np.zeros(2, np.uint8)
            for p, choice in enumerate(step["choices"]):
                if choice == "pass":
                    continue
                same = [a for a in range(ACTIONS) if mask[0, p, a] and views[p].choice(a) == choice]
                if not same:
                    return fail("the engine does not allow Showdown's choice", i, [p + 1, choice])
                actions[p] = same[0]
            lib.fe_step(state, 1, actions.ctypes, obs.ctypes, mask.ctypes, result.ctypes, 0)

        winner = game["winner"] if i == len(game["steps"]) - 1 else 0
        if differences := state_differences(step, env.battles[0]):
            return fail("state", i, differences)
        if step["seed"] != ",".join(str(x) for x in env.battles[0, 376:].view("<u2")[::-1]):
            return fail("random numbers", i, [])
        if int(result[0]) != winner:
            return fail("result", i, [winner, int(result[0])])
        stats["updates"] += 1
        for line in step["log"]:
            if line.startswith("|move|"):
                stats["move " + line.split("|")[3]] += 1
        if winner:
            break

        for p, view in enumerate(views):
            for line in visible(step["log"], f"p{p + 1}"):
                view.message(line.split("|"))
            view.see_request(step["requests"][p])
            want_obs, want_mask = view.observation()
            mine, mine_mask = obs[0, p], mask[0, p]
            if (want_mask != mine_mask).any():
                return fail("legal actions", i, [p + 1, want_mask.tolist(), mine_mask.tolist()])
            if (want_obs != mine).any():
                where = [(int(r), int(c)) for r, c in np.argwhere(want_obs != mine)]
                detail = [(p + 1, r, COLUMNS[c], want_obs[r, c], mine[r, c]) for r, c in where]
                return fail("observation (player, row, column, Showdown, engine)", i, detail)
            for row, chance in zip(mine[6:], fast_env.beliefs(mine) if random_sets else []):
                if row[SPECIES] and not chance[truth[1 - p][int(row[SPECIES])]] > 0:
                    return fail("beliefs rule out the real set", i, [p + 1, row.tolist()])
            stats["observations"] += 1
            # CHARGING, RECHARGE, LOCKED and TRAPPING are worked out from what the players were
            # told. CHARGING must still be right; the others can go out of date, so count how often
            hidden = int(env.battles[0, 184 * p + 160 : 184 * p + 168].view("<u8")[0])
            for row in mine[:6][mine[:6, ACTIVE] == 1]:
                if row[CHARGING] != hidden >> VOLATILES["twoturnmove"] & 1:
                    return fail("CHARGING", i, [p + 1, int(row[CHARGING])])
                stats["recharge"] += int(row[RECHARGE] != hidden >> VOLATILES["mustrecharge"] & 1)
                locks = [hidden >> VOLATILES[v] & 1 for v in ("bide", "lockedmove", "rage")]
                stats["locked"] += int(row[LOCKED] != ([0, *locks].index(1) if any(locks) else 0))
                stats["trapping"] += int(not row[TRAPPING] and hidden >> 5 & 1)
    return None


def worker(job: tuple) -> tuple:
    first, count, flags = job
    env = FastEnv(1)
    command = ["node", str(HERE / "parity.js"), str(first), str(count), *flags]
    node = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    stats, failures = Counter(), []
    for line in node.stdout:
        game = json.loads(line)
        failure = check(env, game, stats, "--ou" not in flags)
        stats["games"] += 1
        if failure:  # keep the log around it, as player 1 saw it
            failure["log"] = []
            for j in range(max(0, failure["step"] - 1), failure["step"] + 1):
                failure["log"].append(f"-- update {j}, choices {game['steps'][j]['choices']}")
                lines = visible(game["steps"][j]["log"], "p1")
                failure["log"] += [x for x in lines if x.strip("|")]
            failures.append(failure)
    node.wait()
    return stats, failures


def check_games(first: int, games: int, flags: list) -> bool:
    workers = max(1, (os.cpu_count() or 2) - 2)
    share = -(-games // workers)
    jobs = [(first + k * share, min(share, games - k * share), flags) for k in range(workers)]
    stats, failures = Counter(), []
    with ProcessPoolExecutor(workers) as pool:
        for s, f in pool.map(worker, [job for job in jobs if job[1] > 0]):
            stats += s
            failures += f
    for f in failures[:5]:
        print(f"\ngame {f['game']}, update {f['step']}: {f['kind']} differs")
        print("\n".join(f"  {x}" for x in f["detail"][:12]))
        print("\n".join(f"    {x}" for x in f["log"][-30:]))
    games, updates, observations = stats["games"], stats["updates"], stats["observations"]
    print(f"\n{games:,} games, {updates:,} updates, {observations:,} observations")
    used = sorted((n, key[5:]) for key, n in stats.items() if key.startswith("move "))
    print(f"{len(used)} different moves were used, the rarest ({used[0][1]}) {used[0][0]:,} times")
    print(f"{len(failures):,} games differ" if failures else "everything matches Showdown")
    print(f"  RECHARGE was out of date in {stats['recharge']:,} of them:")
    print("  a flinch cancels a recharge without telling the players")
    print(f"  LOCKED was out of date in {stats['locked']:,}, and TRAPPING missed a trapping move")
    print(f"  in {stats['trapping']:,}")
    return not failures


def check_teams(battles: int) -> bool:
    """FastEnv's team builder against Showdown's: the same Pokémon and sets, equally often."""
    command = ["node", str(HERE / "parity.js"), "teams", str(battles)]
    output = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    showdown = json.loads(output)
    env = FastEnv(4096, seed=1)
    species, sets, ok = Counter(), Counter(), True
    for _ in range(-(-battles // env.n)):
        env.reset()
        teams = np.stack([env.battles[:, :144], env.battles[:, 184:328]], 1).reshape(env.n, 12, 24)
        if ((teams[:, :, 21] == fast_env._SPECIES["ditto"]).sum(1) > 1).any():
            print("a battle has two Dittos")
            ok = False
        for mon in teams.reshape(-1, 24):
            name = SPECIES_NAMES[mon[21]]
            moves = [(MOVE_NAMES[m], int(pp)) for m, pp in mon[10:18].reshape(4, 2) if m]
            key = tuple(sorted(m for m, _ in moves))
            table = {tuple(sorted(s["moves"])): s["stats"] for s in DATA["pokemon"][name]["sets"]}
            level = DATA["pokemon"][name]["level"]
            if key not in table or (pokemon_bytes(name, level, table[key], moves) != mon).any():
                print("not a Showdown Pokémon:", name, moves)
                ok = False
            species[name] += 1
            sets[f"{name}:{','.join(key)}"] += 1

    # Chi-squared tests against Showdown's own sample. A statistic more than four standard
    # deviations above its mean is a difference.
    n, m = sum(species.values()), sum(showdown["species"].values())
    print(f"{n:,} Pokémon here, {m:,} from Showdown")
    tests = [("Pokémon", species, showdown["species"]), ("set", sets, showdown["sets"])]
    for what, here, there in tests:
        keys = here.keys() | there.keys()
        chi, freedom = 0.0, len(keys) - 1
        for key in keys:
            a, b = here[key], there.get(key, 0)
            chi += (a / n - b / m) ** 2 / (a + b) * n * m
        print(f"  how often each {what} is picked: chi-squared {chi:.0f}, about {freedom} expected")
        ok &= chi < freedom + 4 * (2 * freedom) ** 0.5
    print("the team builder", "matches Showdown's" if ok else "differs from Showdown's")
    return bool(ok)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--games", type=int, default=2000)
    parser.add_argument("--first", type=int, default=0, help="first game's number, its seed")
    parser.add_argument("--stress", action="store_true", help="small teams for the rare cases")
    parser.add_argument("--teams", action="store_true", help="check the team builder instead")
    parser.add_argument("--ou", action="store_true", help="Gen 1 OU teams with any legal moves")
    parser.add_argument("--any", action="store_true", help="with --ou: any moves, banned ones too")
    args = parser.parse_args()
    if args.teams:
        sys.exit(not check_teams(40000))
    flags = ["--stress"] * args.stress + ["--ou"] * args.ou + ["--any"] * args.any
    sys.exit(not check_games(args.first, args.games, flags))
