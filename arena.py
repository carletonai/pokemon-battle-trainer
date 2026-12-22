"""Battle bots against each other and print each one's win rate.

Start the server first: see "Run a battle" in the README.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import secrets
import sys
from itertools import combinations
from pathlib import Path

from poke_env import AccountConfiguration
from poke_env.player import MaxBasePowerPlayer, Player, RandomPlayer, SimpleHeuristicsPlayer

from random_battle import FORMAT, server_is_up

# Add your own bot here to rank it.
BOTS = {
    "random": RandomPlayer,
    "max-damage": MaxBasePowerPlayer,
    "heuristics": SimpleHeuristicsPlayer,
}

# Foul Play is not a poke-env bot: it runs as its own program and challenges ours.
# See "Battle Foul Play" in the README.
FOUL_PLAY = "foul-play"
FOUL_PLAY_DIR = Path(__file__).parent / "foul-play"
FOUL_PLAY_PYTHON = FOUL_PLAY_DIR / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
FOUL_PLAY_SETS = FOUL_PLAY_DIR / "fp" / "data" / "pkmn_sets_cache" / f"{FORMAT}.json"

# The Player we train needs PyTorch and a trained network, so it is only loaded when named.
# See "Train the Player" in the README.
PLAYER = "player"


def new_player(bot: str) -> Player:
    if bot == PLAYER:
        from player import PPOPlayer

        BOTS[PLAYER] = PPOPlayer
    return BOTS[bot](
        # A new name each time, or Showdown puts us back into an old unfinished battle.
        AccountConfiguration(f"arena {secrets.token_hex(4)}", None),
        battle_format=FORMAT,
        max_concurrent_battles=10,
        log_level=logging.ERROR,  # hide poke-env's harmless warnings about Gen 1 moves
    )


async def run_foul_play(username: str, opponent: str, n: int) -> None:
    """Run one copy of Foul Play until it has challenged the opponent n times."""
    process = await asyncio.create_subprocess_exec(
        FOUL_PLAY_PYTHON, "run.py",
        "--websocket-uri", "ws://localhost:8000/showdown/websocket",
        "--ps-username", username,
        "--bot-mode", "challenge_user",
        "--user-to-challenge", opponent,
        "--pokemon-format", FORMAT,
        "--run-count", str(n),
        "--log-level", "CRITICAL",  # it logs every thought otherwise
        cwd=FOUL_PLAY_DIR,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )  # fmt: skip
    try:
        _, errors = await process.communicate()
    finally:
        if process.returncode is None:  # we are being stopped early
            process.kill()
    if process.returncode:
        sys.exit(f"\n{errors.decode(errors='replace')}\nFoul Play stopped with the error above.")


def foul_play_sets_ok() -> bool:
    try:  # a failed download leaves {}, and a stopped copy can leave the file cut short
        return bool(json.loads(FOUL_PLAY_SETS.read_text()))
    except (OSError, ValueError):
        return False


async def fetch_foul_play_sets() -> None:
    """Have Foul Play download its random-battle sets once, before several copies race to."""
    if foul_play_sets_ok():
        return
    FOUL_PLAY_SETS.unlink(missing_ok=True)
    process = await asyncio.create_subprocess_exec(
        FOUL_PLAY_PYTHON, "-c",
        f"from fp.data.sets.randbats import get_randbats_sets_file; get_randbats_sets_file({FORMAT!r})",
        cwd=FOUL_PLAY_DIR,
        stderr=asyncio.subprocess.PIPE,
    )  # fmt: skip
    try:
        _, errors = await asyncio.wait_for(process.communicate(), 60)
    except TimeoutError:
        errors = b"The download took more than a minute."
    finally:
        if process.returncode is None:  # too slow, or we are being stopped early
            process.kill()
    if process.returncode or not foul_play_sets_ok():
        FOUL_PLAY_SETS.unlink(missing_ok=True)
        sys.exit(f"\n{errors.decode(errors='replace')}\nFoul Play could not get its sets.")


async def battle_foul_play(bot: str, n: int) -> list[Player]:
    """Battle a bot against Foul Play n times and return the players that hold the results."""
    await fetch_foul_play_sets()
    # Foul Play plays one battle at a time and thinks for a fixed time each turn, so
    # run several copies, but leave two cores free or it gets less thinking done.
    # Each copy gets its own player because Showdown stops at 3 waiting challenges.
    copies = min(n, max(1, (os.cpu_count() or 1) - 2))
    battles = [n // copies + (i < n % copies) for i in range(copies)]
    players = [new_player(bot) for _ in battles]
    names = [f"foulplay{secrets.token_hex(4)}" for _ in battles]
    await asyncio.gather(
        *(player.accept_challenges(name, k) for player, name, k in zip(players, names, battles)),
        *(run_foul_play(name, player.username, k) for player, name, k in zip(players, names, battles)),
    )
    return players


async def battle(a: str, b: str, n: int) -> tuple[int, int, int]:
    """Play n battles between two bots and return a's wins, losses and ties."""
    if a == FOUL_PLAY:
        wins, losses, ties = await battle(b, a, n)
        return losses, wins, ties
    if b == FOUL_PLAY:
        players = await battle_foul_play(a, n)
    else:
        players = [new_player(a)]
        await players[0].battle_against(new_player(b), n_battles=n)
    return (
        sum(player.n_won_battles for player in players),
        sum(player.n_lost_battles for player in players),
        sum(player.n_tied_battles for player in players),
    )


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--battles", type=int, default=500, help="battles per pair of bots")
    parser.add_argument(
        "--bots",
        nargs="+",
        choices=[*BOTS, PLAYER, FOUL_PLAY],
        default=list(BOTS),
        metavar="BOT",
        help=f"bots to battle, from {', '.join([*BOTS, PLAYER, FOUL_PLAY])} (default: the first three)",
    )
    args = parser.parse_args()
    n, bots = args.battles, list(dict.fromkeys(args.bots))
    if len(bots) < 2:
        parser.error("--bots needs at least two different bots")
    if FOUL_PLAY in bots and not FOUL_PLAY_PYTHON.exists():
        sys.exit('Foul Play is not installed. See "Battle Foul Play" in the README.')
    if PLAYER in bots and not (Path(__file__).parent / "data/player.pt").exists():
        sys.exit('No trained Player. See "Train the Player" in the README.')
    if not server_is_up():
        sys.exit('No Showdown server on localhost:8000. See "Run a battle" in the README.')

    score = {name: {} for name in bots}  # score[a][b]: a's wins over b, a tie is half a win
    for a, b in combinations(bots, 2):
        print(f"{a} vs {b}: ", end="", flush=True)
        wins, losses, ties = await battle(a, b, n)
        print(f"won {wins}, lost {losses}, tied {ties}")
        score[a][b], score[b][a] = wins + ties / 2, losses + ties / 2

    rate = {name: sum(score[name].values()) / (n * (len(bots) - 1)) for name in bots}
    print(f"\n{FORMAT}, {n} battles per pair, a tie counts as half a win\n")
    w = max(map(len, bots)) + 2  # column width
    print(f"{'':3}{'bot':{w}}{'win rate':>10}" + "".join(f"{'vs ' + b:>{w + 4}}" for b in bots))
    for rank, a in enumerate(sorted(bots, key=rate.get, reverse=True), 1):
        cells = ["-" if a == b else f"{score[a][b] / n:.1%}" for b in bots]
        print(f"{rank:<3}{a:{w}}{rate[a]:>10.1%}" + "".join(f"{cell:>{w + 4}}" for cell in cells))


if __name__ == "__main__":
    asyncio.run(main())
