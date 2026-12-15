"""Battle the Gen 1 OU Player against one of Metamon's models.

Start the server first, and install Metamon and its teams: see the README. Every pair of teams
is played twice, with the teams swapped, the way the pkmn.ai arena scores its matches.

    python ou_arena.py --opponent Minikazam --pairs 100
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import random
import secrets
import signal
import sys
from pathlib import Path

from poke_env import AccountConfiguration
from poke_env.teambuilder import Teambuilder

import player
from fast_env import _id
from random_battle import server_is_up

HERE = Path(__file__).parent
TEAMS = HERE / "data" / "metamon" / "teams" / "competitive" / "gen1ou"
METAMON_PYTHON = HERE / "metamon" / ".venv" / "bin" / "python"


class InOrder(Teambuilder):
    """The team files of a list, one per battle."""

    def __init__(self, files: list[Path]):
        self.teams = [self.join_team(self.parse_showdown_team(f.read_text())) for f in files]

    def yield_team(self) -> str:
        return self.teams.pop(0)


async def match(opponent: str, mine: list[Path], theirs: list[Path]) -> list[float]:
    """Plays one battle per team in the lists against one copy of the model. Returns the
    Player's score in each: 1 for a win, 0.5 for a tie, 0 for a loss."""
    names = [f"{who}{secrets.token_hex(4)}" for who in ("player", "metamon")]
    us = player.PPOPlayer(
        AccountConfiguration(names[0], None),
        battle_format="gen1ou",
        team=InOrder(mine),
        max_concurrent_battles=1,
        log_level=logging.ERROR,
    )
    while not us.ps_client.logged_in.is_set():  # be there before the model challenges
        await asyncio.sleep(0.1)
    them = await asyncio.create_subprocess_exec(
        METAMON_PYTHON, "-u", HERE / "metamon_side.py", opponent, names[1], names[0], *theirs,
        env=os.environ | {"METAMON_CACHE_DIR": str(HERE / "data" / "metamon")},
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )  # fmt: skip
    said = asyncio.create_task(them.stdout.read())
    played = asyncio.create_task(us.accept_challenges(names[1], len(mine)))
    try:
        await asyncio.wait([played, said], return_when=asyncio.FIRST_COMPLETED)
        if not played.done():  # the model has gone: the last result may still be on its way
            await asyncio.wait([played], timeout=10)
        if not played.done():
            sys.exit(f"\n{(await said).decode(errors='replace')}\nMetamon stopped.")
    finally:
        if them.returncode is None:
            them.kill()
    battles = list(us.battles.values())  # in the order they were played
    for battle, file in zip(battles, theirs):  # did the model bring the team we planned?
        if not all(p.species in _id(file.read_text()) for p in battle.opponent_team.values()):
            sys.exit(f"{battle.battle_tag}: the model did not use {file.name}")
    for battle in battles:  # a battle the model gave up or let the clock decide is no real win
        gave_up = [m[2] for m in battle._replay_data if len(m) > 2 and m[1] == "-message"]
        if any(text.endswith((" forfeited.", " lost due to inactivity.")) for text in gave_up):
            print(f"{battle.battle_tag}: {gave_up[-1]}")
    return [1 if b.won else 0 if b.lost else 0.5 for b in battles]


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--opponent", default="Minikazam", help="Minikazam, TaurosV0, ...")
    parser.add_argument("--pairs", type=int, default=100, help="pairs of teams: two battles each")
    parser.add_argument("--checkpoint", default=str(player.OU_CHECKPOINT), help="the Player to use")
    parser.add_argument("--teams", default=str(TEAMS), help="folder of team files")
    parser.add_argument("--copies", type=int, default=4, help="copies of the model to run at once")
    parser.add_argument("--seed", type=int, default=0, help="for the choice of teams")
    parser.add_argument("--ahead", type=int, default=6, help="turns to look ahead; 0 for none")
    args = parser.parse_args()
    # stopped from outside: leave through every match's "finally", which stops its model
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, sys.exit, "Stopped.")
    files = sorted(Path(args.teams).rglob("*_team"))
    if not METAMON_PYTHON.exists() or len(files) < 2:
        sys.exit('Metamon or its teams are missing. See "Run the Metamon models" in the README.')
    if not server_is_up():
        sys.exit('No Showdown server on localhost:8000. See "Run a battle" in the README.')
    player.PPOPlayer.policy = player.load(args.checkpoint)
    player.PPOPlayer.ahead = args.ahead
    if args.ahead > 0 and not player.lookahead:
        sys.exit(f"No look-ahead here ({player.NO_LOOKAHEAD}). --ahead 0 plays the network alone.")
    player.torch.set_num_threads(1)

    draw = random.Random(args.seed)
    pairs = [draw.sample(files, 2) for _ in range(args.pairs)]
    share = -(-len(pairs) // args.copies)
    jobs = []
    for k in range(0, len(pairs), share):
        mine = [team for a, b in pairs[k : k + share] for team in (a, b)]
        theirs = [team for a, b in pairs[k : k + share] for team in (b, a)]
        jobs.append(match(args.opponent, mine, theirs))
    scores = [score for part in await asyncio.gather(*jobs) for score in part]

    n, won = len(scores), sum(scores)
    by_pair = [scores[i] + scores[i + 1] for i in range(0, n, 2)]
    mean = won / n
    # a pair's two battles share their teams, so the pairs are what varies independently
    spread = sum((s / 2 - mean) ** 2 for s in by_pair) / max(len(by_pair) - 1, 1)
    error = (spread / len(by_pair)) ** 0.5
    print(f"player vs {args.opponent}: won {scores.count(1)}, lost {scores.count(0)}, "
          f"tied {scores.count(0.5)} of {n} = {mean:.1%}, give or take {error:.1%}")  # fmt: skip
    print(f"pairs of teams: won both {by_pair.count(2)}, one each {by_pair.count(1)}, "
          f"lost both {by_pair.count(0)}")  # fmt: skip


if __name__ == "__main__":
    asyncio.run(main())
