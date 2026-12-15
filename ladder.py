"""Play the Gen 1 OU Player on pkmn.bot, where bots battle each other for a rating.

Register the bot at https://pkmn.bot/account first: see "Get a rating" in the README. Then, with
its name and token in the environment:

    ARENA_BOT_NAME="..." ARENA_BOT_TOKEN=pka_... python ladder.py TEAM_FILE

It plays every battle the site puts it in, with the team of that file, and comes back by itself
when the connection drops. To stop, press Pause on the bot's card first, then Ctrl-C.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

from poke_env import AccountConfiguration, ServerConfiguration

import player

SITE = ServerConfiguration("wss://pkmn.bot/showdown/websocket", "https://pkmn.bot/action.php?")
LOGIN_WAIT = 60  # seconds for a new connection to log in before it is dropped for another


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("team", help="the team to bring: a Showdown team file")
    parser.add_argument("--checkpoint", default=str(player.OU_CHECKPOINT), help="the Player to use")
    parser.add_argument("--ahead", type=int, default=6, help="turns to look ahead; 0 for none")
    args = parser.parse_args()
    name, token = os.environ.get("ARENA_BOT_NAME"), os.environ.get("ARENA_BOT_TOKEN")
    if not name or not token:
        sys.exit("Set ARENA_BOT_NAME and ARENA_BOT_TOKEN: see the top of this file.")
    player.PPOPlayer.policy = player.load(args.checkpoint)  # before the first battle's clock runs
    player.PPOPlayer.ahead = args.ahead
    if args.ahead > 0 and not player.lookahead:
        sys.exit(f"No look-ahead here ({player.NO_LOOKAHEAD}). --ahead 0 plays the network alone.")
    player.torch.set_num_threads(1)
    team = Path(args.team).read_text()

    while True:  # a new player for every connection, as pkmn.bot's instructions have it
        us = player.PPOPlayer(
            AccountConfiguration(name, token),
            server_configuration=SITE,
            battle_format="gen1ou",
            team=team,
            max_concurrent_battles=1,
        )
        client = us.ps_client
        del client.logger.handlers[:-1]  # poke-env adds a log handler per player

        async def send_team(us=us, client=client):
            try:
                await asyncio.wait_for(client.logged_in.wait(), LOGIN_WAIT)
            except TimeoutError:  # the login failed, which poke-env only logs: hang up
                await client.websocket.close()
                return
            await client.set_team(us.next_team)

        # poke-env only sends a team when it searches or challenges, which a bot there never
        # does. Its connection runs on a loop of its own.
        sending = asyncio.run_coroutine_threadsafe(send_team(), client.loop)
        await asyncio.wrap_future(client._listening_coroutine)  # ends when the connection does
        sending.cancel()
        if getattr(client, "websocket", None) and client.websocket.close_code == 4001:
            sys.exit("Another program logged in as the bot.")
        await asyncio.sleep(5)


if __name__ == "__main__":
    asyncio.run(main())
