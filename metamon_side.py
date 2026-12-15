"""Metamon's half of ou_arena.py, which starts it with Metamon's own Python.

One of Metamon's models challenges a player in Gen 1 OU, with the next team of a list in each
battle:

    python metamon_side.py <model> <its name> <the player's name> <team file>...
"""

import sys
import warnings
from functools import partial
from pathlib import Path

warnings.filterwarnings("ignore")

from metamon.env import TeamSet  # noqa: E402
from metamon.rl.metamon_to_amago import make_challenge_env  # noqa: E402
from metamon.rl.pretrained import get_pretrained_model  # noqa: E402


class InOrder(TeamSet):
    """The team files of a list, one per battle, instead of one at random."""

    def use(self, files):
        self.files = files

    def yield_team(self) -> str:
        self._most_recent_team_file, *self.files = self.files
        text = Path(self._most_recent_team_file).read_text()
        return self.join_team(self.parse_showdown_team(text))


model, name, opponent, *files = sys.argv[1:]
pretrained = get_pretrained_model(model)
agent = pretrained.initialize_agent(log=False)
agent.env_mode, agent.parallel_actors, agent.verbose = "sync", 1, False
teams = InOrder(str(Path(files[0]).parents[1]), "gen1ou")
teams.use(files)
make_env = partial(
    make_challenge_env,
    battle_format="gen1ou",
    num_battles=len(files),
    observation_space=pretrained.observation_space,
    action_space=pretrained.action_space,
    reward_function=pretrained.reward_function,
    player_team_set=teams,
    player_username=name,
    opponent_username=opponent,
    role="challenger",
    print_battle_bar=False,
)
agent.evaluate_test([make_env], timesteps=len(files) * 1000, episodes=len(files))
