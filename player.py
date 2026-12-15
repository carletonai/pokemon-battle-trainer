"""The Player: a tiny transformer that reads a FastEnv observation and picks an action.

train.py trains it by self-play on the fast engine. PPOPlayer plays it on the battle server:
see "Train the Player" in the README.

The network reads 17 tokens: one for the whole battle, one per Pokémon (12) and one per move of
its own Pokémon in battle (4). Besides the observation, each of the opponent's Pokémon gets
beliefs: how likely each move is to be in its set given the moves it has shown, and the stats
those sets give it. In random battles the sets are the ones Showdown builds; in Gen 1 OU they
are the ones people use most. The network is also told the rules it would otherwise have to
discover: every Pokémon's types, every move's type, power and accuracy, and roughly what each
move does to the opposing Pokémon in battle. It scores an action from that action's own token (a
move or one of its Pokémon to switch to), and from the battle's token it says who is winning and
guesses the opponent's next action. The guess is only there to make it think about the opponent.
"""

from __future__ import annotations

import traceback

import numpy as np
import torch
from torch import nn

import fast_env
from fast_env import ACTIVE, ASLEEP, BOOST, CONFUSED, CONVERTED, DISABLED, FOCUSENERGY, FORM, HP
from fast_env import LASTMOVE, LEECHSEED, LEVEL, LOCKED, MAXHP, MIST, MOVE, MOVE_NAMES, PP, RESTING
from fast_env import SPECIES, SPECIES_NAMES, STAT, STATUS, TOXIC, TRAPPING, USED

CHECKPOINT = fast_env.HERE / "data" / "player.pt"
OU_CHECKPOINT = fast_env.HERE / "data" / "player-ou.pt"
SPECIAL = ["Fire", "Water", "Grass", "Electric", "Psychic", "Ice", "Dragon"]  # use Special
# Moves the usual damage sum gets wrong. For some the power counts more than once: they nearly
# always land a critical hit, halve the target's Defense, or hit several times.
TIMES = dict.fromkeys(["slash", "razorleaf", "crabhammer", "karatechop"], 1.9)
TIMES |= dict.fromkeys(["explosion", "selfdestruct", "doublekick", "twineedle", "bonemerang"], 2)
TIMES |= dict.fromkeys(["pinmissile", "furyattack", "furyswipes", "doubleslap", "cometpunch"], 3)
TIMES |= {"barrage": 3, "spikecannon": 3}
BY_LEVEL = ["seismictoss", "nightshade"]  # take the user's level in HP
HALVES = ["superfang"]  # takes half the HP that is left
FIXED = {"sonicboom": 20, "dragonrage": 40}  # always take this much
WAVE = fast_env._MOVES["thunderwave"]  # obeys one line of the type chart: it cannot touch Ground

# The opponent's next action as the player can name it: a move by its number (0 when all it can
# do is carry on), then a switch to the first to sixth Pokémon it has shown, then to a new one.
GUESSES = len(MOVE_NAMES) + 7


class Policy(nn.Module):
    """obs [B, 12, FEATURES] and mask [B, ACTIONS] -> the score of each action [B, ACTIONS]
    (-inf where the mask rules it out), who is winning [B] from -1 to 1, and the score of each
    guess at the opponent's next action [B, GUESSES]."""

    def __init__(self, width: int = 128, layers: int = 3, ou: bool = False):
        super().__init__()
        self.config = {"width": width, "layers": layers, "ou": ou}
        self.ou = ou
        pp = torch.ones(len(MOVE_NAMES))
        for name, most in fast_env.DATA["pp"].items():
            pp[fast_env._MOVES[name]] = most
        self.register_buffer("max_pp", pp, persistent=False)
        # the sets a Pokémon may have and the stats they give it: in OU the species alone says
        chance, moves = fast_env.ou_sets() if ou else (fast_env.SET_CHANCE, fast_env.SET_MOVES)
        stats = fast_env.OU_STATS if ou else fast_env.SET_STATS
        self.register_buffer("set_chance", torch.tensor(chance), persistent=False)
        self.register_buffer("set_moves", torch.tensor(moves).long(), persistent=False)
        self.register_buffer("set_stats", torch.tensor(stats).float(), persistent=False)
        # What the game's rules say. Type 15 is no type; kind is a move's type, power and accuracy
        types = fast_env._TYPES
        kind, move_type = torch.zeros(len(MOVE_NAMES), 17), torch.full((len(MOVE_NAMES),), 15)
        for name, (its_type, power, accuracy) in fast_env.DATA["moveData"].items():
            move = fast_env._MOVES[name]
            if its_type in types:
                kind[move, types.index(its_type)], move_type[move] = 1, types.index(its_type)
            kind[move, 15:] = torch.tensor([power, accuracy]) / 100
        chart = torch.ones(16, 16)  # [attack, defender]
        for attack, row in fast_env.DATA["chart"].items():
            for defender, times in row.items():
                chart[types.index(attack), types.index(defender)] = times
        its_types = torch.full((len(SPECIES_NAMES), 2), 15)
        for name, found in fast_env.DATA["types"].items():
            found = [types.index(t) for t in found]
            its_types[fast_env._SPECIES[name], : len(found)] = torch.tensor(found)
        special = torch.tensor([t in SPECIAL for t in [*types, ""]])
        times = torch.tensor([float(TIMES.get(m, 1)) for m in MOVE_NAMES])
        by_level = torch.tensor([m in BY_LEVEL for m in MOVE_NAMES])
        halves = torch.tensor([m in HALVES for m in MOVE_NAMES])
        fixed = torch.tensor([float(FIXED.get(m, 0)) for m in MOVE_NAMES])
        # the type chart does not apply to those, to Counter, or to a move without power
        plain = by_level | halves | (fixed > 0) | (kind[:, 15] == 0)
        plain |= torch.tensor([m == "counter" for m in MOVE_NAMES])
        for name, table in [("times", times), ("by_level", by_level), ("halves", halves)]:
            self.register_buffer(name, table, persistent=False)
        self.register_buffer("fixed", fixed, persistent=False)
        self.register_buffer("plain", plain, persistent=False)
        for name, table in [("kind", kind), ("move_type", move_type), ("chart", chart)]:
            self.register_buffer(name, table, persistent=False)
        self.register_buffer("its_types", its_types, persistent=False)
        self.register_buffer("special", special, persistent=False)

        self.species = nn.Embedding(len(SPECIES_NAMES), width, padding_idx=0)
        self.form = nn.Embedding(len(SPECIES_NAMES), width, padding_idx=0)
        self.status = nn.Embedding(len(fast_env.STATUSES), width)
        self.move = nn.Embedding(len(MOVE_NAMES), width, padding_idx=0)
        self.lastmove = nn.Embedding(len(MOVE_NAMES), width, padding_idx=0)
        # of a move: PP left, whether we are told, times picked, its kind, and what it would do
        # to the opposing Pokémon in battle
        self.about = nn.Linear(3 + 17 + 5, width)
        self.types = nn.Linear(16, width, bias=False)
        self.possible = nn.Linear(len(MOVE_NAMES), width, bias=False)  # the chance of each move
        # Gen 1 OU has moves random battles leave out: their columns, and the move Disable hit
        self.numbers = nn.Linear(22 + 8 * ou, width)
        if ou:
            self.disabled = nn.Embedding(len(MOVE_NAMES), width, padding_idx=0)
            nn.init.zeros_(self.disabled.weight)
        self.legal = nn.Embedding(2, width)  # may the action be taken?
        self.place = nn.Parameter(torch.zeros(17, width))
        layer = nn.TransformerEncoderLayer(
            width, 4, 2 * width, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
        )
        norm = nn.LayerNorm(width)
        self.encoder = nn.TransformerEncoder(layer, layers, norm, enable_nested_tensor=False)
        self.act = nn.Linear(width, 1)
        self.value = nn.Linear(width, 1)
        self.guess = nn.Linear(width, GUESSES)
        nn.init.normal_(self.place, std=0.02)
        nn.init.normal_(self.act.weight, std=0.01)  # start by picking every action equally often

    def beliefs(self, opponent: torch.Tensor) -> torch.Tensor:
        """fast_env.beliefs on the GPU: the chance of each set [B, 6, MAX_SETS]."""
        species, shown = opponent[..., SPECIES], opponent[..., MOVE : MOVE + 4]
        has = (self.set_moves[species][..., None] == shown[:, :, None, None]).any(-2)
        fits = has | (shown == 0)[:, :, None]  # the set has the move shown
        if self.ou:  # people's sets are not a full list: one a move short is unlikely, not out
            chance = self.set_chance[species] * torch.where(fits, 1.0, 1e-3).prod(-1)
        else:
            chance = self.set_chance[species] * fits.all(-1)
        return chance / chance.sum(-1, keepdim=True).clamp(min=1e-30)

    def read(self, obs: torch.Tensor):
        """What the rules and the beliefs add to obs [B, 12, FEATURES], which is in whole numbers:
        every Pokémon's full HP [B, 12], its other stats [B, 12, 4] and its types [B, 12, 2], the
        chance of each move for each of the opponent's Pokémon [B, 6, moves], and five numbers on
        what each move does to the opposing Pokémon in battle [B, 12, 4, 5]. The fourth of those
        is the share of its full HP the move takes."""
        own, opponent, batch = obs[:, :6], obs[:, 6:], len(obs)

        # Beliefs about each of the opponent's Pokémon: its likely moves and stats
        belief = self.beliefs(opponent)
        sets = self.set_moves[opponent[..., SPECIES]].flatten(-2)
        possible = belief.new_zeros(batch, 6, len(MOVE_NAMES))
        possible = possible.scatter_add(-1, sets, belief.repeat_interleave(4, -1))
        possible[..., 0] = 0  # no move
        stats = self.set_stats[opponent[..., SPECIES]]
        if not self.ou:
            stats = (belief[..., None] * stats).sum(-2)

        max_hp = torch.cat([own[..., MAXHP], stats[..., 0]], 1).float()
        stats = torch.cat([own[..., STAT : STAT + 4], stats[..., 1:]], 1)
        hp = obs[..., HP] / obs[..., MAXHP].clamp(min=1)
        moves = obs[..., MOVE : MOVE + 4]

        # Each move against the opposing Pokémon in battle: does it work on its types, does the
        # user's own type strengthen it, and about how much of its HP it takes (no boosts)
        active = obs[..., ACTIVE].view(batch, 2, 6)
        foe = (active.argmax(-1) + torch.tensor([0, 6], device=obs.device)).flip(1)
        foe = foe.repeat_interleave(6, 1)  # for each Pokémon, the row of the one it faces
        there = active.any(-1).flip(1).repeat_interleave(6, 1)[..., None]
        types = self.its_types[torch.where(obs[..., FORM] > 0, obs[..., FORM], obs[..., SPECIES])]
        first, second = obs[..., CONVERTED] - 1 & 15, obs[..., CONVERTED] - 1 >> 4
        second = torch.where(second == first, 15, second)  # Conversion gave it other types
        types = torch.where(obs[..., CONVERTED, None] > 0, torch.stack([first, second], -1), types)
        foe_types = types.gather(1, foe[..., None].expand(-1, -1, 2))[:, :, None]
        move_type = self.move_type[moves]
        plain = self.plain[moves]
        works = self.chart[move_type[..., None], foe_types].prod(-1)
        works = works.masked_fill(plain & ((moves != WAVE) | (works > 0)), 1)
        boost = (move_type[..., None] == types[:, :, None]).any(-1) & (move_type < 15) & ~plain
        special = self.special[move_type]
        foe_stats = stats.gather(1, foe[..., None].expand(-1, -1, 4))
        attack = torch.where(special, stats[..., 3:], stats[..., :1])
        defense = torch.where(special, foe_stats[..., 3:], foe_stats[..., 1:2])
        power = self.kind[moves][..., 15] * 100
        damage = (2 * obs[..., LEVEL, None] // 5 + 2) * power * attack / defense.clamp(min=1)
        damage = (damage / 50 + 2) * (power > 0) * (1 + 0.5 * boost) * works * self.times[moves]
        foe_hp = max_hp.gather(1, foe)[..., None]
        left = (foe_hp * hp.gather(1, foe)[..., None]).clamp(min=1)
        damage = torch.where(self.by_level[moves], obs[..., LEVEL, None].float(), damage)
        damage = torch.where(self.fixed[moves] > 0, self.fixed[moves], damage)
        damage = torch.where(self.halves[moves], left / 2, damage) * there
        against = [works == 0, works.clamp(min=0.25).log2() / 2, boost]
        against += [(damage / foe_hp.clamp(min=1)).clamp(max=2), (damage / left).clamp(max=2)]
        return max_hp, stats, types, possible, torch.stack(against, -1) * there[..., None]

    def forward(self, obs: torch.Tensor, mask: torch.Tensor):
        obs = obs.long()
        own, batch = obs[:, :6], len(obs)
        max_hp, stats, types, possible, against = self.read(obs)
        numbers = [
            obs[..., LEVEL, None] / 100,
            obs[..., HP, None] / obs[..., MAXHP, None].clamp(min=1),
            max_hp[..., None] / 512,
            stats / 512,
            obs[..., ASLEEP, None] / 7,
            obs[..., [RESTING, ACTIVE]],
            obs[..., BOOST : BOOST + 6] / 6,
            obs[..., CONFUSED:FORM],
        ]
        if self.ou:
            numbers += [obs[..., [LEECHSEED, MIST, FOCUSENERGY]], obs[..., TOXIC, None] / 8]
            numbers += [obs[..., LOCKED, None] == torch.arange(1, 4, device=obs.device)]
            numbers += [obs[..., TRAPPING, None] / 4]

        moves, pp = obs[..., MOVE : MOVE + 4], obs[..., PP : PP + 4]
        most = self.max_pp[moves]
        told = (pp.sum(-1, keepdim=True) > 0).expand_as(pp)
        pp = torch.stack([pp / most, told, obs[..., USED : USED + 4] / most], -1)
        about = torch.cat([pp, self.kind[moves], against], -1)
        slots = self.move(moves) + self.about(about) * (moves > 0)[..., None]  # [B, 12, 4, width]

        pokemon = (
            self.species(obs[..., SPECIES])
            + self.form(obs[..., FORM])
            + self.status(obs[..., STATUS])
            + self.lastmove(obs[..., LASTMOVE])
            + self.numbers(torch.cat(numbers, -1))
            + self.types(nn.functional.one_hot(types, 16).sum(-2).float())
            + slots.sum(-2)
            + torch.cat([self.legal(mask[:, 4:].long()), self.possible(possible)], 1)
        )
        if self.ou:
            pokemon = pokemon + self.disabled(obs[..., DISABLED])
        active = own[..., ACTIVE]  # all zeros while it replaces a fainted Pokémon
        mine = slots[torch.arange(batch), active.argmax(-1)] * active.any(-1)[:, None, None]
        mine = mine + self.legal(mask[:, :4].long())
        battle = pokemon.new_zeros(batch, 1, pokemon.shape[-1])
        # On a GPU the transformer runs in 16-bit numbers: it is where the time goes
        with torch.autocast(obs.device.type, dtype=torch.bfloat16, enabled=obs.is_cuda):
            out = self.encoder(torch.cat([battle, pokemon, mine], 1) + self.place)
        out = out.float()

        allowed = mask.clone()
        allowed[:, 0] |= ~mask.any(-1)  # nothing to choose: a stand-in action, which is ignored
        scores = self.act(torch.cat([out[:, 13:], out[:, 1:7]], 1)).squeeze(-1)
        scores = scores.masked_fill(~allowed, float("-inf"))
        return scores, torch.tanh(self.value(out[:, 0])).squeeze(-1), self.guess(out[:, 0])


def load(path=CHECKPOINT, device: str = "cpu") -> Policy:
    saved = torch.load(path, map_location=device, weights_only=True)
    policy = Policy(**saved["config"]).to(device)
    policy.load_state_dict(saved["policy"])
    return policy.eval()


try:
    from poke_env.player import Player, SingleBattleOrder
except ImportError:  # training does not need poke-env
    Player = object
try:  # a look ahead needs the fast engine and the teams ou_teams.js wrote
    import lookahead

    lookahead.teams()
except OSError as error:
    lookahead, NO_LOOKAHEAD = None, error  # the reason, for whoever asks for a look ahead
RNG = np.random.default_rng()


class PPOPlayer(Player):
    """The trained Player on the battle server. It draws its action as it did in training:
    always taking the top score is weaker, and two copies doing so can switch back and forth
    for a thousand turns."""

    policy = None  # shared by every copy
    ahead = 0  # in Gen 1 OU, the turns to look ahead before each choice: see lookahead.py

    def run(self, obs, mask):
        with torch.no_grad():
            scores, value, _ = self.policy(torch.tensor(obs), torch.tensor(mask))
        return scores.numpy(), value.numpy()

    def choose_move(self, battle):
        if PPOPlayer.policy is None:
            PPOPlayer.policy = load(OU_CHECKPOINT if battle.format.endswith("ou") else CHECKPOINT)
            torch.set_num_threads(1)  # one battle at a time is small work: leave the cores free
        obs, mask, view = fast_env.observe(battle)
        if not mask.any():
            return self.choose_random_move(battle)
        obs, mask = obs[None], mask[None]
        scores = self.run(obs, mask)[0]
        if lookahead and self.ahead > 0 and self.policy.ou:
            try:
                scores = lookahead.search(self.run, obs, mask, scores, RNG, self.ahead)[0]
            except Exception:  # a bug there must not cost the battle: the network's own choice
                traceback.print_exc()
        action = torch.distributions.Categorical(logits=torch.tensor(scores)).sample()
        return SingleBattleOrder("/choose " + view.choice(int(action)))
