"""The Player as the pkmn.ai arena runs it: one battle, Showdown's lines in, choices out.

    python agent.py weights.npz                           plays one battle on stdin and stdout
    python agent.py weights.npz --export data/player-ou.pt    writes weights.npz first (needs torch)

It needs only numpy: Lite is player.Policy's forward pass again without PyTorch, which is too big
for the arena's bundle. See "Enter the arena" in the README.
"""

from __future__ import annotations

import json
import os
import select
import sys
import traceback

import numpy as np

from fast_env import ACTIVE, ASLEEP, BOOST, CONFUSED, CONVERTED, DISABLED, FOCUSENERGY, FORM, HP
from fast_env import LASTMOVE, LEECHSEED, LEVEL, LOCKED, MAXHP, MIST, MOVE, PP, RESTING, SPECIES
from fast_env import STAT, STATUS, TOXIC, TRAPPING, USED, View, _MOVES

WAVE = _MOVES["thunderwave"]


def _erf(x):  # Abramowitz and Stegun 7.1.26, good to 1.5e-7
    t = 1 / (1 + 0.3275911 * np.abs(x))
    poly = 1.421413741 + t * (-1.453152027 + t * 1.061405429)
    poly = t * (0.254829592 + t * (-0.284496736 + t * poly))
    return np.sign(x) * (1 - poly * np.exp(-x * x))


def _norm(x, weight, bias):
    x = x - x.mean(-1, keepdims=True)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * weight + bias


class Lite:
    """player.Policy from a file export() wrote. scores(obs, mask) takes obs [B, 12, FEATURES]
    and mask [B, ACTIONS] and returns each action's score [B, ACTIONS], -inf where the mask rules
    it out, and who is winning [B] from -1 to 1."""

    def __init__(self, path):
        with np.load(path) as file:
            self.w = {name: file[name] for name in file.files}
        self.ou, self.layers = bool(self.w["ou"]), int(self.w["layers"])

    def linear(self, name, x):
        x = x @ self.w[name + ".weight"].T
        return x + self.w[name + ".bias"] if name + ".bias" in self.w else x

    def read(self, obs):
        """player.Policy.read, line for line."""
        w, batch = self.w, len(obs)
        own, opponent = obs[:, :6], obs[:, 6:]
        species, shown = opponent[..., SPECIES], opponent[..., MOVE : MOVE + 4]
        sets = w["set_moves"][species]  # [B, 6, sets, 4]
        fits = (sets[..., None] == shown[:, :, None, None]).any(-2) | (shown == 0)[:, :, None]
        if self.ou:
            belief = w["set_chance"][species] * np.where(fits, 1.0, 1e-3).prod(-1)
        else:
            belief = w["set_chance"][species] * fits.all(-1)
        belief = belief / np.maximum(belief.sum(-1, keepdims=True), 1e-30)
        possible = np.zeros((batch, 6, len(w["max_pp"])))
        rows = np.arange(batch)[:, None, None], np.arange(6)[None, :, None]
        np.add.at(possible, (*rows, sets.reshape(batch, 6, -1)), np.repeat(belief, 4, -1))
        possible[..., 0] = 0
        stats = w["set_stats"][species]
        if not self.ou:
            stats = (belief[..., None] * stats).sum(-2)

        max_hp = np.concatenate([own[..., MAXHP], stats[..., 0]], 1).astype(float)
        stats = np.concatenate([own[..., STAT : STAT + 4], stats[..., 1:]], 1)
        hp = obs[..., HP] / np.maximum(obs[..., MAXHP], 1)
        moves = obs[..., MOVE : MOVE + 4]

        active = obs[..., ACTIVE].reshape(batch, 2, 6)
        foe = np.repeat((active.argmax(-1) + [0, 6])[:, ::-1], 6, 1)
        there = np.repeat(active.any(-1)[:, ::-1], 6, 1)[..., None]
        types = w["its_types"][np.where(obs[..., FORM] > 0, obs[..., FORM], obs[..., SPECIES])]
        first, second = obs[..., CONVERTED] - 1 & 15, obs[..., CONVERTED] - 1 >> 4
        second = np.where(second == first, 15, second)
        types = np.where(obs[..., CONVERTED, None] > 0, np.stack([first, second], -1), types)
        foe_types = np.take_along_axis(types, foe[..., None], 1)[:, :, None]
        move_type, plain = w["move_type"][moves], w["plain"][moves]
        works = w["chart"][move_type[..., None], foe_types].prod(-1)
        works = np.where(plain & ((moves != WAVE) | (works > 0)), 1, works)
        boost = (move_type[..., None] == types[:, :, None]).any(-1) & (move_type < 15) & ~plain
        special = w["special"][move_type]
        foe_stats = np.take_along_axis(stats, foe[..., None], 1)
        attack = np.where(special, stats[..., 3:], stats[..., :1])
        defense = np.where(special, foe_stats[..., 3:], foe_stats[..., 1:2])
        power = w["kind"][moves][..., 15] * 100
        level = obs[..., LEVEL, None]
        damage = (2 * level // 5 + 2) * power * attack / np.maximum(defense, 1)
        damage = (damage / 50 + 2) * (power > 0) * (1 + 0.5 * boost) * works * w["times"][moves]
        foe_hp = np.take_along_axis(max_hp, foe, 1)[..., None]
        left = np.maximum(foe_hp * np.take_along_axis(hp, foe, 1)[..., None], 1)
        damage = np.where(w["by_level"][moves], level, damage)
        damage = np.where(w["fixed"][moves] > 0, w["fixed"][moves], damage)
        damage = np.where(w["halves"][moves], left / 2, damage) * there
        against = [works == 0, np.log2(np.maximum(works, 0.25)) / 2, boost]
        against += [np.minimum(damage / np.maximum(foe_hp, 1), 2), np.minimum(damage / left, 2)]
        return max_hp, stats, types, possible, np.stack(against, -1) * there[..., None]

    def scores(self, obs, mask):
        w, obs, batch = self.w, obs.astype(np.int64), len(obs)
        max_hp, stats, types, possible, against = self.read(obs)
        numbers = [
            obs[..., LEVEL, None] / 100,
            obs[..., HP, None] / np.maximum(obs[..., MAXHP, None], 1),
            max_hp[..., None] / 512,
            stats / 512,
            obs[..., ASLEEP, None] / 7,
            obs[..., [RESTING, ACTIVE]],
            obs[..., BOOST : BOOST + 6] / 6,
            obs[..., CONFUSED:FORM],
        ]
        if self.ou:
            numbers += [obs[..., [LEECHSEED, MIST, FOCUSENERGY]], obs[..., TOXIC, None] / 8]
            numbers += [obs[..., LOCKED, None] == np.arange(1, 4), obs[..., TRAPPING, None] / 4]
        moves, pp = obs[..., MOVE : MOVE + 4], obs[..., PP : PP + 4]
        most = w["max_pp"][moves]
        told = np.broadcast_to(pp.sum(-1, keepdims=True) > 0, pp.shape)
        pp = np.stack([pp / most, told, obs[..., USED : USED + 4] / most], -1)
        about = np.concatenate([pp, w["kind"][moves], against], -1)
        slots = w["move.weight"][moves] + self.linear("about", about) * (moves > 0)[..., None]

        pokemon = (
            w["species.weight"][obs[..., SPECIES]]
            + w["form.weight"][obs[..., FORM]]
            + w["status.weight"][obs[..., STATUS]]
            + w["lastmove.weight"][obs[..., LASTMOVE]]
            + self.linear("numbers", np.concatenate(numbers, -1))
            + self.linear("types", (types[..., None] == np.arange(16)).sum(-2))
            + slots.sum(-2)
        )
        legal = w["legal.weight"][mask.astype(int)]
        pokemon += np.concatenate([legal[:, 4:], self.linear("possible", possible)], 1)
        if self.ou:
            pokemon += w["disabled.weight"][obs[..., DISABLED]]
        active = obs[:, :6, ACTIVE]
        mine = slots[np.arange(batch), active.argmax(-1)] * active.any(-1)[:, None, None]
        battle = np.zeros((batch, 1, pokemon.shape[-1]))
        x = np.concatenate([battle, pokemon, mine + legal[:, :4]], 1) + w["place"]

        x = x.astype(np.float32)
        tokens, width = x.shape[1:]
        for k in range(self.layers):
            name = f"encoder.layers.{k}."
            y = _norm(x, w[name + "norm1.weight"], w[name + "norm1.bias"])
            y = y @ w[name + "self_attn.in_proj_weight"].T + w[name + "self_attn.in_proj_bias"]
            y = y.reshape(batch, tokens, 3, 4, -1).transpose(2, 0, 3, 1, 4)
            q, key, v = y  # each [B, 4 heads, tokens, width / 4]
            # divided by Python numbers, here and below, so that the arrays stay float32
            weights = q @ key.transpose(0, 1, 3, 2) / (width // 4) ** 0.5
            weights = np.exp(weights - weights.max(-1, keepdims=True))
            y = (weights / weights.sum(-1, keepdims=True)) @ v
            y = y.transpose(0, 2, 1, 3).reshape(batch, tokens, width)
            x = x + self.linear(name + "self_attn.out_proj", y)
            y = _norm(x, w[name + "norm2.weight"], w[name + "norm2.bias"])
            y = self.linear(name + "linear1", y)
            x = x + self.linear(name + "linear2", y * 0.5 * (1 + _erf(y / 2**0.5)))  # GELU
        x = _norm(x, w["encoder.norm.weight"], w["encoder.norm.bias"])

        allowed = mask.copy()
        allowed[:, 0] |= ~mask.any(-1)
        scores = self.linear("act", np.concatenate([x[:, 13:], x[:, 1:7]], 1))[..., 0]
        return np.where(allowed, scores, -np.inf), np.tanh(self.linear("value", x[:, 0])[..., 0])


def export(checkpoint, path):
    """Writes the network of a train.py checkpoint, and the tables it looks things up in, as a
    file Lite reads."""
    import player

    policy = player.load(checkpoint)
    arrays = {**dict(policy.named_buffers()), **policy.state_dict()}
    arrays = {name: a.numpy() for name, a in arrays.items()}
    if policy.ou:  # the teams the look-ahead guesses from
        if not player.lookahead:
            sys.exit(f"No look-ahead here, so no teams to pack: {player.NO_LOOKAHEAD}")
        arrays["teams"] = player.lookahead.teams()
    np.savez(path, **arrays, **policy.config)


def main(weights):
    policy = Lite(weights)
    rng = np.random.default_rng()
    lookahead = None
    if policy.ou:
        try:  # a look ahead, when the engine is there to play it on
            import lookahead

            lookahead.TEAMS = policy.w["teams"]
        except (OSError, KeyError):  # say why not, and play the network alone
            traceback.print_exc()
            lookahead = None
    policy.scores(np.zeros((1, 12, 46), np.int64), np.ones((1, 10), bool))  # warm up
    print("/ready", flush=True)

    view, request, tried, refused, news, buffer = View(), None, [], False, set(), b""
    while True:
        # A choice is due once a request wants one and the lines that led to it are in. They can
        # come before the request or after it, and end with the new turn, or with a faint when
        # the request is for a replacement. A refused choice brings its request again alone.
        told = refused or ("faint" if request and request.get("forceSwitch") else "turn") in news
        if request and not select.select([0], [], [], 0.05 if told else 1)[0]:
            try:
                view.see_request(request)
                obs, mask = view.observation()
                if not refused:
                    tried = []  # a new choice: every action is worth trying
                mask[tried] = False
                obs, mask = obs[None], mask[None]
                scores, value = policy.scores(obs, mask)
                if lookahead:
                    try:
                        scores = lookahead.search(policy.scores, obs, mask, scores, rng)[0]
                    except Exception:  # the network's own choice
                        traceback.print_exc()
                chance = np.exp(scores[0] - scores[0].max())
                action = int(rng.choice(len(chance), p=chance / chance.sum()))
                tried.append(action)
                choice = view.choice(action) if mask.any() else "default"
                print(f'/info {{"win":{(value[0] + 1) / 2:.3f}}}')
            except Exception:  # never lose a battle to a bug here: let Showdown choose
                traceback.print_exc()
                choice = "default"
            print(choice, flush=True)
            request, refused = None, False
            news.clear()
        chunk = os.read(0, 1 << 16)
        if not chunk:
            return
        *lines, buffer = (buffer + chunk).split(b"\n")
        for line in lines:
            line = line.decode().rstrip("\r")
            parts = line.split("|")
            kind = parts[1] if len(parts) > 1 else ""
            if kind in ("win", "tie"):
                return
            if kind == "request":
                request = json.loads(line[9:] or "null")
                if request and request.get("wait"):
                    request = None
            elif kind == "error":
                refused = True
            elif kind not in ("utm", "inactive"):
                view.message(parts)
                news.add(kind)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[2] == "--export":
        export(sys.argv[3], sys.argv[1])
    elif len(sys.argv) == 2:
        main(sys.argv[1])
    else:
        sys.exit(__doc__)
