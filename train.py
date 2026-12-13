"""Train the Player by having it battle itself on the fast engine (PPO).

    python train.py           runs until Ctrl-C and saves data/player.pt as it goes
    python train.py --ou      Gen 1 OU with people's teams (run "node ou_teams.js" first),
                              saved in data/player-ou.pt
    python train.py --help    lists the settings

In most battles the Player is on both sides. In the rest it meets its league: an earlier copy of
itself, so that it keeps beating what it used to play, or a simple bot. Every line it prints is
one round of battles and learning: how often it beat the earlier copy is the number to watch.

A bigger network learns faster from a trained smaller one than from nothing. With --teacher it
first only copies that network's choices in its own battles, then learns as usual while a pull
toward the teacher fades away, and the teacher stays in its league.
"""

from __future__ import annotations

import argparse
import copy
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from fast_env import ACTIVE, FEATURES, MOVE, MOVE_NAMES, PP, SPECIES, FastEnv, ou_teams
from player import CHECKPOINT, OU_CHECKPOINT, Policy, load

GAMMA, LAMBDA, CLIP = 1.0, 0.95, 0.2  # PPO's usual settings; only the end of a battle pays
ENTROPY, GUESS = 0.01, 0.5  # how much trying things out and guessing the opponent count
PAST = 16  # earlier copies to keep


def opponent_action(obs, action, acting):
    """What each player's opponent did, as an index into GUESSES. obs is [n, 2, 12, FEATURES]."""
    theirs, did = obs.flip(1)[:, :, :6].long(), action.flip(1)  # the opponent's own view
    row = theirs[..., ACTIVE].argmax(-1)[..., None, None].expand(-1, -1, 1, FEATURES)
    row = theirs.gather(2, row).squeeze(2)  # its Pokémon in battle
    move = row[..., MOVE : MOVE + 4].gather(-1, did.clamp(max=3)[..., None]).squeeze(-1)
    move = move * (row[..., PP : PP + 4].sum(-1) > 0)  # no PP listed: it can only carry on
    species = theirs[..., SPECIES].gather(-1, (did - 4).clamp(min=0)[..., None])
    seen = obs[:, :, 6:, SPECIES] == species  # which of the Pokémon it has shown comes in
    switch = len(MOVE_NAMES) + torch.where(seen.any(-1), seen.int().argmax(-1), 6)
    guess = torch.where(did < 4, move, switch)
    return guess.masked_fill(~acting.flip(1), -100)  # -100: it had nothing to choose


def bot_scores(policy, obs, mask):
    """Action scores of the simple bots. The first half of them pick any legal action; the rest
    use the move that takes the most HP by the Player's own sum, and switch only when they must."""
    hurts = policy.read(obs.long())[4][..., 3]
    mine = hurts[torch.arange(len(obs)), obs[:, :6, ACTIVE].long().argmax(-1)]
    scores = 1000 * torch.cat([1 + mine, mine.new_zeros(len(obs), 6)], 1)
    scores[: len(obs) // 2] = 0
    allowed = mask.clone()
    allowed[:, 0] |= ~mask.any(-1)
    return scores.masked_fill(~allowed, float("-inf"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--envs", type=int, default=1024, help="battles at once")
    parser.add_argument("--steps", type=int, default=64, help="steps of every battle per round")
    parser.add_argument("--rounds", type=int, default=0, help="stop after this many (0: never)")
    parser.add_argument("--epochs", type=int, default=2, help="passes over a round's steps")
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--width", type=int, default=128, help="size of a new network")
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--past", type=float, default=0.2, help="share of battles against a copy")
    parser.add_argument("--bots", type=float, default=0.05, help="share against the simple bots")
    parser.add_argument("--keep", type=int, default=20, help="rounds between copies and saves")
    parser.add_argument("--ou", action="store_true", help="Gen 1 OU instead of random battles")
    parser.add_argument("--start", help="a new network starts from this file's, of the same width")
    parser.add_argument("--teacher", help="a trained network, of any size, to learn from first")
    parser.add_argument("--copy", type=float, default=100, help="million steps of only copying it")
    parser.add_argument("--fade", type=float, default=100, help="million more with its pull fading")
    parser.add_argument("--out", help="default: data/player.pt, or data/player-ou.pt with --ou")
    args = parser.parse_args()
    args.out = args.out or str(OU_CHECKPOINT if args.ou else CHECKPOINT)
    n, steps = args.envs, args.steps
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("high")

    try:
        saved = torch.load(args.out, map_location=device, weights_only=True)
        print(f"carrying on from {args.out}: {saved['steps']:,} steps so far")
    except FileNotFoundError:
        saved = {"config": {"width": args.width, "layers": args.layers, "ou": args.ou}, "steps": 0}
    policy = Policy(**saved["config"]).to(device)
    if "policy" not in saved and args.start:
        # Each of its tables goes into the corner of the new one, and the rest starts at zero
        # where that keeps the answers the same: columns the old network never read
        mine = policy.state_dict()
        start = torch.load(args.start, map_location=device, weights_only=True)["policy"]
        if start["place"].shape != mine["place"].shape:
            sys.exit(f"{args.start} has another width: give its --width")
        for name, old in start.items():
            if name in mine and mine[name].dim() == old.dim():
                corner = tuple(slice(min(a, b)) for a, b in zip(mine[name].shape, old.shape))
                if name == "numbers.weight":
                    mine[name].zero_()
                mine[name][corner] = old[corner]
        policy.load_state_dict(mine)
        print(f"starting from the network in {args.start}")
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    if "policy" in saved:
        policy.load_state_dict(saved["policy"])
        optimizer.load_state_dict(saved["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = args.lr  # the saved optimizer would bring its old one back
    past = saved.get("past") or [copy.deepcopy(policy.state_dict())]
    old = Policy(**saved["config"]).to(device).eval()
    teacher = load(args.teacher, device) if args.teacher else None
    copy_until, fade_until = args.copy * 1e6, (args.copy + args.fade) * 1e6
    # On a GPU, compile the network: about twice as fast, after a minute or so at the start.
    # fast shares policy's weights. If compiling the forward pass fails, it runs uncompiled.
    torch._dynamo.config.suppress_errors = True
    fast = torch.compile(policy, dynamic=False) if device == "cuda" else policy
    total = saved["steps"]

    def save():
        saved.update(policy=policy.state_dict(), optimizer=optimizer.state_dict())
        saved.update(past=past, steps=total)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        torch.save(saved, args.out + ".tmp")
        Path(args.out + ".tmp").replace(args.out)  # never leave half a file behind

    # Two players per battle, numbered battle * 2 + side. In the last battles, side 1 plays but
    # does not learn: it is a simple bot in the very last ones, and an earlier copy before those.
    side1 = torch.arange(1, 2 * n, 2, device=device)
    copies = side1[round(n * (1 - args.past - args.bots)) : round(n * (1 - args.bots))]
    bots = side1[round(n * (1 - args.bots)) :]
    learns = torch.ones(2 * n, dtype=torch.bool, device=device)
    learns[copies] = learns[bots] = False
    versus, versus_bots = copies // 2, bots // 2  # the battles against each

    env = FastEnv(n, seed=total, teams=ou_teams() if policy.ou else None)
    obs, mask = env.reset()
    obs, mask = torch.tensor(obs, device=device), torch.tensor(mask, device=device)
    size = (steps, 2 * n)
    b_obs = torch.zeros(*size, 12, FEATURES, dtype=torch.int16, device=device)
    b_mask = torch.zeros(*size, mask.shape[-1], dtype=torch.bool, device=device)
    b_action, b_guess = (torch.zeros(size, dtype=torch.long, device=device) for _ in "ag")
    b_chance, b_reward, b_done = (torch.zeros(size, device=device) for _ in "crd")
    b_value = torch.zeros(steps + 1, 2 * n, device=device)

    @torch.no_grad()
    def choose(obs, mask):
        obs, mask = obs.flatten(0, 1), mask.flatten(0, 1)
        scores, value, _ = fast(obs, mask)
        if len(copies):
            scores[copies] = rival(obs[copies], mask[copies])[0]
        if len(bots):
            scores[bots] = bot_scores(policy, obs[bots], mask[bots])
        return Categorical(logits=scores), value

    print(f"{sum(p.numel() for p in policy.parameters()):,} numbers to learn, on {device}")
    done_rounds = 0
    try:
        while not args.rounds or done_rounds < args.rounds:
            start = time.time()
            old.load_state_dict(random.choice(past))
            # the copies' side: the teacher while it teaches, and now and then for good
            taught = teacher is not None and total < fade_until
            again = teacher is not None and random.random() * (len(past) + 1) < 1
            rival = teacher if taught or again else old
            copying = taught and total < copy_until
            pull = 1.0 if copying else (fade_until - total) / max(args.fade * 1e6, 1) * taught
            games = won = won_bots = turns = 0
            for t in range(steps):
                chances, b_value[t] = choose(obs, mask)
                action = chances.sample()
                b_obs[t], b_mask[t], b_action[t] = obs.flatten(0, 1), mask.flatten(0, 1), action
                b_chance[t] = chances.log_prob(action)
                b_guess[t] = opponent_action(obs, action.view(n, 2), mask.any(-1)).flatten()
                turn = env.battles[:, 368:370].copy().view("<u2")[:, 0]
                obs, mask, reward, done = env.step(action.view(n, 2).cpu().numpy())
                turns += int(turn[done].sum())
                obs, mask = torch.tensor(obs, device=device), torch.tensor(mask, device=device)
                reward = torch.tensor(reward, device=device)
                b_reward[t] = torch.stack([reward, -reward], 1).flatten()
                b_done[t] = torch.tensor(done, device=device).repeat_interleave(2)
                games += int(done.sum())
                ended = b_done[t, ::2]
                won += float((reward[versus] + ended[versus]).sum()) / 2  # a tie is half
                won_bots += float((reward[versus_bots] + ended[versus_bots]).sum()) / 2
            vs_games = float(b_done[:, ::2][:, versus].sum())
            bot_games = float(b_done[:, ::2][:, versus_bots].sum())
            b_value[steps] = choose(obs, mask)[1]

            # How much better each action turned out than expected (GAE)
            gain, ahead = torch.zeros_like(b_reward), 0
            for t in reversed(range(steps)):
                going = 1 - b_done[t]
                ahead = b_reward[t] + GAMMA * going * (b_value[t + 1] + LAMBDA * ahead) - b_value[t]
                gain[t] = ahead
            target = gain + b_value[:steps]

            flat = [b_obs, b_mask, b_action, b_chance, b_guess, gain, target]
            flat = [x[:, learns].flatten(0, 1) for x in flat]
            log = torch.zeros(4, device=device)
            for _ in range(args.epochs):
                for pick in torch.randperm(len(flat[0]), device=device).split(args.batch):
                    o, m, action, chance, guess, g, want = (x[pick] for x in flat)
                    scores, value, guesses = fast(o, m)
                    chances = Categorical(logits=scores)
                    acting = m.any(-1)  # only a player with a choice can learn from it
                    g = (g - g[acting].mean()) / (g[acting].std() + 1e-8)
                    ratio = (chances.log_prob(action) - chance).exp()
                    gained = torch.min(ratio * g, ratio.clamp(1 - CLIP, 1 + CLIP) * g)
                    entropy = chances.entropy()[acting].mean()
                    guess_loss = F.cross_entropy(guesses, guess, ignore_index=-100)
                    loss = -gained[acting].mean() + 0.5 * F.mse_loss(value, want)
                    loss = loss - ENTROPY * entropy
                    if taught:  # how far its choices are from the teacher's (KL)
                        with torch.no_grad():
                            its_scores, its_value, _ = teacher(o, m)
                        its, mine = its_scores.log_softmax(-1), scores.log_softmax(-1)
                        apart = its.exp() * torch.where(its.isfinite(), its - mine, 0)
                        apart = apart.sum(-1)[acting].mean()
                        if copying:
                            loss = 0.5 * F.mse_loss(value, its_value)
                        loss = loss + pull * apart
                    loss = loss + GUESS * guess_loss
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    optimizer.step()
                    right = (guesses.argmax(-1) == guess)[guess >= 0].float().mean()
                    log += torch.stack([entropy, right, F.mse_loss(value, want), log.new_ones(())])
            entropy, right, value_loss, _ = (log / log[3]).tolist()

            total += n * steps
            done_rounds += 1
            if done_rounds % args.keep == 0:
                past.append(copy.deepcopy(policy.state_dict()))
                if len(past) > PAST:
                    del past[random.randrange(len(past) - 1)]  # any but the newest
                save()
            far = f"from its teacher {apart:.3f}  " if taught else ""
            print(
                f"{total / 1e6:8.2f}M steps  {n * steps / (time.time() - start):7,.0f} a second  "
                f"beat {'its teacher' if rival is teacher else 'an earlier copy'} "
                f"{won / max(vs_games, 1):4.0%}  "
                f"a simple bot {won_bots / max(bot_games, 1):4.0%}  "
                f"guessed its move {right:4.0%}  entropy {entropy:.2f}  {far}"
                f"value loss {value_loss:.3f}  {turns / max(games, 1):3.0f} turns a game",
                flush=True,
            )
    except KeyboardInterrupt:
        pass
    save()
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
