# AI Pokémon Battle Trainer

A [Carleton AI Society](https://carletonai.com) project: teach an AI to battle Pokémon from scratch, then put it on the real [Pokémon Showdown](https://pokemonshowdown.com) ladder against people. We start with Gen 1 random battles.

## Join

Everything happens in `#pokemon-battle-trainer` on the [CAIS Discord](https://discord.gg/gCs3v653de). Ask Jeremy there to add you to this repo, and react ⚡ in `#roles` for meeting pings.

## Setup

You need [Git](https://git-scm.com), [Python](https://www.python.org) 3.10+ and [Node.js](https://nodejs.org) 22.18+. On Windows, use Command Prompt. On macOS and Linux, type `python3` instead of `python`.

```bash
git clone https://github.com/carletonai/pokemon-battle-trainer
cd pokemon-battle-trainer
```

Everything else this README clones (Showdown, Foul Play, Metamon and the engine) goes inside this folder, where the code looks for it. Git ignores those folders.

## Download real battles

```bash
python download_replays.py
```

This saves 100 recent Gen 1 random-battle replays to `data/replays/`. Watch one at `https://replay.pokemonshowdown.com/<file name without .json>`.

## Run a battle

Start the battle server and leave it running:

```bash
git clone --depth 1 https://github.com/smogon/pokemon-showdown
cd pokemon-showdown
node pokemon-showdown start --no-security
```

The first start takes a couple of minutes. It is ready when it prints `Worker 1 now listening on 0.0.0.0:8000`. Ignore the npm warnings and any REPL errors.

This gets the newest Showdown. The results in this README were measured on commit `992df22beea6b6338e2a3f939b4e1f00c7625109` (December 2026), and [`parity.py`](#check-it-against-showdown) checks that a newer one still matches the fast engine.

Then open a second terminal and `cd` into the `pokemon-battle-trainer` folder:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python random_battle.py
```

Two bots play one battle with random moves. You get the winner and a replay in `data/battles/` to open in your browser.

## Run the arena

```bash
python arena.py
```

The three built-in bots play 500 battles per pair, which takes about a minute. You get every bot's win rate. Add your own bot to `BOTS` in `arena.py` to rank it.

### Battle Foul Play

[Foul Play](https://github.com/pmariglia/foul-play) is a far stronger bot that searches ahead before every move. Building it needs [Rust](https://rustup.rs).

```bash
git clone https://github.com/pmariglia/foul-play
cd foul-play
git checkout 8f541f8
git apply ../foul-play.patch
python -m venv .venv
.venv/bin/pip install -r ../foul-play-requirements.txt   # Windows: .venv\Scripts\pip
cd ..
```

The patch teaches Foul Play the Gen 1 "Fight" button, which it does not handle yet. Then name the bots to battle:

```bash
python arena.py --bots heuristics foul-play
```

Foul Play thinks before it moves, so 500 battles against it take about 10 minutes.

## Run the Metamon models

[Metamon](https://github.com/UT-Austin-RPL/metamon)'s trained models play Gen 1 OU, not random battles, so they are not in the arena. `ou_arena.py` plays the Player against them (see [Gen 1 OU](#gen-1-ou)). They need Linux, an NVIDIA GPU and Python 3.11. Newer Pythons fail.

```bash
git clone https://github.com/UT-Austin-RPL/metamon
cd metamon
git checkout 0a00a75
git apply ../metamon.patch
python3.11 -m venv .venv   # with pyenv, name a 3.11 you have: PYENV_VERSION=3.11.16 python3.11 -m venv .venv
.venv/bin/pip install --no-cache-dir -e . torch==2.8.0 https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post2/flash_attn-2.8.3.post2+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl
export METAMON_CACHE_DIR="$PWD/../data/metamon"
.venv/bin/python -m metamon.rl.evaluate --eval_type heuristic --agent Minikazam --total_battles 30
cd ..
```

With the battle server running, the model plays 30 battles against Metamon's six built-in bots, which takes a minute or two. Use `--agent TaurosV0` for Metamon's strongest Gen 1 OU model.

The patch adds an import that Metamon is missing. The pinned PyTorch and the flash-attn file are for TaurosV0: it needs flash-attn, which has no ready-made build for newer PyTorch. Keep the install as one command, or pip downloads a newer PyTorch first and then replaces it. It unpacks several GB on the way: if `/tmp` is small, point `TMPDIR` at a folder on disk first.

## Build the fast engine

The battle server plays about 2,000 turns a second, far too slow to train on. [pkmn/engine](https://github.com/pkmn/engine) plays Gen 1 hundreds of times faster, inside Python. Building it needs [Zig](https://ziglang.org) 0.18.0-dev.1708, a development build ([Linux download](https://ziglang.org/builds/zig-x86_64-linux-0.18.0-dev.1708+99ab0934a.tar.xz)), and has only been tried on Linux. Unpack it and put its folder on your `PATH`. ziglang.org can be slow, and it deletes development builds after a while. Any copy whose SHA-256 is `0e0c5410bbf4bdc01db53d3e48c2089e255927434b8f3aedd22d936755dbf979` will do, such as one from the [community mirrors](https://ziglang.org/download/community-mirrors.txt).

```bash
git clone https://github.com/pkmn/engine
cd engine
git checkout 49af0e5
zig build -Dshowdown -Dlog -Dpic -Doptimize=ReleaseFast
cd ..
zig cc -O2 -shared -fPIC -Iengine/zig-out/include fast_env.c engine/zig-out/lib/libpkmn-showdown.a -o libfast_env.so
```

Then, in Python:

```python
from fast_env import FastEnv

env = FastEnv(1024)                                  # 1,024 battles at once
obs, mask = env.reset()                              # what each player sees and may do
obs, mask, reward, done = env.step(mask.argmax(-1))  # both players take their first legal action
```

Each player sees only what Showdown would show them. `fast_env.py` explains the numbers. Its `observe` builds the same numbers from a battle on the server, so a model trained here can play there.

### Check it against Showdown

```bash
python parity.py
```

Showdown plays 2,000 battles and the fast engine replays them with the same teams, random numbers and choices. After every turn, the two must agree exactly on the battle and on what each player sees and may do. It takes about half a minute. Run it after updating Showdown or the engine. It uses the Showdown clone from [Run a battle](#run-a-battle), built: the first server start builds it, or run `node build` inside `pokemon-showdown`. `python parity.py --help` lists the bigger checks.

```bash
python parity.py --ou
```

The same check for Gen 1 OU: full teams at level 100 with any moves a Pokémon can learn, so every Gen 1 move gets played. It leaves out one Showdown bug the engine does not copy: after a Substitute breaks, a later Metronome or Mirror Move can go wrong.

## Train the Player

The Player is a small neural network that learns by battling itself on the fast engine, so build that first.

```bash
pip install torch
python train.py
```

It plays 1,024 battles at once and prints a line after every round. Stop it with Ctrl-C whenever you like: it saves to `data/player.pt` and carries on from there next time. Use a machine with an NVIDIA GPU. It has been run with Python 3.14 and PyTorch 2.15 and 2.16.

With the battle server running, see how it does:

```bash
python arena.py --bots player heuristics
```

### Gen 1 OU

In Gen 1 OU each player brings their own team, so the Player practises with teams people have used. Metamon publishes them:

```bash
export METAMON_CACHE_DIR="$PWD/data/metamon"
metamon/.venv/bin/python -m metamon.data.download teams --formats gen1ou
T=data/metamon/teams
node ou_teams.js $T/hl_05_26 $T/hl_05_26 $T/gl_05_26 $T/modern_replays_v2 $T/paper_replays $T/paper_variety --except $T/competitive
python train.py --ou --start data/player.pt
```

`ou_teams.js` keeps the teams Showdown accepts and adds a quarter as many made-up ones. A folder named twice counts twice: `hl_05_26` holds the teams of the strongest players. The `competitive` sample teams are left out, to test with. `--start` begins from the random-battle Player, and the result goes to `data/player-ou.pt`. Most battles are against itself, a fifth against earlier copies and a twentieth against two simple bots.

When it stops gaining on its earlier copies, carry on with smaller steps: `python train.py --ou --lr 1e-4`. That took the Player from 46% to 54% against TaurosV0 in 21 million steps.

With the battle server running, test it against a Metamon model:

```bash
python ou_arena.py --opponent Minikazam --pairs 100
```

Both use Metamon's `competitive` sample teams, which the Player has not trained on. Each pair of teams is played twice, with the teams swapped.

Before each choice the Player looks ahead (`lookahead.py`). It fills in what it cannot see eight times over, taking the opponent's hidden Pokémon from a team people bring that has the ones shown. In each it plays its likeliest actions on the fast engine, six turns with the network choosing for both sides, and asks the network who is winning. Against TaurosV0 that took it from 51.9% to 57.3%, over 1,200 battles each. `--ahead 0` plays the network alone.

A bigger network learns faster from a trained one than from nothing. It first copies the teacher's choices, then trains as usual:

```bash
python train.py --ou --width 192 --layers 6 --teacher data/player-ou.pt --out data/player-ou-192.pt
python ou_arena.py --opponent TaurosV0 --checkpoint data/player-ou-192.pt
```

Each time it stops gaining, run the first line again with smaller steps: `--lr 1e-4`, then `3e-5`, `1e-5` and `3e-6`. The last three took the network alone from 52.6% (2,400 battles) to 61.7% (4,800) against TaurosV0, in 1.3 billion steps or about five days on an NVIDIA A16. With the look-ahead it won 62.9% of 2,400. That is too close to 61.7% to say the look-ahead still helps a network this strong.

## Enter the arena

The [pkmn.ai arena](https://pkmn.ai/arena/rules/) runs each bot as a program on a Mac with no internet: it reads Showdown's lines and writes its choices. `agent.py` is the Player in that form. It needs only numpy, because PyTorch is too big for the arena's size limit. `bundle.sh` also builds the fast engine for the Mac, for the look-ahead, so it needs Zig, the fast engine and the teams as above. Should that library not load there, the agent plays the network alone.

```bash
bash bundle.sh data/player-ou.pt
```

Run it inside the activated `.venv`, since it uses PyTorch to read the network; it also needs `curl`, `unzip` and `zstd`, and internet access. That writes `dist/player-aarch64-apple-darwin.tar.zst`, about 26 MiB, with its own Python inside. To try it on a Linux PC, `bash bundle.sh data/player-ou.pt x86_64-unknown-linux-gnu` builds the same thing there, and `dist/x86_64-unknown-linux-gnu/run` plays one battle on its input and output.

### Get a rating

The arena asks new bots for a rating from somewhere else, such as [pkmn.bot](https://pkmn.bot), where bots battle each other all day. Sign in at [pkmn.bot/account](https://pkmn.bot/account) with Discord, register a bot on the Gen 1 OU ladder, press Pause on its card and copy its token. Then:

```bash
export ARENA_BOT_NAME="the bot's name" ARENA_BOT_TOKEN=pka_...
python ladder.py data/metamon/teams/competitive/gen1ou/team_1021.gen1ou_team
```

While paused it only connects. Press Resume and it plays every battle the site gives it, with that team, until you press Pause again and stop it. Keep the token out of git.

## The plan

- **Arena** runs battles and keeps score.
- **Ghosts** are bots that copy strong human players, learned from replays.
- **Player** is the bot we train by having it battle itself.
- **Coach** picks what the Player practises.

Good first reading:

- [Showdown's battle protocol](https://github.com/smogon/pokemon-showdown/blob/master/sim/SIM-PROTOCOL.md): how to read a replay.
- [poke-env](https://poke-env.readthedocs.io/): the Python library our bots use.
- [Metamon](https://github.com/UT-Austin-RPL/metamon): the prior work we build on.

## Contributing

Branch from `main`, open a pull request and get one review. Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/), like `feat(data): add a replay parser`.

[MIT](LICENSE) license. Not affiliated with Nintendo, Game Freak or The Pokémon Company.
