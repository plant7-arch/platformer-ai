# Training, Runs, Viewer & Evaluation

This guide covers training flags, interpreting logs, managing and resuming runs, using the pygame/ASCII viewers, scoring policies, and reproducing `runs/pretrained/`.

## Training: what the options do and how to read the log

The built-in level has two hard parts (the ferry and the enemy) that a random policy practically never gets through, so plain PPO from the spawn stalls after the first coins. The switches below fix that (they are on by default):

* **Random phases** (`--no-random-phases` turns them off). Every episode starts with the platform and the enemy at random phases, and the spawn position is jittered. With fixed phases the agent can learn one timed route by heart and never look at the platform or the enemy; with random phases it has to react.
* **Random starts** (`--no-random-starts` turns them off). With probability `1 - spawn-prob` (default 0.5) an episode begins at one of the level's `S` points or riding a moving platform, so the hard parts are practised directly. A start that would begin inside an enemy (a rider on a narrow platform cannot be pushed far enough away) becomes a spawn start instead. `play`, `viewer`, `evaluate` and the `EVAL` lines always start at the spawn.
* **Progress bonus** (`--progress-coef 0.1`, `0` = off): +0.1 per tile of *new* furthest-right progress. Walking back and forth pays nothing, waiting costs nothing (the ferry needs waiting).
* Longer horizon: `gamma` 0.995 and 128-step rollouts.

```text
upd   60/190  steps   7,864,320  SPAWN eps   310 return  6.20 coins  5.1 goal 0.30 max_x  52.3 len   612 | ALL return  7.10 goal 0.45 | ent 0.92 v_loss 0.051   590,000 sps
    EVAL upd   60  greedy goal 0.98 return 13.80 coins  8.9  |  sampled goal 0.93 return 13.10 coins  8.7
```

(At `-v 2`, and for the last evaluation of every run, each `EVAL` is printed in full, e.g. `EVAL greedy   512 fresh episodes, random phases:  return 13.80  coins  8.9  goal 0.98  max_x  68.5  len  291`.)

**How much it prints**: `--verbosity` (`-v`) 0 to 3.

| `-v` | progress lines | evaluations |
| --- | --- | --- |
| 0 | none | only the final one, in full |
| 1 (default) | about 40 per run (the first update, then every ~1/40 of the run) | one line each (`EVAL upd 40  greedy goal ... \| sampled ... \| UNSEEN ...`), the final one in full |
| 2 | every update | every one in full |
| 3 | every update | every one in full, naming every level even when there are hundreds |

`--log-every N` sets the progress interval yourself. A progress line averages the updates since the previous line (at least the last 10).

* **`EVAL` lines are the number to trust** (every 20 updates, `--eval-every`). At least 512 fresh episodes from the real spawn with random phases (at least 4 per level), always the same start conditions, each run to its very end (900 steps). `greedy` = most likely action, `sampled` = like the training policy. On the built-in level the max return is 14 (9 coins + 5 for the flag); `goal` is the share that reaches the flag. If `goal` is high here, the agent really reacts to the platform and enemy.
* `SPAWN ...` only averages episodes that have *finished*, so while many episodes are still running it looks better than reality (stuck episodes only count when they time out after 900 steps). Use it for trends, not for absolute values.
* `ALL ...` includes the random starts (easier on average). `ent` is the policy's entropy (1.79 = fully random), `sps` the speed in steps per second.
* Logged returns are the task return (coins + goal + death); the progress bonus is only used for training.

If the spawn is learned too slowly, raise `--spawn-prob` (e.g. 0.75, or 1.0 with `--no-random-starts`); if the agent only works from the spawn but not from the other starts, lower it.

`play --random-phases` shows an agent with random phases and a jittered spawn.

`play` draws on the terminal's alternate screen (like `vim` or `htop`): your scrollback, including the end of the training log, stays intact, and the per-episode results are printed after the game view closes. The last frame of an episode shows how it ended (`goal reached!`, `game over`, `time is up`) for a second. Ctrl-C leaves cleanly. When stdout is not a terminal (piped), it only prints the results. `--episodes 0` plays until Ctrl-C. Like the viewer, `play` runs on the CPU (`JAX_PLATFORMS=cpu` unless you set it yourself), so it never takes GPU memory from a training run, and it follows the policy (below).

## Runs: keeping several trainings

Every training run gets its own folder, so nothing is overwritten:

```text
runs/2026-10-14_205407/                  uv run python -m platformer_ai.train
runs/2026-10-14_211502_three_levels/     uv run python -m platformer_ai.train --levels docs/levels/ --name three_levels
    params.msgpack      the policy (saved every --save-every updates, default 25, and at the end)
    checkpoint.msgpack  network + optimiser state + random key, saved with it (what --resume needs)
    run.json            command, levels, settings, steps done, last evaluation, finished or not
    levels.txt          the level files it trained / was tested on
```

`--out DIR` picks the folder yourself. **The latest run** is your run whose `params.msgpack` was saved most recently (a run that is still training counts, so you can watch it learn, see below); `viewer`, `play` and `evaluate` use it unless you pass `--params` (a run name, a run folder or a `.msgpack` file). `runs/pretrained/` (the policy that comes with the repository) is only used when you have no runs of your own, or with `--params pretrained`. See them all:

```bash
uv run python -m platformer_ai.runs
#   run                              saved                   steps  levels   goal  return  status
#   pretrained                       2026-10-14 21:40              -       -      -       -  shipped with the repository
# * 2026-10-14_211502_three_levels   2026-10-14 21:16   24,903,680       3   0.96    7.22  done
```

**Watching a run learn.** `viewer` and `play` follow the policy: at the start of every episode they look whether there is a newer `params.msgpack` (the run that is training saved again, or a newer run became the latest) and load it. The viewer's HUD names it (`2026-10-23_131500  update 75/190  eval goal 0.62`, from the run's `run.json`), `L` loads the newest one at once, and `--no-follow` keeps the policy it started with. Opened before a run has saved anything, the viewer starts in keyboard mode and the agent takes over when the first policy appears. Saves are written whole (beside the old file, then renamed over it), so the viewer never reads half a policy. A 25M-step run is only about 190 updates; save more often to see more steps of the learning:

```bash
uv run python -m platformer_ai.train --save-every 5          # terminal 1
uv run python -m platformer_ai.viewer                        # terminal 2: watch the knight get better, episode by episode
uv run python -m platformer_ai.play --episodes 0             # or in the terminal
```

**Resuming.** A run that stopped (Ctrl-C saves the last finished update and prints the command; a crash loses at most the updates since the last save, every `--save-every`, default 25) goes on where it was:

```bash
uv run python -m platformer_ai.train --resume                         # the latest run
uv run python -m platformer_ai.train --resume 2026-10-14_205407       # a given run (name or folder)
uv run python -m platformer_ai.train --resume --total-steps 50000000  # a finished run: train it longer
```

The settings and levels come from the run's `run.json`; only what changes the length, the evaluation, the printing or the saving can be given (`--total-steps`, `--eval-every`, `--eval-per-level`, `--test-eval-per-level`, `-v`, `--log-every`, `--save-every`); any other option is refused with a message, not ignored (to change settings, start a new run with `--init-from`). `run.json` keeps the level paths relative to the project folder, so `--resume` works from any folder inside it (`PLATFORMER_LEVEL` must name the same file, from wherever you are). The network, the Adam state, the learning-rate schedule and the random stream continue exactly; the environments start fresh episodes. With a bigger `--total-steps` the learning-rate schedule is stretched to the new end, so the rate picks up again from `lr x (1 - done / new total)` and decays to 0.

**Training on from a policy that has no checkpoint** (`runs/pretrained/`, which only keeps `params.msgpack` in git, or runs made before `--resume` existed) starts a *new* run whose network begins with those weights, with any levels and settings you like; only the optimiser and the learning-rate schedule start fresh:

```bash
uv run python -m platformer_ai.train --init-from pretrained --levels docs/levels/ --name more_pretrained
uv run python -m platformer_ai.train --init-from 2026-10-14_212223 --levels my_levels/
```

**Using a policy.** Your own policies do not need to go anywhere: `viewer`, `play` and `evaluate` use your latest run, and `--params` picks any other run (name or folder) or any `.msgpack` file, for example one someone sent you: `uv run python -m platformer_ai.viewer --params ~/Downloads/params.msgpack`. Only `runs/pretrained/` comes with the repository; the `.gitignore` keeps every other run out of git:

```text
runs/*
!runs/pretrained/
runs/pretrained/*
!runs/pretrained/params.msgpack
```

So in your own fork, committing a run's `params.msgpack` as `runs/pretrained/params.msgpack` makes it the policy your fork ships. (To make it resumable with `--resume pretrained`, also un-ignore and copy `checkpoint.msgpack` and `run.json`; the checkpoint is about three times the policy's size.)

## The viewer (pygame)

```bash
uv run python -m platformer_ai.viewer                                         # the latest run
uv run python -m platformer_ai.viewer --params 2026-10-14_211502_three_levels # a run by its folder name (or a folder path / .msgpack)
uv run python -m platformer_ai.viewer --level docs/example_many.txt           # another level
```

A 480x270 picture scaled up in whole-number steps (the window is resizable), camera following the knight, knight / slime / coin / platform animations, coin counter. It uses the repository's `assets/` (or pass `--assets DIR`).

| key | action |
| --- | --- |
| `Tab` | switch between the **agent** and **you** (same level, same physics) |
| arrows / `A` `D`, `Space` / `Up` / `W` | move, jump |
| `P`, `.` | pause, advance one step while paused |
| `R` | restart the episode |
| `L` | load the newest policy now (otherwise it happens at the next episode) |
| `Esc` / `Q` | quit |

Options: `--level FILE`, `--human` (start with the keyboard), `--sample`, `--random-phases` (random platform / enemy start and a jittered spawn at every restart, like the evaluation; without it every greedy episode is the same), `--scale N` (initial window size), `--theme grass|sand|ice`, `--no-decor`, `--assets DIR`, `--seed`, `--no-follow`. Without a params file it starts in keyboard mode. The HUD shows the coins, who plays, the return and which policy (run, update, last evaluation).

The viewer runs one env on the **CPU** (`JAX_PLATFORMS=cpu` is set unless you set it yourself), so it never touches the GPU, even while a training run is going. The art is only pictures: the physics are `env.py`, and the sprites are placed from the env state (feet position, one tile = 16 px).

**The picture follows the level.** The terrain is generated from the level's ASCII (`terrain.py`): a solid cell with air above it gets a grass top tile, any other solid cell a dirt tile (a position hash varies them, the same every run), small bushes and mushrooms are sprinkled on free ground, the sky/water backdrop is generated for any width, and every `G` gets a flag. So editing `LEVEL` is enough. The signs (`LABELS` in `level.py`: "Falling hurts...", "Great Job!") are placed for the built-in map, so they are only drawn on it (also on a copy such as `docs/builtin.txt`); every level gets the coin count above its flag.

## Scoring a policy without training

```bash
uv run python -m platformer_ai.evaluate --params pretrained --levels gen_t3/test/                  # 100 episodes per level
uv run python -m platformer_ai.evaluate --params pretrained --levels gen_t3/test/t3_0047.txt --episodes 500
uv run python -m platformer_ai.evaluate --levels docs/levels/ --all --csv scores.csv               # latest run, every level
```

It prints the goal rate overall and per tier as `goal 0.857 (257/300)`, the spread of the levels' goal rates, and the worst levels with a 95% range (`goal 0.567 (17/30, 95%: 0.39-0.73)`), so you can see how sure each number is. Starts are random phases with a jittered spawn, like the training evaluation; `--fixed-phases` uses the level's own start (then every greedy episode is the same), `--sample` samples actions, `--seed` picks other starts, `--batch` limits how many episodes run at once (lower it if the GPU runs out of memory), `--csv` writes every level's numbers.

The same starts can come out differently on the GPU and the CPU: when two actions score almost the same, the tiny rounding differences between them can tip the choice. Over many episodes this evens out; for one level over a few episodes it does not, which is one more reason to use many episodes per level.

## Reproducing the included policy

`runs/pretrained/params.msgpack` is what `viewer`, `play` and `evaluate` use when you have no runs of your own. Scores with `python -m platformer_ai.evaluate` (greedy, random phases):

| levels | goal |
| --- | --- |
| the built-in level (`docs/builtin.txt`, the same map as `level.py`) | 0.99 (296/300) |
| `docs/levels/` (`03_many.txt` is the same map as `docs/example_many.txt`) | 0.92 - 1.00 per level |
| the 60 held-out levels of `gen_t3/test/` (= `gen/test/`), 50 episodes each | 0.97 (tier 3: 0.95) |
| 120 levels it has never seen (`levelgen --seed 777 --train 0 --test 120 --test-seed 4242`), 30 each | 0.97 (tier 3: 0.95) |

How it was trained (three runs, each starting from the previous one's weights; about 8 minutes of training in all on an RTX 3050). `<generated run>` and `<t3_drill run>` are the run folders the earlier commands made (see `python -m platformer_ai.runs`):

```bash
uv run python -m platformer_ai.levelgen                                        # gen/: 300 + 60 levels
uv run python -m platformer_ai.train --levels gen/train/ --test-levels gen/test/ --total-steps 100000000 --name generated
uv run python -m platformer_ai.levelgen --config docs/levelgen/tier3_drill.toml # gen_t3/: 600 + 60, mostly tier 3
uv run python -m platformer_ai.train --levels gen_t3/train/ --test-levels gen_t3/test/ --init-from <generated run> \
    --total-steps 100000000 --name t3_drill
# 40 copies of each hand-made level, so they are about a quarter of the practice next to the 600 generated ones
# (with one copy each, 0.6% of the levels, they did not improve).  docs/example_many.txt and docs/levels/03_many.txt
# are the same map, so that one gets 80 copies: this is the exact recipe of the included policy
mkdir -p hand_x40
for f in docs/levels/*.txt docs/example_many.txt docs/builtin.txt; do
    for i in $(seq -w 1 40); do cp "$f" "hand_x40/$(basename "$f" .txt)_$i.txt"; done
done
uv run python -m platformer_ai.train --levels gen_t3/train/ hand_x40/ --test-levels gen_t3/test/ --init-from <t3_drill run> \
    --total-steps 25000000 --name pretrained
```

**Trained a better one?** Check it with `evaluate` on levels it has never seen (for example the 120-level set in the table) and compare with the numbers above. To use it yourself nothing more is needed: it is your latest run, or pass `--params`. To propose it as the included policy, open a pull request that replaces `runs/pretrained/params.msgpack`, with the `evaluate` output for the levels in the table and the commands you trained it with.

## Where to add features later

* **More level / different layout**: edit `LEVEL` in `level.py` (see [level-format.md](level-format.md); all sizes are derived from it, and the viewer redraws terrain, backdrop and flag from it).
* **Different enemy kinds** (flying, jumping) or **platform paths**: `enemy_x` / `plat_x` are already arrays with one entry per enemy / platform; give them more fields or another update rule inside `step`. Paths come from `level.py` (`PLAT_START_X` / `PLAT_STOP_X`, `ENEMY_MIN` / `ENEMY_MAX`).
* **Another curriculum**: `ppo.curriculum_update` turns per-level results into the chance of each level being picked (`env.reset(level_logits=...)`); a different rule (by tier, by learning progress, by value error) only changes that function.
* **More segment kinds**: a new `seg_*` method in `levelgen.Builder`, its name in `levelsettings.KINDS` and a weight per tier in `levelsettings.TIER_DEFAULTS`; `levelplan` checks that the levels stay beatable.
