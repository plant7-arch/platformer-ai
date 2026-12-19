# Game Mechanics, Level Format & Multi-Level Input

This guide describes the game physics and observation space, how to edit and validate ASCII levels, and how to train/evaluate across multiple levels simultaneously.

## The game (ported from the original Godot level)

* **Level**: the 70 x 10 tile collision map of the Godot project, as ASCII in `level.py` (the 3 nearly flat slope tiles became flat solid tiles).
* **Player**: a 0.6 x 0.8 box. Run left/right at 6 tiles/s, jump with the feet rising about 2.2 tiles and covering about 4 tiles of run (only from the ground or a platform). Units are tiles; one env step = 1/30 s.
* **Actions (6)**: horizontal `[none, left, right][a % 3]`, jump when `a >= 3`.
* **One-way platforms** (in the built-in level): a static one (spawn drops onto it; it is out of reach from the ground) and a moving one that ferries the player across the 8-tile pit while carrying whoever stands on it. A level may have any number of moving platforms (also none).
* **Enemies**: each patrols between its own two x limits (given in the level; a wall inside the path is reported as an error), touch = death. A level may have any number of them (also none). One standing on a platform walks on it and is carried along by it.
* **Coins**: 9 (8 on the map, 1 of them sitting on the moving platform), circles with the original 5 px radius. Only coins drawn in the map exist; an `o` right above a moving platform sticks to it.
* **Goal**: a flag at the far right. The original level had no way to win; this is the one addition.
* **Speeds**: our player is slower than the Godot one (6 vs 11.25 tiles/s), so the platform and the enemy were scaled by the same factor (3.2 and 2.0 tiles/s); relative timing is preserved.
* **Reward**: +1 coin, +5 goal (ends the episode), -1 death by pit or enemy (ends the episode). Max return is 9 coins + 5 = 14. A scripted bot that waits for the ferry and hops the enemy scores 12.
* Episode is cut at 900 steps and treated as truncation (PPO bootstraps from the last state's value).
* **Observation (778 floats)**: 9 x 17 tile window around the player with 5 channels (solid, one-way / moving platform, coin, goal, enemy) plus 13 scalars: velocity, on-floor, sub-tile position, progress, time used, and relative position + direction of the *nearest* enemy and of the *nearest* moving platform (the window shows all of them; with none in the level these scalars read "far away, standing still"). The size is the same for every level, so a policy file fits any level and any enemy / platform count.

## Editing the level

The level is the ASCII picture `LEVEL` in `level.py`:

| symbol | meaning | symbol | meaning |
| --- | --- | --- | --- |
| `#` | solid tile | `-` | one-way platform (stand on it, pass through from below) |
| `o` | coin | `G` | goal (touch = win) |
| `P` | player spawn (exactly one) | `E` | enemy (any number, each `E` is one enemy) |
| `S` | extra start point (optional, used by random-start training) | `M` | moving platform: a run of `M` tiles in a row is one platform (any number) |
| `.` | empty | | |

The level is **checked every time it loads** (`levelcheck.py`), so a mistake fails early and says where (rows and columns count from 1, like the line numbers in your editor):

```text
the level has 2 problems (rows and columns count from 1):
  [unknown-symbol] not a level symbol: 'p' at row 2, col 10 (did you mean 'P'?).  Valid symbols: . # - o G P E S M
  [spawn-count] needs exactly one 'P' (player spawn), found 2: row 1, col 4; row 4, col 18
```

**Where things move** is written under the map, after a blank line, one line per mover (x in tiles, the centre of the thing; row and column count from 1, like the messages; `#` starts a comment). This is the end of the built-in level:

```text
...........####....###....#...........................................

platform 8 28 to 34
enemy 7 49 from 44.5625 to 52.4375
```

* `platform ROW COL [to STOP_X]`: the platform with an `M` tile at ROW, COL starts where its `M` tiles are, moves to `STOP_X` (left or right of the start) and back. (`no-coin`, from older levels, is still accepted and does nothing.)
* `enemy ROW COL from MIN_X to MAX_X`: the enemy at ROW, COL starts at its `E` and walks between those two x.
* No line: a platform moves 6 tiles to the right of its start, an enemy walks 3 tiles either way of its start (`DEFAULT_PLATFORM_TRAVEL`, `DEFAULT_ENEMY_REACH` in `level.py`). Walls never shorten an enemy's path: a wall inside it is an error that names the cells, so you move the wall or the limits.

* **Errors** stop the program, all of them at once: rows of different length, unknown symbols (typos), not exactly one `P`, bad path lines (unknown form, no such platform / enemy there, two lines for one, `from` > `to`), and paths that are not valid. For a **platform path** (everything the platform covers, edges included): it leaves the map, it does not move at all, it sweeps through a solid tile, a static `-` tile, a coin, the goal, the spawn or a start point `S`, it shares a stretch of its row with another platform, or with an enemy. For an **enemy path** (its body included): it leaves the map, it is shorter than 0.2 tiles, the enemy does not start inside it, it runs through a solid tile, a `-` tile, a coin or the goal, a hole in the ground below it (enemies do not fall), it shares a stretch of its row with another enemy, or it can reach the player at the real spawn (the player would be hit at the start; random starts push enemies away, the real spawn does not). Start points `S` inside an enemy path are fine.
* **Warnings** are logged and the level still loads: no goal `G`, a start point with no ground within 4 tiles below, an enemy path that comes within 3 tiles of the spawn, and coins / goals / start points that are completely walled in by solid tiles.

**Enemies on platforms, coins on platforms.**

* An `E` standing right on an `M` tile **rides that moving platform**: it walks on it between the platform's ends and is carried along, so its own walking speed adds to the platform's speed. Without a path line it walks the whole platform; with one, `MIN_X` / `MAX_X` are x *on the platform at its start*, and the enemy's body must stay on the platform (`enemy-rides-outside` otherwise).
* An `E` standing on a run of `-` tiles patrols only that run (same rule, with the run as the platform).
* An `o` right above an `M` tile is **stuck to that platform** and moves with it. A platform has a coin only if you draw one.
* Checks on top of the path checks: a rider may not walk through a coin stuck to its platform, a stuck coin may not travel through solid tiles, two riders on one platform may not share a stretch, another platform in a rider's row may not sweep through it, and solid tiles right above a platform's path give a warning (nobody can stand or ride there).

```text
.....E...o..........         enemy 3 4 from 2.5 to 5       <- on the platform at its start
..MMMMM.............
```

Several enemies and platforms: `E` and `M` can appear as often as you like. Neighbouring `M` tiles in a row are one platform of that width, so `MM.MM` is two 2-wide platforms (a stray gap splits a platform!). Enemies and platforms are numbered row by row, left to right. With no `E` or no `M` at all the level still loads and trains; the observation keeps its size.

![a level with three enemies and two moving platforms](preview_multi.png)

Try it: `uv run python -m platformer_ai.viewer --level docs/example_many.txt` (the level in the picture, with its path lines; the same level is also `docs/levels/03_many.txt`).

To check a level while you edit it, without starting anything else (a text file with the map rows and optional path lines also works):

```bash
uv run python -m platformer_ai.levelcheck                 # the level in level.py
uv run python -m platformer_ai.levelcheck my_level.txt
```

To try a level **without editing `level.py`**, put the ASCII rows in a text file and point `PLATFORMER_LEVEL` at it; it works for every command (`viewer`, `train`, `play`, `levelcheck`) and is validated the same way:

```bash
PLATFORMER_LEVEL=my_level.txt uv run python -m platformer_ai.viewer
```

Small levels work: a platform needs room for its whole path, and nothing else sets a minimum size (a 1-row level renders and runs; the viewer just shows a lot of sky). `tests/test_tiny_levels.py` runs the real environment on small or odd levels, with and without enemies / platforms, and `tests/test_multi.py` checks what several enemies and platforms do (killing, carrying, rider coins, nearest-thing scalars, random starts) (a few minutes in total, one process per level because they use the default level of `env.py`). `tests/test_levels_input.py` checks several levels of different sizes in one padded set.

A level that is not valid stops the program with a short message (which file, every problem with row / column or line, and the command to check it) instead of a traceback; warnings are logged with the file name too.

The check cannot tell whether a level is *beatable*: it finds things that are walled in completely, but not ones that are just too high or too far for the jump (the feet rise about 2.2 tiles). Train an agent on it to find out (or run `python -m platformer_ai.levelplan` on it, see [levelgen.md](levelgen.md)), and retrain after any change. The included policy (`runs/pretrained/`) loads for any level (the observation size is fixed) and plays most new levels; see [training.md](training.md) for what it was trained on.

## Several levels: the level is an input

The environment does not have the level built in: it takes it as data. `env.make_levels([...])` packs any number of levels of any sizes into one set of arrays, padded to the largest map and the largest numbers of enemies, platforms, coins and start points (masks switch the unused slots off, so they never move into view, kill or count). Every environment carries the index of the level it plays (`state.level`), and each reset picks a random level, so every training batch mixes all of them. The observation is the same 778 numbers for every level, so one network plays them all and old checkpoints still load.

```bash
uv run python -m platformer_ai.levelcheck my_levels/                            # check them all first
uv run python -m platformer_ai.train --levels my_levels/ extra.txt              # train on all of them at once
uv run python -m platformer_ai.train --levels my_levels/ --test-levels unseen/  # + evaluate on levels it never sees
uv run python -m platformer_ai.viewer --level unseen/hard.txt                   # watch the policy on any level
uv run python -m platformer_ai.play --level unseen/hard.txt
```

A folder stands for all `*.txt` files in it (`docs/levels/` has three small ones to start with: `--levels docs/levels/`). Without `--levels`, training uses the level of `level.py` (or `PLATFORMER_LEVEL`), exactly as before. With several levels the evaluation prints one line over all of them and one line per level (a summary per tier when there are more than 12, see [levelgen.md](levelgen.md)); `--test-levels` adds an `UNSEEN` evaluation on levels that are never trained on, which is the honest test of whether the agent learned to *play* rather than to memorise. The level names of a run are saved in `runs/.../levels.txt`.

In code:

```python
from platformer_ai import env as E, level as L
levels = E.make_levels(L.load_all(["my_levels/"]))            # or [L.build(text, "name"), ...]
state = E.reset(key, levels=levels)                           # a random level; level=i for a given one
state, obs, reward, done, info = E.step(state, action, levels=levels)          # keep_level=True: stay on it
obs = E.observe(state, levels)
```

Leaving `levels` out means the level of `level.py`, so a single-level run behaves exactly as before (same numbers). The one visible difference inside a padded set: when the player falls out of a level that is shorter than the tallest one, the observation window keeps showing the empty rows below it instead of stopping at the map's edge.
