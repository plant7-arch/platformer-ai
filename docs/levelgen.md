# Procedural Level Generation & Adaptive Curriculum

This guide covers `levelgen` (3-tier procedural level generation with beam-search beatability checks), TOML/CLI configuration, large-set evaluation, and `--curriculum` training.

## Generated levels: many levels it has never seen

`levelgen` writes random levels: spawn on the left, flag on the right, 40 to 80 tiles wide, 10 to 12 rows, built from segments (flat ground, steps, gaps, ledges, ferries over pits, patrolling enemies, stepping stones, upper platforms with coins, riders on platforms and ledges), with a start point `S` in front of every hard part.

```bash
uv run python -m platformer_ai.levelgen                    # gen/train/ (300 levels) and gen/test/ (60), seed 0, ~4 min on CPU
uv run python -m platformer_ai.levelgen --show 2 --tiers 3 # just print a few (each marked beatable or not), write nothing
uv run python -m platformer_ai.train --levels gen/train/ --test-levels gen/test/ --name generated
uv run python -m platformer_ai.viewer --level gen/test/t3_0002.txt
```

* **Valid**: every level passes `levelcheck` with no errors *and no warnings* (the generator retries until it does).
* **Beatable**: every segment stays inside what the physics allow (the feet rise at most about 2.2 tiles and a jump covers about 4 tiles, so: steps up of at most 2, gaps of at most 3, ledges 2 above the ground), and `levelplan` then plays every level with a beam search over the real `env.step`: from the spawn with fixed phases and twice with random phases. A level it cannot finish within the 900 steps is thrown away and replaced. The hand-made levels and the built-in level all pass the search; a 5-tile gap or a 3-tile wall does not. `uv run python -m platformer_ai.levelplan FILES_OR_FOLDERS` checks any level files the same way.
* **Tiers** (in the file name, `t2_0013.txt`, and in a comment line of the file), in equal shares:

| tier | width | what is in it |
| --- | --- | --- |
| 1 | 40-55 | gaps of 1-2, steps of 1, ledges, at most one enemy and one ferry |
| 2 | 50-70 | gaps up to 3, steps of 2, more enemies and ferries, stepping stones, upper platforms with coins |
| 3 | 60-80 | gaps of 2-3, two enemies on one stretch, enemies on ledges, riders on ferries and upper platforms |

Training picks the levels uniformly whatever their tier, unless you use `--curriculum` (below), which picks them by how often the agent fails them. `levelgen.tier_of(name)` reads the tier of a file.

* `--seed` gives another set; the test set uses its own seed (`seed + 1000003`), so it never shares a level with the training set. The same seed gives the same levels. `gen/` is not in git: regenerate it with the command above.

## Shaping the levels: settings file or options

Everything the generator does can be changed, either in a settings file (TOML) or with options, or both: every setting has a name, the file uses it as a key, and the command line has an option for the common ones plus `--set NAME=VALUE` for every one (also per tier and for the held-out set). The command line wins over the file.

```bash
uv run python -m platformer_ai.levelgen --config docs/levelgen/tier3_drill.toml            # a ready-made set
uv run python -m platformer_ai.levelgen --tiers 3 --riders 2 --min ferry=1 --out gen_hard  # the same kind of thing
uv run python -m platformer_ai.levelgen --config my.toml --gap 3 --print-settings          # show, write nothing
uv run python -m platformer_ai.levelgen --help                                             # every option
```

| setting | option | what it does |
| --- | --- | --- |
| `out`, `seed`, `train`, `test`, `test_seed`, `verify` | `--out` `--seed` `--train` `--test` `--test-seed` `--no-verify` | what to write |
| `tiers` | `--tiers 3`, `--tiers 1=1,2=1,3=3` | which tiers, in which shares |
| `width`, `height` | `--width 60-80`, `--height 10-12` | level size (per tier by default) |
| `gap`, `stone_gap`, `max_step` | `--gap 2-3`, `--stone-gap 2-3`, `--max-step 2` | how wide the pits, how high the steps (the physics cap them: gap 4, step 2) |
| `max_enemies` | `--max-enemies 4` | enemies per level at most |
| `only`, `without` | `--only gap,enemy`, `--without stones` | which segment kinds are used |
| `weight.KIND` | `--weight enemy=2,gap=0.5` | how often a kind is picked, times its built-in weight (0 = never) |
| `limit.KIND`, `min.KIND` | `--limit ferry=2`, `--min ferry=1` | at most / at least N of a kind per level |
| `coins` | `--coins 2` | coin amount (0 = none) |
| `riders` | `--riders 2` | enemies on ledges and riding platforms (1 = the tier-3 amount, 0 = none) |
| `pairs`, `narrow_stones` | `--pairs 0.6`, `--narrow-stones 0.5` | chance of two enemies on one stretch / of 1-tile stepping stones |

Segment kinds: `flat`, `step`, `gap`, `enemy`, `ledge`, `ferry`, `stones`, `upper` (a moving platform above the ground). In a file, a setting at the top applies to every tier, `[tier.3]` to one tier, `[test_set]` to the held-out set only (and `[test_set.tier.3]`); the more specific one wins. On the command line: `--set tier.3.riders=2`, `--set test_set.tiers=1,2,3`. `docs/levelgen/example.toml` lists every setting with its built-in value.

Without any settings the generator makes exactly the levels it always made. Every set saves its settings as `OUT/settings.toml` (with the resolved tiers as comments), so `--config gen/settings.toml` makes the same set again. Settings that cannot work are refused with the reason (`gap 5-5 is outside 1-4 (a jump covers about 4 tiles ...)`, `no segment kind 'enemie' (did you mean 'enemy'?)`), and the beatability search still checks every level.

**Tier-3 drill** (`docs/levelgen/tier3_drill.toml`): 600 training levels, 60% tier 3, with riders twice as often and more narrow stepping stones, ferries and upper platforms (what the first generated run failed on most), and the standard held-out set, so its `UNSEEN` numbers compare directly with a run on `gen/`:

```bash
uv run python -m platformer_ai.levelgen --config docs/levelgen/tier3_drill.toml
uv run python -m platformer_ai.train --levels gen_t3/train/ --test-levels gen_t3/test/ \
    --init-from <your generated run> --total-steps 100000000 --name t3_drill
```

**Evaluation with many levels.** Up to 12 levels the `EVAL` lines name every level, as before. With more, they print one line per tier, how many levels are at goal rate 0 / below 0.5 / 0.5-0.9 / 0.9 and up, and the 5 worst levels:

```text
    EVAL UNSEEN greedy  540 fresh episodes, random phases:  return  4.10  coins  2.9  goal 0.71  max_x  52.3  len  301
        tier 1     20 levels   return  6.40  coins  3.4  goal 0.95  max_x  47.1
        ...
        levels by goal rate:  0: 3   <0.5: 6   0.5-0.9: 14   >=0.9: 37
        worst: t3_0017.txt 0.00 (x 21),  ...
```

Every evaluation runs at least 4 episodes per level (`--eval-per-level`, at least 512 in total), so 300 levels take 1200 episodes. The held-out levels get as many unless you set `--test-eval-per-level N`: 60 levels x 50 episodes is 3000 episodes, a second or two on the GPU, and makes the per-level `UNSEEN` numbers much firmer (with 9 episodes a level's goal rate can easily be 20 points off; the tier and overall lines are already reliable).

## Adaptive curriculum: practise what it fails on

By default every reset picks a training level uniformly, so a level the agent already finishes 99% of the time gets as much practice as one it finishes half the time. `--curriculum` changes that:

```bash
uv run python -m platformer_ai.train --levels gen_t3/train/ --test-levels gen_t3/test/ --curriculum \
    --init-from pretrained --name t3_curriculum
```

* **What it measures**: for every level, the episodes of the training rollouts that started at the real spawn and ended, and whether they reached the flag. That is free (thousands per update, no extra evaluation), and the counts fade by `--curriculum-decay` (0.95) per update, so about the last 20 updates count and the estimate follows the agent as it improves. A level without episodes yet counts as 50%.
* **How it picks**: `chance = mix / L + (1 - mix) * failure share`. `--curriculum-mix` (0.3) of the resets stay uniform over all levels, so mastered levels are still practised and not forgotten; the rest go to the levels in proportion to how often the agent fails them. Everything stays on the GPU; nothing slows down.
* **What you see**: after every evaluation a line like `CURRICULUM  practice: tier 1 14%, tier 2 21%, tier 3 65%  |  hardest 60 levels get 31% of resets (uniform: 10%)  |  est. goal from training episodes 0.94`, at `-v 2` and in the final block also the five most practised levels. Every save writes `runs/<run>/curriculum.csv` (each level's estimated goal rate, faded episode count and chance of being picked), and `--resume` continues the curriculum where it was.
* The evaluation is not affected: `EVAL` lines still play every level equally, so runs with and without the curriculum compare directly. Without `--curriculum` training is exactly as before.
