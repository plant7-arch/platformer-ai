<h1 align="center">
  <img src="docs/logo.png" height="44" align="absmiddle" alt="Platformer AI logo" />&nbsp; Platformer AI
</h1>

<h3 align="center">Pure JAX GPU Platformer &amp; PPO (~600k steps/s on a Single GPU)</h3>

<p align="center">
  <a href="https://plant7-arch.github.io/platformer-ai/"><img src="https://img.shields.io/badge/Live_Editor-Try_in_Browser-c724c4?style=flat&logo=googlechrome&logoColor=white" alt="Live Editor" /></a>
  <a href="https://colab.research.google.com/github/plant7-arch/platformer-ai/blob/main/notebooks/quickstart.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab" /></a>
  <a href="https://docs.jax.dev/"><img src="https://img.shields.io/badge/PPO-Pure_JAX-8B5CF6?style=flat&logo=python&logoColor=white" alt="Pure JAX PPO" /></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat&logo=python&logoColor=white" alt="Python 3.12+" /></a>
</p>

<p align="center">
  <a href="https://github.com/plant7-arch/platformer-ai/releases"><img src="https://img.shields.io/github/v/release/plant7-arch/platformer-ai" alt="Release" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/plant7-arch/platformer-ai" alt="License: MIT" /></a>
  <a href="https://github.com/plant7-arch/platformer-ai/actions/workflows/ci.yml"><img src="https://github.com/plant7-arch/platformer-ai/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://github.com/plant7-arch/platformer-ai/actions/workflows/pages.yml"><img src="https://github.com/plant7-arch/platformer-ai/actions/workflows/pages.yml/badge.svg" alt="Deploy Pages" /></a>
</p>

<div align="center">
  <a href="https://plant7-arch.github.io/platformer-ai/">
    <img width="720" height="404" alt="Platformer AI demo" src="docs/demo.webp" />
  </a>
</div>

<p align="center">
  <em>Pretrained PPO agent on moving platforms and patrolling enemies. <a href="https://plant7-arch.github.io/platformer-ai/">Edit levels live in your browser.</a></em>
</p>

<br />

A platformer written as pure JAX functions, plus PPO. Environment stepping, the policy, GAE, and optimizer updates all run inside one jitted function on the GPU, with no game engine and no CPU round trips (the CPU only dispatches the update and reads back a few logging numbers). You can edit levels and watch the pretrained policy play them in your browser or locally with `python -m platformer_ai.editor`, or open the pygame viewer and press `Tab` to play the level yourself.

## Benchmarks & performance

Training runs at about **600k steps/s**, so 25M environment steps take roughly **1 minute** on an RTX 3050 laptop GPU (plugged in).

Pretrained policy (`runs/pretrained/params.msgpack`) evaluated with `python -m platformer_ai.evaluate` (greedy actions, random platform and enemy phases, jittered spawn):

| Evaluation set | Goal completion rate |
| :--- | :---: |
| Built-in level (`docs/builtin.txt`, same map as `level.py`) | **99%** (296/300) |
| Handcrafted levels (`docs/levels/`, incl. `03_many.txt` / `example_many.txt`) | **92% to 100%** per level |
| 60 procedural test levels (`gen_t3/test/` = `gen/test/`, 50 episodes each) | **97%** (Tier 3: **95%**) |
| 120 unseen freshly generated levels (`--seed 777 --train 0 --test 120 --test-seed 4242`, 30 eps each) | **97%** (Tier 3: **95%**) |

The full training recipe (~8 minutes total across 3 stages on an RTX 3050) and evaluation commands are in [docs/training.md](docs/training.md).

## Quick start

### Try the live editor in your browser

<a href="https://plant7-arch.github.io/platformer-ai/"><img src="https://img.shields.io/badge/Live_Editor-Try_in_Browser-c724c4?style=flat&logo=googlechrome&logoColor=white" alt="Live Editor" /></a>

Pause (`Space`) to paint or erase tiles (`#`, `-`, `o`, `M`, `E`, `G`, `P`), edit enemy and moving platform paths, switch between `Live+Anchors` and `Blueprint` views, or import and export ASCII `.txt` levels. Unpause to watch the pretrained PPO policy play your level live, with action probabilities and value estimates updated every step. Everything runs locally in the browser, with nothing to install.

### Train in the browser (free Colab T4 GPU)

<a href="https://colab.research.google.com/github/plant7-arch/platformer-ai/blob/main/notebooks/quickstart.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab" /></a>

Click the badge and run **Runtime → Run all** to train 25M steps in about 1 to 1.5 minutes on a free T4 GPU, evaluate on `docs/levels/`, and watch a rendered rollout clip inline.

### Local installation

Needs [uv](https://docs.astral.sh/uv/), which installs the Python version pinned in `.python-version`. The lockfile targets an NVIDIA GPU with CUDA 12 (`jax[cuda12]`, which also runs on CUDA 13 drivers). For CUDA 13, change the dependency in `pyproject.toml` to `jax[cuda13]`; for CPU only, change it to plain `jax` (it works, just slower), then run `uv sync` again. (Left at `jax[cuda12]` on a machine without an NVIDIA GPU, everything still runs on the CPU, but every command first prints a long warning that CUDA could not be loaded.)

```bash
git clone https://github.com/plant7-arch/platformer-ai.git
cd platformer-ai
uv sync

uv run python -m platformer_ai.editor                 # local level editor (Ctrl+S saves to disk, policy switcher, no JAX startup)
uv run python -m platformer_ai.editor --level docs/levels/03_many.txt   # open and edit a level file directly
uv run python -m platformer_ai.viewer                 # pygame viewer (watch the agent or press Tab to play yourself)
uv run python -m platformer_ai.train                  # train your own on the built-in level: 25M steps, into a new runs/<date>_<time>/
uv run python -m platformer_ai.runs                   # list the runs; the latest one is what viewer / play / evaluate use
uv run python -m platformer_ai.evaluate --levels docs/levels/ --all   # score the policy on handcrafted levels (or docs/builtin.txt)
uv run pytest                                         # tests (about 5 minutes on the GPU, longer on the CPU, e.g. 8 on 2 cores)
uv run python check_gpu.py                            # optional: does JAX see the GPU? (prints the devices, runs a matmul)
```

`platformer_ai.editor` runs the same browser editor on `127.0.0.1` without loading JAX. It checks levels with `levelcheck` before saving to disk (`Ctrl+S`, or `Ctrl+Shift+S` for Save As) and lets you switch between any `runs/*/params.msgpack` policy from the top bar (or pass `--policy FILE` and `--port PORT`).

Commands can be run from the repository folder or any subfolder: `runs/` and `assets/` always resolve to the repository root, while level files and other paths you pass are relative to your current directory.

Optional JAX settings (put in a gitignored `.env` and run `uv run --env-file .env ...`, or `export` in your shell):

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false      # do not grab all GPU memory up front
JAX_COMPILATION_CACHE_DIR=.jax_cache     # faster start from the second run on
```

*(If you set `UV_ENV_FILE=.env` in your shell profile instead, every `uv run` requires a `.env` in the current folder, including in a fresh clone.)*

If you run out of GPU memory, lower `--num-envs` (default `1024`). On a laptop, plug it in: on battery the GPU drops to a lower power state and training can be several times slower.

## Documentation

| Guide | What it covers |
| :--- | :--- |
| [docs/training.md](docs/training.md) | Training flags, reading logs and `-v` verbosity, managing and resuming runs, live viewer/play controls, policy evaluation, reproducing `runs/pretrained/`, and extending the codebase |
| [docs/level-format.md](docs/level-format.md) | Game physics and observation space (778 floats), ASCII level syntax, `levelcheck.py` validation, moving platform and enemy path rules, and multi-level training API |
| [docs/levelgen.md](docs/levelgen.md) | Procedural level generator (3 difficulty tiers), beam search beatability verification (`levelplan`), TOML/CLI shaping options, `tier3_drill.toml`, and adaptive `--curriculum` training |
| [CHANGELOG.md](CHANGELOG.md) | Version history (version is in `pyproject.toml` and printed in the `uv run pytest` header) |

## Project layout

```text
src/platformer_ai/
  level.py          the level as ASCII (edit it! also holds the S start points)
  levelcheck.py     checks the level when it loads: errors with row/col, warnings in the log
  levelgen.py       random levels in 3 difficulty tiers (valid and beatable), writes gen/train/ and gen/test/
  levelsettings.py  the generator's settings: built-in tiers, settings file + options, checks
  levelplan.py      beam search over the real env: can a level be finished? (used by levelgen)
  env.py            reset / step / observe: pure functions on a small pytree; vmap for many envs; the level is an input
  cli.py            the --level FILE option of viewer / play
  runs.py           run folders, finding the latest run, `python -m platformer_ai.runs` lists them
  ppo.py            PureJaxRL-style PPO (MLP actor-critic)
  evaluate.py       fixed GPU evaluation (also during training); `python -m platformer_ai.evaluate` scores a policy on levels
  train.py          training loop, prints metrics + periodic evaluation, saves params
  play.py           watch a trained policy in the terminal (ASCII)
  policywatch.py    viewer / play follow a run: load a newer params.msgpack between episodes
  render.py         ASCII rendering
  terminal.py       alternate-screen drawing used by play.py
  editor.py         local level editor (`python -m platformer_ai.editor`): disk save, --level, live policy switcher
  viewer.py         pygame window: watch the agent or play yourself (reads the env, never trains)
  viewlogic.py      viewer logic without pygame/jax: coordinates, animation, camera, controls
  scene.py          numpy renderer for one 480x270 frame (tilemaps + sprites)
  terrain.py        draws terrain, backdrop, decorations and the goal flag from the ASCII level (so level edits show up)
web/                browser level editor (JS engine + PPO inference, deployed to GitHub Pages)
scripts/            export_web_policy.py (packs runs/pretrained/params.msgpack into web/index.html during Pages build)
assets/             sprites/ and fonts/ from the Brackeys platformer bundle (CC0)
docs/               documentation guides (training.md, level-format.md, levelgen.md), example levels, generator configs, previews
runs/               one folder per training run (params.msgpack, run.json, levels.txt); runs/pretrained/ = the included policy
gen/, gen_*/        generated level sets (not in git; levelgen makes them again, identically)
tests/              environment, levels and level checks, generator, PPO, curriculum, evaluation, runs, viewer, and local editor
check_gpu.py        prints the JAX devices and runs one matmul: is the GPU used?
```

## Credits and license

Code is released under the [MIT License](LICENSE). Art and fonts are from the [Brackeys Platformer Bundle](https://brackeysgames.itch.io/brackeys-platformer-bundle) (CC0).
