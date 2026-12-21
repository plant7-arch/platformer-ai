"""Headless rollout recorder: render trained agent episodes to MP4 (via ffmpeg) or WebP/GIF (via Pillow).

  uv run python -m platformer_ai.record [--params RUN] [--episodes 2] [--out rollout.mp4]
"""
from __future__ import annotations

import argparse
import functools
import os
import shutil
import subprocess
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

from platformer_ai import cli


def _build_parser() -> argparse.ArgumentParser:
    from platformer_ai import runs, terrain

    ap = argparse.ArgumentParser(description="Record headless policy rollouts to MP4, WebP, or GIF.")
    ap.add_argument("--params", default="latest",
                    help="'latest' (default), 'pretrained', a run folder/name under runs/, or a params.msgpack file")
    ap.add_argument("--out", default="rollout.mp4", help="output video path (.mp4, .webp, or .gif)")
    ap.add_argument("--episodes", type=int, default=2, help="number of episodes to record")
    ap.add_argument("--fps", type=int, default=60, help="output frame rate")
    ap.add_argument("--scale", type=int, default=2, help="integer scale over 480x270 (2 -> 960x540)")
    ap.add_argument("--assets", default=str(runs.project_path("assets")),
                    help="folder with sprites/ and fonts/ (default: assets/ of the project folder)")
    ap.add_argument("--sample", action="store_true", help="sample actions instead of argmax")
    ap.add_argument("--random-phases", action="store_true", help="random platform/enemy phases and jittered spawn")
    ap.add_argument("--theme", default="grass", choices=sorted(terrain.THEMES), help="ground material")
    ap.add_argument("--no-decor", action="store_true", help="no bushes / mushrooms on the ground")
    ap.add_argument("--hidden", type=int, default=128)
    cli.add_level_argument(ap)
    ap.add_argument("--seed", type=int, default=0)
    return ap


def record(args: argparse.Namespace) -> Path:
    import jax
    import jax.numpy as jnp
    import pygame
    from PIL import Image

    from platformer_ai import env as E
    from platformer_ai import level as L
    from platformer_ai import scene
    from platformer_ai import viewlogic as V
    from platformer_ai.viewer import BANNER_SECONDS, SHADOW, WHITE, YELLOW, Snap, load_agent

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext = out_path.suffix.lower()
    has_ffmpeg = shutil.which("ffmpeg") is not None
    use_pillow = ext == ".gif" or (ext == ".webp" and not has_ffmpeg)
    if not use_pillow and not has_ffmpeg:
        raise SystemExit("ffmpeg not found on PATH; install ffmpeg or use --out rollout.webp")

    assets = scene.load_assets(args.assets, args.theme, not args.no_decor)
    net, watch = load_agent(args.params, args.hidden, follow=False)
    if watch.params is None:
        raise SystemExit(f"no policy found at {watch.path} (train first or pass --params pretrained)")

    @jax.jit
    def act(params, obs, key):
        logits, _ = net.apply(params, obs)
        return jax.random.categorical(key, logits) if args.sample else jnp.argmax(logits)

    step = jax.jit(functools.partial(E.step, random_phases=args.random_phases))
    key = jax.random.PRNGKey(args.seed)
    key, k = jax.random.split(key)
    state = E.reset(k, random_phases=args.random_phases)
    obs = E.observe(state)

    # Warm up JIT
    print(f"compiling env & policy ({watch.path.parent.name}/{watch.path.name})...", flush=True)
    step(state, 0)
    act(watch.params, obs, key)

    pygame.init()
    s = max(1, args.scale)
    w, h = V.SCREEN_W * s, V.SCREEN_H * s
    surf = pygame.Surface((w, h))
    font = pygame.font.Font(str(Path(args.assets) / "fonts" / "PixelOperator8-Bold.ttf"), 8 * s)

    def draw_text(msg: str, x: float, y: float, color=WHITE, shadow: bool = True) -> None:
        if shadow:
            surf.blit(font.render(msg, False, SHADOW), (int(x) + s, int(y) + s))
        surf.blit(font.render(msg, False, color), (int(x), int(y)))

    cam = V.Camera()
    player_anim = V.Animator(V.ANIMS["player"])
    enemy_anim = V.Animator(V.ANIMS["enemy"])
    coin_anim = V.Animator(V.ANIMS["coin"])

    prev = cur = Snap(state)
    cam.snap(*V.to_px(cur.x, cur.y))
    face_left = False
    banner, hold_until = "", 0.0
    dt = 1.0 / args.fps
    now, acc = 0.0, 0.0
    ep_done = 0
    frames_written = 0
    report_every = args.fps * 3

    proc = None
    pil_frames: list[Image.Image] = []
    if not use_pillow:
        proc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-vcodec", "rawvideo",
                "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(args.fps),
                "-i", "-",
                *(
                    ["-c:v", "libwebp", "-pix_fmt", "bgra", "-lossless", "1", "-compression_level", "4", "-loop", "0"]
                    if ext == ".webp"
                    else ["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
                ),
                str(out_path),
            ],
            stdin=subprocess.PIPE,
        )

    print(f"recording {args.episodes} episode(s) at {args.fps} fps ({w}x{h})...", flush=True)
    try:
        while True:
            if now >= hold_until:
                if banner:
                    if ep_done >= args.episodes:
                        break
                    banner = ""
                    prev = cur
                    cam.snap(*V.to_px(cur.x, cur.y))
                acc += dt
                while acc >= E.DT and now >= hold_until:
                    key, k = jax.random.split(key)
                    action = int(act(watch.params, obs, k))
                    prev = cur
                    state, obs, _, done, info = step(state, action)
                    cur = Snap(state)
                    acc -= E.DT
                    if bool(done):
                        prev = Snap(info["final_state"])
                        if bool(info["goal"]):
                            banner = "Goal reached!"
                        elif bool(info["truncated"]):
                            banner = "Time is up"
                        else:
                            banner = "Game over"
                        hold_until = now + BANNER_SECONDS
                        ep_done += 1
                        acc = 0.0
                        print(
                            f"  episode {ep_done}/{args.episodes}: {banner.lower()} "
                            f"({prev.coins}/{L.N_COINS} coins, {now:.1f}s)",
                            flush=True,
                        )

            frozen = now < hold_until
            alpha = 1.0 if frozen else acc / E.DT
            a, b = (prev, prev) if frozen else (prev, cur)

            x = V.lerp_pos(a.x, b.x, alpha)
            y = V.lerp_pos(a.y, b.y, alpha)
            plat_x = [V.lerp_pos(p, q, alpha) for p, q in zip(a.plat_x, b.plat_x)]
            enemy_x = [V.lerp_pos(p, q, alpha) for p, q in zip(a.enemy_x, b.enemy_x)]
            face_left = V.facing_left(b.vx, face_left)
            px, py = V.to_px(x, y)
            cam.update(px, py, dt)

            frame = scene.compose(
                assets, cam.top_left(),
                player_xy=(x, y), player_flip=face_left,
                player_frame=player_anim.frame(V.player_anim(b.vx, b.vy), now),
                enemy_x=enemy_x, enemy_flip=list(b.enemy_dir < 0),
                enemy_frame=enemy_anim.frame("walk", now),
                coin_frame=coin_anim.frame("spin", now),
                coins_alive=b.coins_alive, plat_x=plat_x,
            )

            img = pygame.image.frombuffer(frame.tobytes(), (V.SCREEN_W, V.SCREEN_H), "RGB")
            img = pygame.transform.scale(img, (w, h))
            surf.blit(img, (0, 0))

            cx, cy = cam.top_left()
            for msg, left, top in V.world_labels():
                draw_text(msg, (left - cx) * s, (top - cy) * s, shadow=False)
            anchor = V.score_label_anchor()
            if anchor is not None:
                lines = V.wrap_words(V.score_text(b.coins), V.SCORE_LABEL_WIDTH, lambda t: font.size(t)[0] / s)
                for i, line in enumerate(lines):
                    lw = font.size(line)[0]
                    sx = (anchor[0] - cx) * s - lw / 2
                    sy = (anchor[1] - (len(lines) - i) * 9 - cy) * s
                    draw_text(line, sx, sy, shadow=False)

            draw_text(f"Coins {b.coins}/{L.N_COINS}", 4 * s, 4 * s, YELLOW)
            draw_text(f"AGENT   return {b.ret:.1f}", 4 * s, 14 * s)
            if watch.label:
                draw_text(V.fit_text(watch.label, V.HUD_CHARS), 4 * s, 24 * s)
            if frozen and banner:
                lw = font.size(banner)[0]
                draw_text(banner, (w - lw) // 2, 40 * s, YELLOW)

            rgb = pygame.image.tobytes(surf, "RGB")
            if use_pillow:
                pil_frames.append(Image.frombytes("RGB", (w, h), rgb))
            else:
                assert proc is not None and proc.stdin is not None
                proc.stdin.write(rgb)

            frames_written += 1
            if frames_written % report_every == 0:
                print(f"  rendered {now:.1f}s ({frames_written} frames)...", flush=True)
            now += dt
    finally:
        pygame.quit()
        if proc is not None:
            if proc.stdin is not None:
                proc.stdin.close()
            if proc.wait() != 0:
                raise SystemExit("ffmpeg failed while encoding rollout video")

    if use_pillow and pil_frames:
        pil_frames[0].save(
            out_path, save_all=True, append_images=pil_frames[1:],
            duration=round(1000 / args.fps), loop=0, lossless=(ext == ".webp"),
        )

    print(f"saved {ep_done} episode(s) to {out_path} ({now:.1f}s @ {args.fps} fps)", flush=True)
    return out_path


def main() -> None:
    cli.level_from_argv()
    args = _build_parser().parse_args()
    record(args)


if __name__ == "__main__":
    main()
