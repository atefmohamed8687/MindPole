"""Render two greedy policies from the same starting state. Requires FFmpeg."""

import subprocess
from PIL import Image, ImageDraw, ImageFont
from task01_environment.environment import make_env
from task02_dqn.dqn import load
from pathlib import Path
import torch


def rollout(agent):
    net = load(Path("results") / f"{agent}23" / "model.pt")
    env = make_env()
    s, _ = env.reset(seed=600000)
    frames = [s]
    while True:
        s, _, end, limit, _ = env.step(net.select_action(s))
        frames.append(s)
        if end or limit:
            break
    env.close()
    return frames


def frame(runs, t):
    import math

    im = Image.new("RGB", (1120, 540), "#101E30")
    draw = ImageDraw.Draw(im)

    def label(x, y, text, size=18, color="white"):
        draw.text(
            (x, y), text, font=ImageFont.truetype("DejaVuSans.ttf", size), fill=color
        )

    label(34, 24, "MindPole   /   Same start, two policies", 30)
    label(
        35,
        70,
        "CartPole-v1     •     Training seed 23     /     Reset 600000     /     Greedy actions     /     Half speed",
        17,
        "#ABC4D3",
    )
    for j, (name, frames, color) in enumerate(
        zip(["A   Baseline DQN", "D   MindPole"], runs, ["#7DB6FF", "#55DEC4"])
    ):
        x = 28 + j * 544
        draw.rounded_rectangle((x, 122, x + 520, 502), 20, "#1B3047")
        label(x + 22, 143, name, 21, color)
        last = len(frames) - 1
        k = min(t, last)
        pos, _, angle, _ = frames[k]
        cx = x + 260 + float(pos) * 85
        draw.line((x + 36, 377, x + 484, 377), "#7993AD", 2)
        draw.rounded_rectangle((cx - 27, 340, cx + 27, 366), 6, color)
        for dx in [-16, 16]:
            draw.ellipse((cx + dx - 6, 365, cx + dx + 6, 377), "#B6CADA")
        draw.line(
            (cx, 346, cx + 145 * math.sin(angle), 346 - 145 * math.cos(angle)),
            "#FFD487",
            8,
        )
        draw.ellipse((cx - 6, 340, cx + 6, 352), "#101E30")
        label(x + 24, 407, f"{k:03} / 500", 23)
        label(
            x + 296,
            409,
            "Balanced" if k == 500 else "Stopped" if k == last else "Running",
            19,
            color,
        )
        draw.rounded_rectangle((x + 24, 457, x + 496, 465), 4, "#40566D")
        if k:
            draw.rounded_rectangle((x + 24, 457, x + 24 + 472 * k / 500, 465), 4, color)
    return im


if __name__ == "__main__":
    torch.set_num_threads(1)
    runs = [rollout(a) for a in "AD"]
    print([len(run) - 1 for run in runs])
    with subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1120x540",
            "-r",
            "25",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "22",
            "-movflags",
            "+faststart",
            "results/demo.mp4",
        ],
        stdin=subprocess.PIPE,
    ) as proc:
        for t in range(max(map(len, runs)) + 40):
            proc.stdin.write(frame(runs, t).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("FFmpeg failed")
