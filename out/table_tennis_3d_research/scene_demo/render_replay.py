"""Animate the verified TT4D sample. Requires NumPy, Matplotlib and Pillow.
Run: python render_replay.py [--archive path/to/tt4d_pickles_small.zip] [--output replay.gif]
Input sample, credits, licensing and joint tree are documented in render_scene.py.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from render_scene import HERE, INK, MISS, MUTED, OBS, PARENTS, line, load_sample, plt, project, table
from matplotlib.collections import LineCollection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=HERE.parent / "datasets" / "tt4d_pickles_small.zip")
    parser.add_argument("--output", type=Path, default=HERE / "tt4d_replay.gif")
    args = parser.parse_args()
    sample = load_sample(args.archive)
    first, last = map(int, sample.segments[-1])
    frames = np.arange(first, last + 1)
    points = project(sample.ball_3d[frames])
    detected = sample.ball_2d[frames, 1] == 1
    missing = frames[~detected]
    assert frames[0] == 111 and frames[-1] == 159 and missing.tolist() == list(range(125, 134))
    source_ms = 1000.0 / sample.fps
    frame_ms = 10 * round(source_ms / 10)  # GIF stores centiseconds; 20 ms is widely supported.
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"],
                         "text.color": INK, "axes.unicode_minus": False})
    fig = plt.figure(figsize=(9.2, 5.2), dpi=100, facecolor="white")
    fig.text(.052, .916, "单打一拍的三维回放", fontsize=19, weight="bold")
    fig.text(.052, .858, "原速近似播放   ·   球与两名选手同步更新", color=MUTED, fontsize=10)
    status = fig.text(.951, .914, "", ha="right", fontsize=12, weight="bold")

    ax = fig.add_axes([.025, .235, .95, .59])
    ax.set_aspect("equal")
    ax.set(xlim=(-2.85, 3.04), ylim=(-.81, 1.96))
    ax.axis("off")
    for x in np.arange(-2.5, 3.01, .5):
        line(ax, [[x, -1, 0], [x, 1, 0]], "#e7edea", .7, 0)
    for y in np.arange(-1, 1.01, .5):
        line(ax, [[-2.5, y, 0], [3, y, 0]], "#e7edea", .7, 0)
    table(ax)
    joints = [project(skeleton[frames]) for skeleton in sample._skeletons]
    bone_indices = np.column_stack([PARENTS[1:], np.arange(1, 21)])
    players = []
    for color in ["#21587a", "#2a7767"]:
        bones = LineCollection([], colors=color, linewidths=3.1, zorder=4, capstyle="round")
        ax.add_collection(bones)
        dots = ax.scatter([], [], s=13, c=color, edgecolor="white", linewidth=.35, zorder=5)
        head = ax.scatter([], [], s=40, c=color, zorder=5)
        players.append((bones, dots, head))
    segments = np.stack([points[:-1], points[1:]], axis=1)
    edge_observed = detected[1:] & detected[:-1]
    trail = LineCollection([], linewidths=1.95, alpha=.85, zorder=6)
    ax.add_collection(trail)
    current = ax.scatter([], [], s=80, linewidths=2, zorder=8)

    timeline = fig.add_axes([.09, .197, .82, .057])
    timeline.set_xlim(first-.5, last+.5)
    timeline.set_ylim(0, 1)
    timeline.axis("off")
    timeline.bar(frames, np.full(len(frames), .25), width=.91, bottom=.22,
                 color=np.where(detected, "#ddc5b4", "#aa83bf"))
    marker, = timeline.plot([], [], marker="v", c=INK, ms=5)
    fig.text(.09, .168, "111 帧", fontsize=8.6, color=MUTED)
    fig.text(.42, .168, "125–133 帧无二维球检测", fontsize=8.6, color=MISS, ha="center")
    fig.text(.91, .168, "159 帧", fontsize=8.6, ha="right", color=MUTED)
    fig.text(.052, .097, "球和姿态均为单目估计。实心球有同帧二维检测；空心球为缺测帧的三维估计。", fontsize=9, color=MUTED)
    fig.text(.052, .045, "改绘自 Rahmanian 等，TT4D（2026） · s4MNtSvSysY · CC BY-NC-SA 4.0", fontsize=8.3, color=MUTED)

    output = []
    palette = None
    for i, frame in enumerate(frames):
        for skeleton, (bones, dots, head) in zip(joints, players):
            pose = skeleton[i]
            bones.set_segments(pose[bone_indices])
            dots.set_offsets(pose)
            head.set_offsets(pose[[4]])
        trail.set_segments(segments[:i])
        trail.set_color([OBS if has_xy else MISS for has_xy in edge_observed[:i]])
        trail.set_linestyle(["solid" if has_xy else (0, (1.5, 1.4)) for has_xy in edge_observed[:i]])
        current.set_offsets(points[[i]])
        current.set_edgecolor(OBS if detected[i] else MISS)
        current.set_facecolor(OBS if detected[i] else "white")
        state = "有二维球检测" if detected[i] else "缺测 · 三维补全"
        status.set_text(f"第 {frame} 帧  |  {state}")
        status.set_color(OBS if detected[i] else MISS)
        marker.set_data([frame], [.72])
        fig.canvas.draw()
        image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3])
        if palette is None:
            palette = image.convert("P", palette=Image.Palette.ADAPTIVE, colors=192)
        output.append(image.quantize(palette=palette, dither=Image.Dither.NONE))
    plt.close(fig)
    output[0].save(args.output, save_all=True, append_images=output[1:],
                   duration=frame_ms, loop=1, optimize=True, disposal=1)
    print(f"{args.output} | {len(output)} frames | {frame_ms} ms/frame | loop=1 | {args.output.stat().st_size} bytes")


if __name__ == "__main__":
    main()
