"""Render TT4D single rally using Python, Matplotlib and NumPy.
Run: python render_scene.py [--archive <tt4d_pickles_small.zip>] [--output image.png]
Source: https://people.eecs.berkeley.edu/~nimsi/tt4d/tt4d_pickles_small.zip
N. Rahmanian, D. Kienzle, T. Gossard, D. Kalaria, R. Lienhart, S. S. Sastry.
TT4D data and this adapted figure: CC BY-NC-SA 4.0, https://creativecommons.org/licenses/by-nc-sa/4.0/
Joint tree and table geometry: https://github.com/Nimsi123/tt4d/tree/e675ffd66f0e47ee813c6fda11646a60219e2d0d/src/rtt_utils
"""
import argparse
import hashlib
import io
from pathlib import Path
import pickle
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
import numpy as np

HERE = Path(__file__).resolve().parent
CLIP = "s4MNtSvSysY_177184_177904_0_0_1_1"
SHA = "877ca33ad2f2a8e23e57f2a69ff02ce572834d8cc0dc5204ddf2c2ca3fe2802b"
PARENTS = [-1, 0, 1, 2, 3, 2, 5, 6, 7, 2, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19]
INK, MUTED, OBS, MISS = "#18363f", "#47616a", "#a63c08", "#794196"


class Sample:
    """Passive stand-in for the verified archive's attribute container."""


class SampleReader(pickle.Unpickler):
    def find_class(self, module, name):
        from numpy.core.multiarray import _reconstruct, scalar
        targets = {("ttg.types.tt4d", "TT4D"): Sample,
                   ("numpy.core.multiarray", "_reconstruct"): _reconstruct,
                   ("numpy.core.multiarray", "scalar"): scalar,
                   ("numpy", "dtype"): np.dtype, ("numpy", "ndarray"): np.ndarray}
        return targets[module, name]


def load_sample(archive_path):
    data = archive_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("The official TT4D small archive is required.")
    with ZipFile(io.BytesIO(data)) as archive:
        member = f"tt4d_pickles/{CLIP}_tt4d_processed.pkl"
        return SampleReader(io.BytesIO(archive.read(member))).load()


def project(points):
    """Orthographic, with a single metric scale and the author’s Z axis pointing up."""
    yaw, elevation = np.radians([18, 24])
    right = [np.cos(yaw), -np.sin(yaw), 0]
    up = [np.sin(yaw)*np.sin(elevation), np.cos(yaw)*np.sin(elevation), np.cos(elevation)]
    return np.asarray(points) @ np.array([right, up]).T


def line(ax, points, color, width, layer):
    ax.plot(*project(points).T, c=color, lw=width, zorder=layer, solid_capstyle="round")


def table(ax):
    length, width, height = 1.37, .7625, .76
    for x in (-length, length):
        for y in (-width, width):
            line(ax, [[x, y, 0], [x, y, height]], "#839c99", 1.3, 1)
    corners = [[-length,-width,height], [length,-width,height], [length,width,height], [-length,width,height]]
    ax.add_patch(Polygon(project(corners), facecolor="#d9eae4", edgecolor="#557c75", lw=1.2, zorder=2))
    line(ax, [[-length,0,height],[length,0,height]], "white", 1.1, 3)
    half_net, top = width + .1525, height + .1525
    net = [[0,-half_net,height],[0,half_net,height],[0,half_net,top],[0,-half_net,top]]
    ax.add_patch(Polygon(project(net), facecolor="#bbd7cc", edgecolor="#58817a", lw=.8, zorder=3))
    for y in np.linspace(-half_net, half_net, 22):
        line(ax, [[0,y,height],[0,y,top]], "#839f98", .4, 3)
    line(ax, [[0,-half_net,top],[0,half_net,top]], "#345a56", 1.3, 3)


def track(ax, x, y, visible, width, dot_size):
    for i in range(1, len(x)):
        detected = visible[i-1] and visible[i]
        ax.plot(x[i-1:i+1], y[i-1:i+1], c=OBS if detected else MISS, lw=width,
                ls="-" if detected else (0, (1.5, 1.4)), zorder=6)
    ax.scatter(x[visible], y[visible], s=dot_size, c=OBS, zorder=7)
    ax.scatter(x[~visible], y[~visible], s=dot_size*1.65, facecolor="white", edgecolor=MISS, lw=.9, zorder=7)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=HERE.parent/"datasets"/"tt4d_pickles_small.zip")
    parser.add_argument("--output", type=Path, default=HERE/"tt4d_scene.png")
    args = parser.parse_args()
    sample = load_sample(args.archive)
    first, last = map(int, sample.segments[-1])
    assert (first, last) == (111, 159) and sample.label == "singles"
    frames = np.arange(first, last + 1)
    ball, visible = sample.ball_3d[frames], sample.ball_2d[frames, 1] == 1
    assert frames[~visible].tolist() == list(range(125, 134))
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","Noto Sans CJK SC","DejaVu Sans"],
                         "text.color":INK,"axes.labelcolor":INK,"axes.unicode_minus":False})
    fig = plt.figure(figsize=(10.2,6.2), facecolor="white")
    fig.text(.055,.935,"单打回合中的一拍", fontsize=22, weight="bold")
    fig.text(.055,.884,"两名选手的姿态取自第 111 帧，球路叠加第 111–159 帧（约 0.95 秒）。", fontsize=11,color=MUTED)
    handles = [Line2D([0],[0],color=OBS,lw=2,marker="o",ms=4,label="有二维球检测"),
               Line2D([0],[0],color=MISS,lw=1.7,ls="--",marker="o",ms=4,markerfacecolor="white",label="缺二维检测，仅有推断")]
    fig.legend(handles=handles,loc="upper right",bbox_to_anchor=(.957,.975),fontsize=9.5,frameon=False,handlelength=2.5)
    ax = fig.add_axes([.055,.405,.89,.47])
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set(xlim=(-2.55,2.97),ylim=(-.52,1.89))
    for x in np.arange(-2.5,3.01,.5):
        line(ax, [[x,-1,0],[x,1,0]], "#e7edea", .6, 0)
    for y in np.arange(-1,1.01,.5):
        line(ax, [[-2.5,y,0],[3,y,0]], "#e7edea", .6, 0)
    table(ax)
    for joints, color in zip(sample._skeletons, ["#21587a","#2a7767"]):
        xy = project(joints[first])
        for child in range(1,21):
            ax.plot(*xy[[PARENTS[child],child]].T, c=color,lw=2.8,zorder=4,solid_capstyle="round")
        ax.scatter(*xy.T,s=14,c=color,edgecolor="white",lw=.35,zorder=5)
        ax.scatter(*xy[4],s=34,c=color,zorder=6)
    xy = project(ball)
    track(ax,*xy.T,visible,width=2.15,dot_size=6.5)
    for i, tag in [(0,"111 · 起点"),(-1,"159 · 终点")]:
        ax.annotate(tag,xy[i],xytext=(1,14),textcoords="offset points",ha="center",fontsize=8.7,color=OBS)
    profile = fig.add_axes([.13,.211,.78,.18])
    profile.axvspan(124.5,133.5,color="#f2edf6",zorder=0)
    profile.axhline(.76,c="#719288",ls=(0,(4,4)),lw=1)
    profile.text(159,.78,"台面 0.76 m",fontsize=8.3,ha="right",color="#527369")
    track(profile,frames,ball[:,2],visible,width=1.7,dot_size=8)
    profile.text(129,1.32,"125–133 帧缺少二维球检测",ha="center",color=MISS,fontsize=8.5)
    profile.set(xlim=(110.5,159.5),ylim=(.72,1.43),xticks=[111,119,125,133,141,149,159],
                yticks=[.8,1.,1.2,1.4],xlabel="处理后帧号（从 0 开始）",ylabel="球心高度（m）")
    profile.grid(axis="y",c="#e3e9e6",lw=.6)
    profile.set_axisbelow(True)
    for edge in ("top","right"):
        profile.spines[edge].set_visible(False)
    for edge in ("left","bottom"):
        profile.spines[edge].set_color("#b5c4c1")
    profile.tick_params(labelsize=8.5,colors=MUTED,length=3,pad=3)
    fig.text(.055,.082,"球与骨架均为作者从单目转播生成的伪标签。实心点表示同帧存在二维球检测，空心点对应缺测帧。",fontsize=9,color=MUTED)
    fig.text(.055,.044,"数据改绘自 Rahmanian 等，TT4D（2026） · 源视频 s4MNtSvSysY · CC BY-NC-SA 4.0",fontsize=8.5,color=MUTED)
    fig.savefig(args.output,dpi=180,facecolor="white")
    plt.close(fig)
    print(f"{args.output} | {CLIP} | {len(frames)} frames | {visible.sum()} observations")


if __name__ == "__main__":
    main()
