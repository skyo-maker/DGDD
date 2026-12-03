"""Generate explanatory mathematical figures; no measured video data is used."""
from pathlib import Path
import os

BASE = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(BASE / '.matplotlib'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

FONT = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family': FONT.get_name(), 'axes.unicode_minus': False,
                     'font.size': 11, 'axes.spines.top': False,
                     'axes.spines.right': False, 'svg.fonttype': 'path'})
BASE.mkdir(parents=True, exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), layout='constrained')
left = np.linspace(-3, 0, 120)
right = np.linspace(0, 3, 120)
axes[0].plot(left, 400+40*left+left**2, color='#2276b8', lw=2.6, label='触台前')
axes[0].plot(right, 400+10*right+right**2, color='#df792f', lw=2.6, label='触台后')
axes[0].scatter([0], [400], color='#c33340', s=65, zorder=4)
axes[0].invert_yaxis()
axes[0].set(title='位置：触台后，画面中的 y 仍在增加', xlabel='相对接触时刻（帧）', ylabel='图像 y 坐标（像素，向下增大）')
axes[0].legend(loc='lower left', frameon=False)
axes[1].plot(left, 40+2*left, color='#2276b8', lw=2.6)
axes[1].plot(right, 10+2*right, color='#df792f', lw=2.6)
axes[1].scatter([0,0],[40,10],color=['#2276b8','#df792f'],s=55,zorder=4)
axes[1].annotate('',xy=(0,10),xytext=(0,40),arrowprops={'arrowstyle':'->','color':'#c33340','lw':2})
axes[1].text(.25,26,'速度从 40 降到 10\n突变量 Δv_y = -30',color='#a32736',va='center')
axes[1].set(title='速度：接触时出现明显的向上冲量',xlabel='相对接触时刻（帧）',ylabel='图像纵向速度（像素/帧）',ylim=(0,48))
for ax in axes:
    ax.axvline(0,ls='--',lw=1,color='#7d8993',alpha=.6)
    ax.grid(alpha=.18)
fig.suptitle('为什么不能只寻找 y 的局部最大值？',fontsize=16,fontweight='bold')
fig.text(.5,-.015,'教学示例：分段二次曲线；非真实视频测量，也不代表三维重力。',ha='center',fontsize=10,color='#53616c')
fig.savefig(BASE/'contact_impulse.png',dpi=180,bbox_inches='tight',facecolor='white')
fig.savefig(BASE/'contact_impulse.svg',bbox_inches='tight',facecolor='white')
plt.close(fig)
print(BASE/'contact_impulse.png')
