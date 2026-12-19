"""Paired residual plots and per-step contact diagnostics."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, FixedLocator

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[2]/"build"/"logstress01"
mpl.rcParams.update({"font.family":os.getenv("CJK_FONT", "Microsoft YaHei"),"axes.unicode_minus":False,
                     "axes.facecolor":"white","figure.facecolor":"white","font.size":11,
                     "svg.fonttype":"path"})
c = ["#1262A3","#C64F20"]
ink,muted,grid = "#122D42","#546C7E","#DCE5EC"
arms = ("native","log")
curves = pd.read_csv(HERE/"curves.csv")
summary = pd.read_csv(HERE/"summary.csv")
P = pd.read_csv(HERE/"plates.csv")


def frame(title,note):
    fig=plt.figure(figsize=(14,8.6))
    fig.text(.055,.922,title,weight="bold",size=21,color=ink)
    fig.text(.056,.869,note,color=muted,size=12)
    handles=[Line2D([0],[0],color=color,lw=2.5,marker=m,markersize=6)
             for color,m in zip(c,["o","s"])]
    fig.legend(handles,["NeDO 原版","IPC log barrier"],loc="upper right",bbox_to_anchor=(.968,.971),
               frameon=False,ncol=2,fontsize=12,labelcolor=ink)
    return fig,fig.add_gridspec(2,3,left=.085,right=.963,top=.76,bottom=.125,hspace=.64,wspace=.30)


def base(ax,title):
    ax.set_title(title,loc="left",color=ink,pad=13,size=13,weight="bold")
    ax.set_axisbelow(True)
    ax.grid(axis="y",color=grid,lw=.9)
    ax.tick_params(colors=muted,length=0,pad=6,labelsize=10)
    for edge,sp in ax.spines.items():
        sp.set_color(grid)
        sp.set_visible(edge=="bottom")


def convergence(ax,name,title,region,ticks):
    base(ax,title)
    ax.set_yscale("log")
    ax.set_xlim(-.3,15.6)
    ax.set_xticks([0,3,6,9,12,15])
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(FixedLocator([]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,i:f"{v:g}"))
    for j,arm in enumerate(arms):
        g=curves[(curves.case==name)&(curves.region==region)&(curves.law==arm)]
        ax.plot(g.k,g.grad_N,color=c[j],lw=2.15,marker="os"[j],ms=4,markevery=3)
    ax.margins(y=.13)


def draw():
    fig,gs=frame("什么时候换成 log 势垒更有效？",
         "纵轴为绝对残差（N，对数刻度），横轴为网络更新次数。每条线取三轮对应样本的逐次中位数。")
    for i,(name,title,region,ticks) in enumerate([
        ("plate4_light","双板 0.4 mm    ·    0.5 m/s","first",[.01,.1,1,10,100]),
        ("plate4_heavy","双板 0.4 mm    ·    3 m/s","first",[.1,1,10,100]),
        ("plate10_heavy","双板 1 mm    ·    3 m/s","first",[.03,.1,1,10]),
        ("stack8","8 层堆叠    ·    90 步样本","common",[.05,.1,.5,1,5,10]),
        ("stack32","32 层堆叠    ·    90 步样本","common",[1,2,5,10,20]),
        ("wear","双层衣物    ·    450 步样本","common",[1,2,5,10,20,50,100,300])]):
        convergence(fig.add_subplot(gs[i//3,i%3]),name,title,region,ticks)
    fig.text(.055,.036,"上排只比较首个冲击步，初态相同。下排统计完整时段，两个方法各自推进。第 0 次为 DAT 处理后的预测。",color=muted)
    fig.savefig(OUT/"convergence.png",dpi=140)
    fig.savefig(OUT/"convergence.svg")
    plt.close(fig)
    fig,gs=frame("支撑力、间距与计算成本",
          "上排是 3 m/s 重载双板的首步。下排是多层布落地的全部 30 步，每个场景独立运行三轮。")
    for i,(col,title) in enumerate([
            ("net_N","双板净支撑力  (N)"),("min_gap_mm","双板最近间距  (mm)"),("final_N","双板步末绝对残差  (N)"),
            ("inter_min_mm","最小层间距  (mm)"),("stretch","最大主伸长比"),("ms_step","完整物理步耗时  (ms)")]):
        ax=fig.add_subplot(gs[i//3,i%3])
        base(ax,title)
        for j,arm in enumerate(arms):
            if i<3:
                vals=P[(P.speed==3)&(P.law==arm)].groupby("gap_mm")[col].median().sort_index().values
            else:
                vals=summary[summary.case.str.startswith("stack")&(summary.law==arm)][col].values
            pos=np.arange(3)+.18*(2*j-1)
            if i==4:
                ax.set_ylim(1,1.31)
            else:
                ax.set_ylim(0,max(ax.get_ylim()[1] if j else 0,vals.max()*1.25))
            bars=ax.bar(pos,vals,width=.325,color=c[j])
            for x,v in zip(pos,vals):
                fmt=".3f" if i in (1,3,4) or v<1 else ".1f"
                ax.annotate(format(v,fmt),(x,v),xytext=(0,4),textcoords="offset points",
                         ha="center",color=c[j],fontsize=9.2)
        ax.set_xticks(np.arange(3),["0.4 mm","1 mm","3 mm"] if i<3 else ["8 层","16 层","32 层"])
    fig.text(.055,.036,"双板净支撑力为下板减上板。最小层间距和最大主伸长比取全部样本的极值。用时取三轮每步均值的中位数，包含防护检查。",color=muted)
    fig.savefig(OUT/"support.png",dpi=140)
    plt.close(fig)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    draw()
