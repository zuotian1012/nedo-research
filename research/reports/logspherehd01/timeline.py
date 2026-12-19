"""Use the same trial numbers on both sides of the full-duration comparison."""
from pathlib import Path
import os
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd
import numpy as np
import sys

HERE=Path(__file__).resolve().parent
SRC,EXT=map(Path,sys.argv[1:3])
OUT=Path(sys.argv[3]) if len(sys.argv)>3 else HERE
OUT.mkdir(exist_ok=True,parents=True)
labels=["NeDO 原版","IPC log barrier"]
colors=["#1563AD","#C75220"]
ink="#142F45"
plt.rcParams.update({"font.family":os.getenv("CJK_FONT", "Microsoft YaHei"),"axes.unicode_minus":False})
fig,axes=plt.subplots(1,2,figsize=(14.2,5.8),sharey=True)
fig.subplots_adjust(left=.082,right=.971,wspace=.1,bottom=.21,top=.695)
fig.text(.048,.9,"五层布落球   /   接触后的每顶点力残差",size=20,weight="bold",color=ink)
fig.text(.048,.814,"仅比较同轮均完成的轨迹，低分辨率 3 对，高分辨率 5 对。曲线为步末中位数，色带为四分位区间。",size=12,color="#526B7B")
rows=[]
for j,(n,ax,folders) in enumerate([(51,axes[0],[SRC/"low"]),(101,axes[1],[SRC,EXT])]):
    paired=[]
    for base in folders:
        for it in (1,2,3):
            values=[pd.read_csv(base/law/f"steps_{it}.csv") for law in ("native","log")]
            if min(map(len,values))==150:
                paired.append(np.array([a.grad_N.to_numpy()[41:] for a in values])*1000/np.sqrt(5*n*n))
    assert len(paired)==[3,5][j]
    a=np.array(paired)
    ax.set_title(f"单层 {n} × {n}     /     {5*n*n:,} 个顶点",loc="left",size=13,weight="bold",pad=12,color=ink)
    ax.set_yscale("log")
    ax.set_ylim(.028,1800)
    ax.set_yticks([.1,1,10,100,1000])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda t,k:f"{t:g}"))
    ax.set_xlim(42,150)
    ax.set_xticks([42,60,75,90,105,120,135,150])
    ax.set_xlabel("物理步",color=ink)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y",color="#DCE4EA")
    ax.tick_params(which="both",length=0,labelcolor=ink)
    ax.axvspan(90,92,color="#ABBFC7",alpha=.4)
    ax.text(93.5,780,"初次触地",color="#526B7B",size=10)
    for b in range(2):
        x=np.arange(42,151)
        q1,m,q3=np.quantile(a[:,b,:],[.25,.5,.75],axis=0)
        ax.fill_between(x,q1,q3,color=colors[b],alpha=.135,linewidth=0)
        ax.plot(x,m,lw=1.9,ls=["-","--"][b],color=colors[b],label=labels[b])
        for step,q,mid,u in zip(x,q1,m,q3):
            rows.append(dict(resolution=n,law=["native","log"][b],pairs=len(a),step=step,
                             p25_mN=q,median_mN=mid,p75_mN=u))
axes[0].set_ylabel("每顶点 RMS   (mN，对数刻度)",color=ink,size=11)
fig.legend(*axes[0].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.98,.974),ncol=2,frameon=False,fontsize=12)
fig.text(.048,.045,"第 42 步开始接触球。阴影竖带覆盖首次触地的第 90–92 步。高分辨率第 3 轮势垒在第 48 步中断，本图排除该轮的两条轨迹。",size=10.8,color="#526B7B")
fig.savefig(OUT/"timeline.png",dpi=115)
pd.DataFrame(rows).to_csv(OUT/"timeline.csv",index=False)
