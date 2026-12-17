"""Make the two-panel static P3 validation figure from the audited CSVs."""
import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

LABELS = {
    "rule_k2":"规则 Top-2", "l0_k2":"L0 Top-2",
    "rule_k1":"规则直选", "l0_k1":"L0 直选",
    "ppo_init":"PPO 预训练", "ppo_scratch":"PPO 从零",
    "ddqn":"DDQN", "ddqn_extra":"DDQN 加更新", "dyna":"Dyna",
}
COLORS = dict(zip(LABELS, ["#475569","#007871","#475569","#007871",
                          "#2062AE","#834EAF","#B45309","#B32E62","#007871"]))
INK = "#192E45"
MUTED = "#51677A"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def plot(report, font):
    family = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams.update({"font.family":family,"font.size":11,"text.color":INK,
                         "axes.labelcolor":MUTED,"xtick.color":MUTED,"ytick.color":INK,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "axes.spines.left":False,"axes.spines.bottom":False})
    summary = {r["method"]:r for r in read(report/"summary.csv")}
    seeds = read(report/"by_seed.csv")
    progress = read(report/"rl_progress.csv")
    cases = summary["rule_k1"]["instances"]
    runs = {r["seeds"] for k,r in summary.items() if not k.startswith("rule")}
    if len(runs)!=1:
        raise ValueError("only compare completed, matched seed sets")
    fig,(left,right) = plt.subplots(1,2,figsize=(13.4,6.3))
    fig.subplots_adjust(left=.117,right=.958,bottom=.18,top=.74,wspace=.36)
    fig.text(.033,.91,"P3   |   合成验证集上的平均订单流动时间",size=20,weight="bold")
    fig.text(.034,.843,f"{cases} 个相同实例   /   每个学习方法 {runs.pop()} 个训练种子   /   单位为仿真时间刻，越低越好",color=MUTED,size=12)
    for ax, title, axis in [(left,"完整回合表现","x"),(right,"强化学习随交互量的变化","y")]:
        ax.set_title(title,loc="left",color=INK,size=14,weight="bold",pad=16)
        ax.grid(axis=axis,color="#E3E9EE",lw=.9)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=7)
    left.set_yticks(range(len(LABELS)),list(LABELS.values()))
    left.set_ylim(len(LABELS)-.45,-.55)
    left.axhspan(-.55,1.5,color="#ECF6F5",zorder=-1)
    for i,key in enumerate(LABELS):
        values = [float(r["mean_flow"]) for r in seeds if r["method"]==key]
        if len(values)>1:
            left.scatter(values,[i]*len(values),s=30,color=COLORS[key],alpha=.32)
        mu = float(summary[key]["mean_flow"])
        left.scatter(mu,i,marker="D",s=55,color=COLORS[key],zorder=4)
        left.text(1.02,i,f"{mu:.3f}",transform=left.get_yaxis_transform(),va="center",size=11)
    left.set_xlabel("菱形为均值，浅色圆点为单个种子",labelpad=14)
    xs = sorted({int(r["interactions"]) for r in progress})
    for key,marker in zip(list(LABELS)[4:],"os^Dv"):
        ys = [mean(float(r["flow"]) for r in progress
                   if r["method"]==key and int(r["interactions"])==x) for x in xs]
        right.plot(xs,ys,marker=marker,color=COLORS[key],label=LABELS[key],lw=2,ms=7)
    ref = float(summary["rule_k1"]["mean_flow"])
    right.axhline(ref,ls="--",lw=1.3,color=MUTED,label="规则直选")
    right.set_xticks(xs,[f"{x:,}" for x in xs])
    right.set_xlabel("每个种子的环境交互次数",labelpad=14)
    right.margins(x=.08,y=.12)
    lo,hi = right.get_ylim()
    right.set_ylim(lo,hi+.29*(hi-lo))
    right.legend(loc="upper center",ncol=3,frameon=False,fontsize=9.5,columnspacing=1,handlelength=1.7)
    fig.text(.034,.032,"浅色背景为带两候选前瞻的策略，其余为直接选择。强化学习按最后一次验证比较，预训练成本另计。",size=10,color=MUTED)
    fig.savefig(report/"validation.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("--font",default="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    args = p.parse_args()
    plot(args.report,args.font)
