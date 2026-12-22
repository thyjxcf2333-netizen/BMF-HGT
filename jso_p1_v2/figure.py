"""V2 figures from archived tables only."""
import csv
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(os.environ.get('V2_OUT',Path(__file__).parent/'records'))


def read(name):
    with (OUT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


ink='#152f47'
gray='#6b7688'
green='#007b68'
amber='#be641d'
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'text.color':ink,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.edgecolor':'#c5d3df','axes.unicode_minus':False,'xtick.color':ink,'ytick.color':ink,
    'xtick.major.size':0,'ytick.major.size':0})
fig,axs=plt.subplots(2,2,figsize=(13.2,8.8))
fig.subplots_adjust(left=.075,right=.94,top=.815,bottom=.105,hspace=.52,wspace=.32)
fig.text(.052,.935,'配对完整回报改善了贪心决策，采样收益仍很小',weight='bold',size=20)
curves=read('curves')
for panel,title in zip(axs.flat,['贪心验证  ·  平均订单流动时间（tick）','四流采样验证  ·  平均订单流动时间（tick）',
                                  '贪心验证  ·  固定节点优先序符合率（%）','新测试集  ·  V2-B 减各对照的流动时间（tick）']):
    panel.set_title(title,loc='left',size=12,pad=12,color=ink,weight='bold')
    panel.grid(axis='y',color='#e1ebee')
    panel.set_axisbelow(True)
for panel,mode,key in [(axs[0,0],'greedy','flow'),(axs[0,1],'sample','flow'),(axs[1,0],'greedy','match')]:
    for m,label,c,mark,ls in [('C','V1-C  联合优势',gray,'o','--'),('A','V2-A  配对 GAE',amber,'s',':'),
                             ('B','V2-B  配对完整回报',green,'D','-')]:
        rows=[r for r in curves if r['method']==m and r['decision']==mode]
        panel.plot([int(r['update']) for r in rows],[float(r[key])*(100 if key=='match' else 1) for r in rows],
                   marker=mark,color=c,linestyle=ls,markerfacecolor='white',lw=2,markeredgewidth=1.4,label=label)
    panel.set_xticks([0,4,8,12,16])
    panel.set_xlabel('更新轮次',labelpad=4)
axs[1,0].axhline(98,ls='--',color='#a35858',lw=1)
axs[1,0].text(.25,96.1,'验收要求低于 98%',color='#a35858',size=9)
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='center left',bbox_to_anchor=(.046,.89),ncol=3,frameon=False)
ax=axs[1,1]
ax.grid(False)
ax.grid(axis='x',color='#e1ebee')
ax.axvline(0,color=ink,lw=1)
labels={'C':'V1-C','A':'V2-A','ppo':'普通 PPO','eft':'V1-C + EFT','fcfs':'FCFS','heft':'动态 HEFT'}
for i,m in enumerate(labels):
    row=next(r for r in read('contrasts') if r['decision']=='greedy' and r['left']=='B' and r['right']==m)
    d,lo,hi=[float(row[k]) for k in ['diff','low','high']]
    c=green if d<0 else amber
    ax.errorbar(d,i,xerr=[[d-lo],[hi-d]],fmt='o',capsize=4,color=c,lw=2)
    ax.text(1.02,i,f'{d:+.3f}',transform=ax.get_yaxis_transform(),color=c,va='center',fontsize=10)
ax.set_ylim(5.5,-.5)
ax.set_yticks(range(6),labels.values())
ax.set_xlabel('负值代表 V2-B 更快完成订单',labelpad=4)
fig.text(.052,.026,'种子 44401   /   验证 16 个场景，测试 32 个新场景。右下图为第 16 轮贪心结果和 95% 配对区间。不同图的纵轴范围不同，部分曲线重合。',size=10)
fig.savefig(OUT/'results.png',dpi=165)
