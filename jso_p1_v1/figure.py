"""Render the frozen diagnostic figures without importing the training runtime."""
import csv
import os
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import FormatStrFormatter

OUT = Path(os.environ.get('P1V1_OUT', Path(__file__).parent/'records'))
COL = {'V0':'#626b82', 'A':'#ca7326', 'B':'#4876c4', 'C':'#008477'}
LABEL = ['V0  原始', 'A  仅任务头', 'B  仅节点头', 'C  双头']
INK = '#162e47'
plt.rcParams.update({'font.family':'Noto Sans CJK JP', 'font.size':11, 'text.color':INK,
                     'axes.spines.top':False, 'axes.spines.right':False, 'axes.spines.left':False,
                     'axes.edgecolor':'#d3dee8','ytick.color':'#455c74','xtick.color':'#455c74',
                     'axes.unicode_minus':False, 'ytick.major.size':0, 'xtick.major.size':0})


def read(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def panel(ax,title):
    ax.set_title(title,loc='left',color=INK,pad=13,fontsize=13,weight='bold')
    ax.grid(axis='y',color='#e5ebf0')
    ax.set_axisbelow(True)


def training():
    fig, axes = plt.subplots(2,2,figsize=(13,8.4))
    fig.subplots_adjust(left=.075,right=.96,top=.81,bottom=.12,wspace=.22,hspace=.47)
    fig.text(.055,.93,'训练与验证  /  贪心决策改善，采样表现未同步改善',size=20,weight='bold')
    val = read('curves.csv')
    updates = [0,4,8,12,16]
    for ax,title in zip(axes.flat,['训练批次均值  ·  tick / 单','贪心验证  ·  tick / 单',
                                  '采样验证  ·  tick / 单','贪心验证中最佳固定节点顺序的符合率  ·  %']):
        panel(ax,title)
        ax.set_xticks(updates)
        ax.set_xlim(-.4,16.4)
    series=[]
    for i,(m,c) in enumerate(COL.items()):
        data=read(f'44401_{m}_train.csv')
        for k in range(1,17):
            batch=[x for x in data if int(x['update'])==k]
            assert len(batch)==8
            series.append(dict(method=m,update=k,mean_flow=mean(float(x['flow']) for x in batch),
                               mean_reward=mean(float(x['reward']) for x in batch)))
        style=dict(color=c,marker=['o','s','^','D'][i],markersize=5,lw=2,markerfacecolor='white',
                   markeredgewidth=1.45,linestyle=['--','-.',':','-'][i])
        axes[0,0].plot(range(1,17),[x['mean_flow'] for x in series if x['method']==m],label=LABEL[i],**style)
        for ax,tag,key in [(axes[0,1],'greedy','mean_flow'),(axes[1,0],'sample','mean_flow'),
                           (axes[1,1],'greedy','match')]:
            y=[float(x[key])*(100 if key=='match' else 1) for x in val if x['method']==m and x['decision']==tag]
            ax.plot(updates,y,**style)
    axes[1,0].yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    axes[1,1].set_ylim(77,102)
    axes[1,1].axhline(98,lw=1,ls='--',color='#ac4850')
    axes[1,1].text(15.9,96.8,'验收要求低于 98%',ha='right',va='top',size=10,color='#ac4850')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='center left',bbox_to_anchor=(.05,.886),ncol=4,frameon=False)
    fig.text(.055,.038,'横轴为 PPO 更新轮次。每轮使用 8 张新训练场景，验证固定 16 张场景和采样随机流。各图纵轴范围不同，重合曲线可能互相遮挡。',size=10)
    with (OUT/'train_curve.csv').open('w') as fp:
        writer=csv.DictWriter(fp,fieldnames=series[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(series)
    fig.savefig(OUT/'training.png',dpi=165)
    plt.close(fig)


def effects():
    contrasts={(r['left'],r['right']):r for r in read('contrasts.csv')}
    items=[('A','V0','A − V0'),('B','V0','B − V0'),('C','V0','C − V0'),
           ('task','zero','任务主效应'),('node','zero','节点主效应'),('interaction','zero','双头交互'),
           ('v0_order021','V0','V0 换序 − V0'),('C','v0_order021','C − V0 换序')]
    fig,ax=plt.subplots(figsize=(11.6,6))
    fig.subplots_adjust(left=.17,right=.72,top=.76,bottom=.17)
    fig.text(.055,.905,'仅调换 V0 的边缘节点顺序，已复现双头模型的平均收益',weight='bold',size=19)
    fig.text(.055,.837,'32 个独立测试场景   /   同场景配对差，负值表示平均订单流动时间缩短   /   单训练种子 44401',size=11)
    ax.axvline(0,color='#8398aa',lw=1.2)
    ax.set_xlim(-.55,.3)
    ax.set_ylim(7.55,-.65)
    ax.set_yticks(range(8),labels=[t[2] for t in items])
    ax.set_xticks([-.5,-.4,-.3,-.2,-.1,0,.1,.2,.3])
    ax.grid(axis='x',color='#e5ebf0')
    for y in [2.5,5.5]:
        ax.axhline(y,color='#d9e3e9',lw=1)
    ax.text(1.035,1.025,'均值     [95% 配对区间]  ·  tick',transform=ax.transAxes,fontsize=10)
    for i,(a,b,label) in enumerate(items):
        r=contrasts[a,b]
        d,lo,hi=[float(r[key]) for key in ('delta','low','high')]
        color=COL['C'] if i in (2,6,7) else '#4e73a0'
        ax.errorbar(d,i,xerr=[[d-lo],[hi-d]],fmt='o',color=color,capsize=4,lw=2,ms=7)
        ax.text(1.035,i,f'{d:+.3f}    [{lo:+.3f}, {hi:+.3f}]',transform=ax.get_yaxis_transform(),
                color=color,va='center',family='DejaVu Sans Mono',size=10)
    fig.text(.055,.045,'换序保留本地优先，仅把较快边缘节点前移。区间由固定权重下的 5,000 次场景重抽样计算，不含训练种子变异。',size=10)
    fig.savefig(OUT/'effects.png',dpi=165)
    plt.close(fig)


if __name__=='__main__':
    training()
    effects()
