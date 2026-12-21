"""Recreate the pilot figure with system Matplotlib."""
import csv
import os
from statistics import mean
os.environ.setdefault('MPLCONFIGDIR','/tmp/jso-pilot-mpl')
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from .common import OUT

mpl.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.spines.bottom':False,'text.color':'#183447','xtick.color':'#425868',
    'ytick.color':'#425868','axes.unicode_minus':False,'axes.titleweight':'bold'})


def rows(path):
    with (OUT/path).open() as f:
        return list(csv.DictReader(f))


def plot():
    fig,axes=plt.subplots(1,3,figsize=(14,5.2),gridspec_kw={'width_ratios':[1,1,1.15]})
    fig.subplots_adjust(left=.065,right=.974,top=.73,bottom=.21,wspace=.33)
    fig.text(.045,.903,'JSO-PPO   /   小规模验收',size=19,weight='bold')
    fig.text(.045,.828,'单用户、单服务器  ·  每种规模训练 64 回合  ·  单训练种子 44401  ·  验证集与测试集分离',color='#46647A',size=11)
    for ax in axes:
        ax.grid(axis='y',color='#dee6ed')
        ax.tick_params(length=0)
        ax.set_axisbelow(True)
    a,b,c=axes
    for n,color in [(10,'#1266a3'),(15,'#b95129')]:
        curve=[float(r['reward']) for r in rows(f'pilot/curve_{n}.csv')]
        a.plot(range(1,65),curve,color=color,alpha=.20,lw=1)
        a.plot(range(8,65),[mean(curve[i-8:i]) for i in range(8,65)],color=color,lw=2,label=f'{n} 任务')
        valid=rows(f'pilot/validation_{n}.csv')
        b.plot(range(5),[mean(float(r['cost']) for r in valid if r['ready']=='completed'
                             and int(r['update'])==i) for i in range(5)],color=color,marker='o',lw=2)
    a.legend(loc='lower right',frameon=False,ncol=2,fontsize=9)
    a.set(title='训练累计奖励 ↑',xlabel='回合',xticks=[1,16,32,48,64])
    b.set(title='验证集平均综合成本 ↓',xlabel='更新次数（0 为训练前）',xticks=range(5),ylim=(.23,.275))
    test=rows('review/summary.csv')
    labels=['10 · 本地','10 · PPO','15 · 本地','15 · PPO']
    for j,(key,color,label) in enumerate([('table4_ms','#91a5b4','论文表 4'),('latency_ms','#00786a','本轮试验')]):
        vals=[float(r[key]) for r in test if r['method'] in ('Local','JSO-PPO')]
        bars=c.bar([x+j*.36-.18 for x in range(4)],vals,.34,color=color,label=label)
        c.bar_label(bars,fmt='%.0f',padding=3,fontsize=8)
    c.set(title='测试集时延与表 4（毫秒）',xticks=range(4),xticklabels=labels,ylim=(0,8000))
    c.tick_params(axis='x',labelsize=9)
    c.legend(frameon=False,loc='upper left',fontsize=9)
    fig.text(.045,.058,'左图淡线为逐回合观测，实线为最近 8 回合均值。中图每点 5 个固定验证图。右图每种规模使用 10 个新测试图，PPO 指双头 JSO-PPO。',fontsize=10,color='#46647A')
    fig.savefig(OUT/'review/pilot.png',dpi=140)
    plt.close(fig)


if __name__=='__main__':
    plot()
