import csv
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from .common import OUT


def read(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def draw():
    mpl.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10,
        'axes.unicode_minus':False,'text.color':'#132e41','xtick.color':'#385366',
        'ytick.color':'#385366','axes.labelcolor':'#385366'})
    fig,(a,b)=plt.subplots(1,2,figsize=(12.6,5.5))
    fig.subplots_adjust(left=.065,right=.95,top=.715,bottom=.233,wspace=.41)
    blue,red,gray,green='#245ca5','#b44b23','#647887','#007662'
    fig.text(.05,.903,'P1 原型的贪心策略有所改善，两个决策头仍表现出固定偏好',size=18,weight='bold')
    fig.text(.05,.824,'JSO-PPO-P1-V0    /    训练种子 44401    /    每场景 16 单    /    平均订单流动时间，单位为仿真 tick，越低越好',color=gray)
    for ax in (a,b):
        ax.tick_params(length=0)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_visible(False)
    for mode,label,c in [('greedy','贪心',blue),('sample','采样',red)]:
        pts=[x for x in read('curves.csv') if x['method']=='v0' and x['mode']==mode]
        a.plot([int(x['update']) for x in pts],[float(x['flow']) for x in pts],
               color=c,marker='o',ms=5,label=label,lw=2)
    a.set_title('验证集  ·  16 个场景',loc='left',weight='bold',pad=12)
    a.set_ylim(36.76,38.97)
    a.set_xticks([0,4,8,12,16])
    a.set_xlabel('更新轮次')
    a.legend(frameon=False,loc='upper right',ncol=2)
    a.grid(axis='y',color='#dce4ea')
    b.set_title('独立测试集  ·  32 个场景',loc='left',weight='bold',pad=12)
    data={r['method']:float(r['mean_flow']) for r in read('summary.csv')}
    methods=['fcfs','heft','VH','HV','v0','ppo','init']
    labels=['FCFS','动态 HEFT','V0 任务＋HEFT 节点','HEFT 任务＋V0 节点','V0 末轮','普通 PPO','V0 初始']
    for i,m in enumerate(methods):
        x=data[m]
        c=blue if m=='v0' else green if m in ('VH','HV') else gray
        b.hlines(i,35,x,color=c,alpha=.45,lw=2)
        b.scatter([x],[i],color=c,s=50)
        b.text(x+.11,i,f'{x:.2f}',va='center',color=c)
    b.set_yticks(range(7),labels)
    b.set_ylim(6.6,-.6)
    b.set_xlim(35,39.45)
    b.set_xticks(range(35,40))
    b.grid(axis='x',color='#dce4ea')
    fig.text(.05,.093,'测试时，990 次节点多选全部符合固定优先序。933 次任务多选将候选循环移位后，模型始终选原槽位，实际任务全部改变。',color=gray)
    fig.text(.05,.038,'冻结替换只用于定位问题。单训练种子结果不支持跨种子稳定性判断。',size=9,color=gray)
    fig.savefig(OUT/'flow.png',dpi=110)
    plt.close(fig)


if __name__=='__main__':
    draw()
