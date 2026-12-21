"""Produce a static diagnostic figure from aggregated, frozen records."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from .data import read,OUT,CFG


def draw():
    mpl.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10,
        'axes.unicode_minus':False,'text.color':'#19324a','xtick.color':'#35526c',
        'ytick.color':'#35526c','axes.labelcolor':'#35526c'})
    fig,axs=plt.subplots(2,2,figsize=(12.4,8.2))
    fig.subplots_adjust(top=.82,bottom=.115,left=.078,right=.97,wspace=.34,hspace=.54)
    fig.text(.045,.927,'JSO-PPO 的综合成本低于 HEFT，但节点选择退化为固定卸载',weight='bold',size=18)
    fig.text(.045,.877,'公开 DAG 近似复现   /   3 个训练种子   /   700 张独立测试图   /   应用时延和能耗各占一半，成本越低越好',color='#465f71',size=11)
    colors=['#185d9b','#008170','#b34d24']
    val=read('validation_summary.csv')
    for ax in axs.flat:
        ax.grid(axis='y',lw=.7,color='#e0e7eb')
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    for ax,mode,title in zip(axs[0],['sample','greedy'],['采样策略的验证成本','贪心策略的验证成本']):
        for s,col in zip(CFG['seeds'],colors):
            data=[r for r in val if r['mode']==mode and r['phase']=='expanded' and int(r['seed'])==s]
            ax.plot([int(r['update']) for r in data],[float(r['cost']) for r in data],
                    color=col,label=str(s),lw=2,marker='o',ms=4)
        ax.set_title(title,loc='left',weight='bold',pad=10)
        ax.set_xticks([0,16,30,44,58])
        ax.set_xlabel('PPO 更新轮次')
    axs[0,0].legend(frameon=False,ncol=3,loc='upper right',fontsize=9)
    axs[0,0].set_ylim(.585,.75)
    axs[0,1].set_ylim(.50,1.04)
    axs[0,1].text(24,.805,'第 16 轮后，三条曲线几乎重合',fontsize=10)
    axs[0,1].text(24,.72,'末轮均约 0.546',fontsize=10)
    a,b=axs[1]
    s=read('summary.csv')
    for m,l,c,ls in [('HEFT','HEFT',colors[2],'-'),('JJ','JSO-PPO',colors[0],'-'),('Remote','Remote',colors[1],'--')]:
        data=[r for r in s if r['method']==m and r['n']!='0']
        a.plot([int(r['n']) for r in data],[float(r['cost']) for r in data],color=c,
               ls=ls,marker='o' if m=='JJ' else None,lw=2,label=l)
    a.set_title('测试成本 · JSO-PPO 与 Remote 几乎重合',loc='left',weight='bold',pad=10)
    a.legend(ncol=3,fontsize=9,frameon=False,loc='upper right')
    a.set_xlabel('每图任务数')
    a.set_ylim(.48,.76)
    a.set_xticks(CFG['sizes'])
    b.set_title('相对双头策略的成本差 · 正值表示更差',loc='left',weight='bold',pad=10)
    d={r['method']:float(r['cost']) for r in s if r['n']=='0'}
    b.axvline(0,color='#617e91',lw=1)
    for i,(m,label) in enumerate([('HJ','HEFT 排序＋学习节点'),('JR','学习排序＋固定卸载'),
                                  ('JH','学习排序＋HEFT 节点'),('HEFT','完整 HEFT')]):
        x=d[m]-d['JJ']
        b.barh(i,x,height=.44,color=colors[1] if x<0 else colors[2])
        b.scatter([x],[i],color=colors[0],s=17)
        b.text(max(x,0)+.004,i,f'{x:+.4f}' if x else '0.0000',va='center',fontsize=10)
    b.set_yticks(range(4),['HEFT 排序＋学习节点','学习排序＋固定卸载','学习排序＋HEFT 节点','完整 HEFT'],fontsize=9)
    b.set_xlim(-.02,.172)
    b.set_ylim(-.6,3.6)
    fig.text(.045,.027,'验证曲线使用同一批 168 张图。测试时 46,800 次可选位置的决策全部选择远端，强制本地任务不计入该分母。',color='#465f71')
    fig.savefig(OUT/'mechanism.png',dpi=125)
    plt.close(fig)


if __name__=='__main__':
    draw()
