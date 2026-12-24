"""Read saved intervals; no new simulation."""
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from .common import read,OUT


def main():
    a={r['group']:r for r in read('intervals.csv') if r['metric']=='net_alert'}
    b={(r['group'],r['left'],r['right']):r for r in read('paired.csv') if r['metric']=='pct'}
    rows=[[(k,a[g]) for k,g in [('目标工况','target'),('非目标工况','other'),('两者之差','target_minus_other')]],
          [(k,b[g,'S',m]) for k,g,m in [('全体 vs 原规则','all','R'),('集中场景 vs 原规则','dense','R'),
                                        ('全体 vs 全量','all','J'),('集中场景 vs 全量','dense','J')]]]
    ink='#172f48'
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'text.color':ink,
                        'xtick.color':ink,'ytick.color':ink,'axes.titlecolor':ink})
    fig,axes=plt.subplots(1,2,figsize=(13,4.9))
    fig.subplots_adjust(left=.12,right=.96,bottom=.23,top=.70,wspace=.56)
    fig.text(.038,.88,'选择性前瞻改善了原规则，但未证实目标工况的单次收益更高',size=18,weight='bold')
    fig.text(.038,.79,'16 单场景   /   64 个编号配对两档到达   /   横线为按编号重抽的 95% 区间',size=12)
    for i,ax in enumerate(axes):
        ax.set_title(['同状态报警收益（tick / 次）','选择性组闭环平均流动时间降幅（%）'][i],pad=13,weight='bold')
        ax.axvline(0,color='#8493a4',lw=1,ls='--')
        ax.set(xlim=[(-.16,.36),(-2.1,2.25)][i],ylim=(-.55,len(rows[i])-.34))
        ax.set_yticks(list(reversed(range(len(rows[i])))),[k for k,_ in rows[i]])
        ax.tick_params(length=0,pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for j,(_,r) in enumerate(rows[i]):
            y=len(rows[i])-j-1
            lo,x,hi=(float(r[k]) for k in ('lo','value','hi'))
            col='#007565' if lo>0 else '#ab4327' if hi<0 else '#586f8d'
            ax.errorbar(x,y,xerr=[[x-lo],[hi-x]],fmt='o',color=col,lw=2,capsize=4)
            ax.text(x,y+.17,f'{x:+.3f}',ha='center',color=col)
    fig.text(.038,.048,'左图比较同一状态下联合动作与单项候选并集。右图比较实际闭环，正值代表选择性组用时更短。')
    fig.savefig(OUT/'results.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':
    main()
