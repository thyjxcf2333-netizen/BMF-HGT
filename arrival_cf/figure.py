"""Paired error and recommendation differences. Rebuilt from archived interval estimates."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import OUT,read

def plot():
    data={(r['metric'],r['load']):r for r in read('paired') if r['scope']=='early' and
          r['left']=='C' and r['right']=='B'}
    ink='#17314b'
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'text.color':ink,
                        'xtick.color':ink,'ytick.color':ink,'axes.titlecolor':ink})
    fig,axes=plt.subplots(1,3,figsize=(13,4.65))
    fig.subplots_adjust(left=.085,right=.98,bottom=.25,top=.70,wspace=.21)
    fig.text(.035,.89,'历史情景改善整批预测，但三档负载的改派收益误差均未下降',size=19,weight='bold')
    fig.text(.035,.795,'历史情景 C 减去可见订单 B    /    每候选 4 次模拟    /    只统计仍有订单未到达的状态',size=12)
    specs=[('flow_mae','整批流动时间 MAE',1,[-2,-1,0],(-2.12,.59)),
           ('gain_mae','改派收益 MAE',1,[0,.05,.10,.15],(-.035,.17)),
           ('harm_rate','有害推荐占比',100,[-5,0,5,10,15],(-7,16))]
    for i,(key,title,scale,ticks,limits) in enumerate(specs):
        ax=axes[i]
        ax.set_title(title+('  (tick)' if scale==1 else '  (百分点)'),weight='bold',pad=12)
        ax.set(xlim=limits,ylim=(-.46,3.53),xticks=ticks)
        ax.axvspan(limits[0],0,color='#f1faf7')
        ax.axvline(0,color='#7892a4',ls='--',lw=1)
        ax.axhspan(-.46,.46,color='#dce5ed',alpha=.45)
        ax.set_yticks([3,2,1,0],['低负载','常规','突发','等权平均'] if not i else ['']*4)
        ax.tick_params(length=0,pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for y,load in enumerate(['macro','burst','reference','low']):
            r=data[key,load]
            x,lo,hi=[float(r[k])*scale for k in ('diff','lo','hi')]
            color='#00846c' if hi<0 else '#b84425' if lo>0 else '#496682'
            ax.errorbar(x,y,xerr=[[x-lo],[hi-x]],color=color,fmt='o',capsize=4,lw=2,ms=8 if not y else 6)
    fig.text(.035,.055,'点为配对差，线为按 32 个场景编号重抽的 95% 区间。三个指标均越低越好，零线左侧表示 C 改善。',size=11)
    fig.savefig(OUT/'results.png',dpi=170)
    plt.close(fig)

if __name__=='__main__':
    plot()
