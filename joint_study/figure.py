"""Plot paired intervals from saved tables only."""
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from .common import OUT,read


def main():
    data={(r['load'],r['metric']):[float(r[k]) for k in ('lo','value','hi')] for r in read('intervals.csv')}
    ink='#1b334b'
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'text.color':ink,
                       'xtick.color':ink,'ytick.color':ink,'axes.titlecolor':ink})
    fig,axes=plt.subplots(1,2,figsize=(13,5.1))
    fig.subplots_adjust(left=.10,right=.968,bottom=.23,top=.71,wspace=.40)
    fig.text(.035,.89,'联合前瞻优于原规则，相对两种单项优化的降幅未达 1% 门槛',size=18,weight='bold')
    fig.text(.035,.79,'16 单常规与突发负载     /     单次干预与闭环使用两套独立场景     /     横线为配对 95% 区间',size=12)
    for i,ax in enumerate(axes):
        if i:
            labels=['原规则 R','仅任务 T','仅节点 N','单项并集 U']
            points=[data['macro','saving_pct_vs_'+m] for m in 'RTNU']
            scale,limit,lo,hi=1,1,-.34,2.41
        else:
            labels=['常规','突发','两档平均']
            points=[data[l,'lift'] for l in ('reference','burst','macro')]
            scale,limit,lo,hi=100,5,-14,46
        ax.set_title(['识别精度相对分层随机参照的提高（百分点）','联合组相对各参照的流动时间降幅（%）'][i],pad=15,weight='bold')
        ax.axvline(0,color='#8c9cab',lw=1)
        ax.axvline(limit,color='#b16b29',lw=1.6,ls='--')
        ax.set(xlim=(lo,hi),ylim=(-.5,len(labels)-.4))
        ax.set_yticks(list(reversed(range(len(labels)))),labels)
        ax.tick_params(length=0,pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for j,(a,b,c) in enumerate(points):
            y=len(labels)-1-j
            color='#007966' if a*scale>limit else '#4c6380'
            ax.errorbar(b*scale,y,xerr=[[(b-a)*scale],[(c-b)*scale]],color=color,fmt='o',capsize=4,lw=2,ms=7)
            ax.text(b*scale,y+.19,f'{b*scale:+.2f}',ha='center',color=color)
    fig.text(.035,.055,'虚线为预登记的主比较门槛。左图按两档平均验收，右图要求对 R、T、N 的区间下界均超过 1%。U 仅作补充对照。',size=11)
    fig.savefig(OUT/'results.png',dpi=170)
    plt.close(fig)

if __name__=='__main__':
    main()
