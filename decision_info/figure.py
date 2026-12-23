"""Regenerate the held-out comparisons from the archived estimates."""
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from .study import read,OUT

def chart():
    ink='#183148'
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'text.color':ink,
        'xtick.color':ink,'ytick.color':ink,'axes.titlecolor':ink})
    fig,axes=plt.subplots(1,3,figsize=(13.8,4.9))
    fig.subplots_adjust(left=.139,right=.948,bottom=.22,top=.70,wspace=.29)
    fig.text(.043,.88,'常规与突发负载下，四组预测器的闭环流动时间都长于 EFT',weight='bold',size=19)
    fig.text(.043,.791,'独立测试   /   每批 16 单   /   离线 48 对场景，闭环 64 对场景   /   两档负载等权',size=12)
    metrics={r['method']:r for r in read('offline_summary') if r['load']=='macro'}
    delta={r['method']:r for r in read('paired') if r['load']=='macro' and r['metric']=='flow_diff'}
    for i,ax in enumerate(axes):
        ax.set_ylim(-.55,3.55)
        ax.set_yticks([3,2,1,0],['G1   任务','G2   任务＋竞争','G3   任务＋进度与释放','G4   全部'] if not i else ['']*4)
        ax.set_title(['收益 MAE  (tick)  ↓','候选排序准确率  (%)  ↑','闭环流动时间差  (tick)  ↓'][i],pad=10,weight='bold')
        ax.set_xlim([(.419,.444),(59,70),(-.12,.89)][i])
        ax.tick_params(length=0,pad=5)
        ax.grid(axis='x',color='#dae3eb',zorder=0)
        for s in ax.spines.values():
            s.set_visible(False)
        if i==2:
            ax.axvline(0,ls='--',color=ink,lw=1)
        for j,m in enumerate(['G1','G2','G3','G4']):
            y=3-j
            color=['#637b91','#126b86','#637b91','#b64826'][j]
            if i==2:
                lo,x,hi=[float(delta[m][k]) for k in ('lo','value','hi')]
                ax.errorbar(x,y,xerr=[[x-lo],[hi-x]],fmt='o',capsize=4,lw=2,color=color)
                ax.text(x,y+.21,f'+{x:.3f}',ha='center',color=color)
            else:
                x=float(metrics[m]['mae']) if i==0 else float(metrics[m]['rank'])*100
                ax.scatter(x,y,s=70,color=color,zorder=4)
                ax.annotate(f'{x:.4f}' if not i else f'{x:.2f}',(x,y),xytext=(9,0),
                            va='center',textcoords='offset points',color=color)
    fig.text(.043,.046,'右图为各组减去 FCFS＋EFT 的平均流动时间。横线为按场景编号配对重抽的 95% 区间，零线右侧表示耗时更长。')
    fig.savefig(OUT/'results.png',dpi=165)
    plt.close(fig)

if __name__=='__main__':
    chart()
