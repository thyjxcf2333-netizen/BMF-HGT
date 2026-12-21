"""Plot numerical diagnostics; all axes use the paper's printed units."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from .common import OUT,read

blue='#225991'
orange='#B04322'
ink='#15334A'
gray='#486173'
teal='#007668'


def draw():
    mpl.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10,'text.color':ink,
        'xtick.color':gray,'ytick.color':gray,'axes.unicode_minus':False})
    data=read(OUT/'necessary.csv')
    xs=[int(r['n']) for r in data]
    fig,(a,b)=plt.subplots(1,2,figsize=(12.4,5.45))
    fig.subplots_adjust(top=.72,bottom=.22,left=.074,right=.966,wspace=.22)
    fig.text(.045,.90,'七个规模的 Remote 时延和能耗均超出候选模型的可行范围',size=17,weight='bold')
    fig.text(.045,.82,'单用户、单服务器、全部远端执行   /   每个规模 100 张公开图   /   纵轴为论文值与条件界限之间的差额',color=gray)
    for ax,values,head,unit,fmt,col in (
        (a,[float(r['ready_gap_ms']) for r in data],'时延下限高于表 4','ms','.1f',blue),
        (b,[float(r['fig4_remote_j'])-float(r['energy_upper_j']) for r in data],
           '图 4 能耗估读值高于能耗上限','J','.2f',orange)):
        ax.grid(axis='y',lw=.7,color='#dde4ea')
        ax.set_axisbelow(True)
        ax.bar(xs,values,width=3.1,color=col)
        ax.set_xticks(xs)
        ax.set_ylim(0,max(values)*1.22)
        ax.set_title(f'{head}  ({unit})',loc='left',color=ink,pad=9,fontsize=12,weight='bold')
        for x,y in zip(xs,values):
            ax.text(x,y+max(values)*.025,format(y,fmt),ha='center',va='bottom',color=col,weight='bold')
        ax.set_xlabel('每图任务数',color=gray)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.045,.06,'左图要求前驱完成后串行上传。右图允许提前上传和任意输入量，仍要求串行上行、仅回传出口结果，沿用表 2 收发功率。',size=9.5,color=gray)
    fig.savefig(OUT/'bounds.png',dpi=120)
    plt.close(fig)


if __name__=='__main__':
    draw()
