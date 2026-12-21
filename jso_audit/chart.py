"""Plot derived diagnostics, not a reproduction of a paper figure."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/jso-audit-mpl')
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from .shared import OUT,read

INK='#142e44'
BLUE='#21599a'
TEAL='#007767'
RED='#ba502e'
GREY='#526579'


def chart():
    mpl.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10,
        'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
        'axes.spines.bottom':False,'text.color':INK,'xtick.color':GREY,'ytick.color':GREY,
        'axes.unicode_minus':False})
    fig,(a,b)=plt.subplots(1,2,figsize=(12.6,5.6))
    fig.subplots_adjust(left=.079,right=.969,bottom=.215,top=.719,wspace=.24)
    fig.text(.048,.91,'Local 七行可逐项复算，Remote 仍受上传时序影响',size=19,weight='bold')
    fig.text(.048,.833,'JSO-PPO  参数审查     /     文献 [22] 的 700 张公开测试图，每个规模 100 张。纵轴按表 4 标注，以 ms 对比数值。',color=GREY,size=10.5)
    one=read(OUT/'local.csv')
    two=[r for r in read(OUT/'remote.csv') if r['order']=='id' and r['cores']=='4']
    x=[int(r['n']) for r in one]
    for ax,title in [(a,'全本地应用时延'),(b,'全部远端时延减去表 4 的值')]:
        ax.set_xticks(x)
        ax.set_xlabel('每图任务数',color=GREY)
        ax.set_title(title,fontsize=12,loc='left',weight='bold',pad=10)
        ax.grid(axis='y',lw=.7,color='#dde4ea')
        ax.tick_params(length=0)
        ax.set_axisbelow(True)
    a.plot(x,[float(r['local_floor_ms']) for r in one],ls='--',lw=2,color=RED,label='表 2 单核理论下限')
    a.plot(x,[float(r['reconstruct']) for r in one],lw=2,color=TEAL,label='公开图 size 换算')
    a.scatter(x,[float(r['table_ms']) for r in one],s=62,marker='o',facecolors='none',
              edgecolors=BLUE,linewidths=1.7,zorder=3,label='表 4 Local')
    a.set_ylim(0,3650)
    a.legend(frameon=False,loc='upper left',fontsize=9)
    a.text(.95,.08,'最大绝对误差 < 0.005 ms',ha='right',transform=a.transAxes,color=TEAL,weight='bold')
    b.axhline(0,lw=1.2,color=INK)
    for name,c,label in [('early',BLUE,'允许提前串行上传'),('ready',RED,'等待前驱完成后上传')]:
        vals=[float(r['delta']) for r in two if r['release']==name]
        b.plot(x,vals,color=c,marker='o',ms=5,lw=2,label=label)
        for i,v in zip(x,vals):
            b.text(i,v+(14 if v>0 else -18),f'{v:+.1f}',color=c,fontsize=9,ha='center',va='center')
    b.set_ylim(-178,259)
    b.set_xlim(8,42)
    b.legend(frameon=False,loc='upper left',fontsize=9,ncol=2)
    fig.text(.048,.05,'两种远端方案固定任务顺序，采用同一台 4 核服务器、串行上行与出口回传。左图重合只验证汇总数值，不能唯一确定原始单位。',size=10,color=GREY)
    fig.savefig(OUT/'audit.png',dpi=135)
    plt.close(fig)


if __name__=='__main__':
    chart()
