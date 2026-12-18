"""Static scientific figure for the diagnostic report. Run with system Python."""
from pathlib import Path
import csv
import os
from src.hgt_ppo.figures import plt, txt, rule, font, INK, SUB, GRID, MAIN, Line2D

ROOT=Path(__file__).resolve().parents[2]
DATA=Path(os.environ.get('PPO_DIAG_OUT',ROOT/'reports/ppo_diagnosis'))


def series(path,mode,metric,sample=0):
    with (DATA/path).open() as f:
        rows=[r for r in csv.DictReader(f) if r['mode']==mode and int(r.get('sampled',0))==sample]
    assert [int(r['k']) for r in rows]==list(range(9))
    return [float(r[metric]) for r in rows]


def main():
    f=plt.figure(figsize=(12.8,7.6),facecolor='white')
    txt(f,.05,.94,'P1    /    HGT-PPO     ·     策略更新诊断',11,MAIN,True)
    txt(f,.05,.864,'价值预测误差下降，贪心决策下的订单流动时间却增加了',21,INK,True)
    txt(f,.05,.803,'16 个独立验证实例，每例 16 单。第 0 轮为相同初始化，每轮用 128 次交互更新。',11,SUB)
    colors=[MAIN,'#B36616']
    for i,label in enumerate(['联合训练','冻结编码器']):
        x=.062+i*.20
        f.add_artist(Line2D([x-.01,x+.01],[.735,.735],color=colors[i],ls=['-','--'][i],
                            marker=['o','s'][i],markevery=[0],lw=2,transform=f.transFigure))
        txt(f,x+.021,.735,label,11,colors[i],True)
    specs=[('flow','贪心策略的平均订单流动时间（刻，越低越好）'),
           ('rmse','采样轨迹的剩余回报预测误差（RMSE，刻）'),
           ('flip0','相对初始化的首选动作切换比例（%）'),
           ('remote','选择边缘节点作为首选的比例（%）')]
    for i,(key,title) in enumerate(specs):
        x=.084+(i%2)*.47
        y=.452-(i//2)*.316
        txt(f,x-.034,y+.212,title,11.5,INK,True)
        ax=f.add_axes([x,y,.37,.185])
        for j,mode in enumerate(('joint','frozen')):
            ys=series('performance.csv' if i<2 else 'common_states.csv',mode,key,int(i==1))
            if i>1:
                ys=[v*100 for v in ys]
                ax.set_ylim(-4,81)
            ax.plot(range(9),ys,lw=1.9,ls=['-','--'][j],marker=['o','s'][j],ms=5,color=colors[j])
            ax.text(8.21,ys[-1],f'{ys[-1]:.2f}' if i<2 else f'{ys[-1]:.1f}%',
                    color=colors[j],fontsize=10,va='center',weight='bold')
        ax.set_xlim(-.2,8.12)
        ax.set_xticks(range(9))
        ax.set_xlabel('PPO 更新轮次',fontproperties=font(),fontsize=9,color=SUB,labelpad=2)
        ax.tick_params(length=0,pad=5,labelsize=9)
        ax.grid(axis='y',color=GRID,lw=.8)
        if i==1:
            ax.set_ylim(0,24)
    rule(f,.068)
    txt(f,.05,.033,'下排固定在初始贪心轨迹的 650 个多动作状态上。每例采样一次，训练种子 44401。',10,SUB)
    f.savefig(DATA/'diagnosis.png',dpi=200)
    plt.close(f)


if __name__=='__main__':
    main()
