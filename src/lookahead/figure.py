"""Static scientific plot for the local Markdown report (system Matplotlib)."""
import csv
import os
from pathlib import Path
from src.hgt_ppo.figures import plt,txt,rule,INK,SUB,GRID,MAIN,POS,NEG,ROOT

OUT=Path(os.environ.get('LOOKAHEAD_OUT',ROOT/'reports/lookahead'))
LABELS={
    'fcfs':'FCFS','heft':'动态 HEFT','bmf2':'BMF-HGT Top-2',
    'full':'完整前瞻','cache':'完整前瞻 + 缓存','pair':'双候选 · HGT 续策',
    'select':'仅边缘触发 + 缓存','fast3':'轻量 · 三候选','fast2':'轻量 · 双候选',
    'half':'轻量 · 隔次触发','mc1':'双候选 · 抽样 1 次','mc2':'双候选 · 抽样 2 次',
    'mc4':'双候选 · 抽样 4 次','student':'蒸馏分类头','immediate':'仅看当前耗时 *'}
SCENES={'burst':'16 单集中到达','stream':'16 单持续到达','long':'32 单持续补入'}


def draw():
    with (OUT/'paired.csv').open() as f:
        rows={(r['scene'],r['method']):r for r in csv.DictReader(f) if r['baseline']=='original'}
    f=plt.figure(figsize=(14,8.8),facecolor='white')
    txt(f,.04,.955,'P1    /    可见订单前瞻     ·     节点分配',11,MAIN,True)
    txt(f,.04,.892,'轻量前瞻降低了决策耗时，32 单下的收益仍有较大不确定性',20,INK,True)
    txt(f,.04,.839,'点为平均流动时间相对原 HGT-PPO 的差值，负值更好。横线为实例配对重采样的 95% 区间。每列右侧为在线耗时。',11,SUB)
    top,bottom=.735,.167
    for j,(sc,name) in enumerate(SCENES.items()):
        x=.205+j*.262
        ax=f.add_axes([x,bottom,.19,top-bottom])
        ax.set_xlim(-3,1.5)
        ax.set_ylim(len(LABELS)-.5,-.5)
        ax.set_xticks([-3,-2,-1,0,1])
        ax.set_yticks([])
        ax.tick_params(length=0,pad=7)
        ax.grid(axis='x',color=GRID,lw=.6)
        ax.axvline(0,color=SUB,lw=1.1)
        n=rows[sc,'full']['n']
        txt(f,x,.779,f'{name}  ·  {n} 例',12,INK,True)
        txt(f,x+.237,.779,'毫秒/步',10,SUB,False,'right')
        for i,m in enumerate(LABELS):
            y=top-(i+.5)*(top-bottom)/len(LABELS)
            color=MAIN if m in ('full','cache','pair','select') else POS if m in ('fast2','fast3','half','mc1','mc2','mc4') else SUB
            if not j:
                txt(f,.04,y,LABELS[m],10.7,color,m in ('fast2','mc4','full'))
            row=rows[sc,m]
            lo,hi,d,ms=(float(row[k]) for k in ('lower','upper','delta','ms'))
            assert -3<lo<=d<=hi<1.5,(sc,m,lo,hi)
            ax.plot([lo,hi],[i,i],lw=1.75,color=color,solid_capstyle='round')
            ax.plot(d,i,'o',ms=6,mec='white',mew=.65,color=color)
            txt(f,x+.234,y,f'{ms:.2f}',10,color,False,'right')
            if i in (2,6,9,12):
                ax.axhline(i+.5,lw=.7,color=GRID)
        txt(f,x+.095,.109,'平均流动时间差（刻）',10,SUB,False,'center')
    rule(f,.082)
    txt(f,.04,.045,'* 仅看当前耗时为补充对照，计时为单进程。其余为 8 进程并行评估。两组 16 单场景共享订单工作量和时长扰动。',10,SUB)
    f.savefig(OUT/'budget.png',dpi=170)
    plt.close(f)


if __name__=='__main__':
    draw()
