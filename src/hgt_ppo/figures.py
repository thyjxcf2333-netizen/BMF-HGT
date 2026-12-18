"""Recreate the three HGT-PPO figures from audited P1 episode results."""
from pathlib import Path
from collections import defaultdict
from statistics import mean
import csv
import json
import os

os.environ.setdefault('MPLCONFIGDIR', '/tmp/hgtppo-mpl')
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/'reports/hgt_ppo'
OUT = DATA/'figures'
FONT = Path('/usr/share/fonts/opentype/noto')
INK, SUB, GRID = '#132D40', '#496478', '#D9E3EA'
MAIN, POS, NEG = '#1B57A6', '#067963', '#B54032'
LABEL = dict(bmf2='BMF-HGT Top-2', fcfs='FCFS', ppo='原 PPO', heft='动态 HEFT',
             full='完整 HGT-PPO', initial='同初始化，未训练', cut_m='仅删制造关系',
             no_m='删制造节点及关系',cut_l='仅删物流关系',no_l='删物流节点及关系')
mpl.rcParams.update({'axes.spines.top':False, 'axes.spines.right':False,
                     'axes.spines.left':False,'axes.spines.bottom':False,
                     'xtick.color':SUB,'ytick.color':SUB,'font.size':10,
                     'axes.unicode_minus':False,'pdf.fonttype':3})

def read(path):
    with (DATA/path).open() as f:
        return list(csv.DictReader(f))

def data():
    flows = defaultdict(dict)
    hashes = defaultdict(set)
    for row in read('relations/eval/cases.csv'):
        m, seed = row['method'], int(row['case'])
        assert seed not in flows[m] and int(row['decisions']) == 64
        flows[m][seed] = float(row['mean_flow'])
        hashes[seed].add(row['scenario'])
    ids = list(range(532001,532017))
    assert set(flows)==set(LABEL) and all(len(hashes[s]) == 1 for s in ids)
    arr = {}
    for m, cases in flows.items():
        assert sorted(cases)==ids
        arr[m] = np.array([cases[i] for i in ids])
        logs = json.loads((DATA/f'relations/eval/{m}.json').read_text())
        assert [x['case'] for x in logs]==ids
        assert all(mean(x['flows'].values())==cases[x['case']] for x in logs)
    summary = read('relations/eval/summary.csv')
    assert len(summary)==len(LABEL)
    for r in summary:
        a = arr[r['method']]
        assert a.mean()==float(r['mean_flow'])
        assert (arr['full']-a).mean()==float(r['full_minus_method'])
        assert np.sum(arr['full']<a)==int(r['full_wins'])
    return arr

def font(bold=False):
    return FontProperties(fname=FONT/('NotoSansCJK-'+('Bold' if bold else 'Regular')+'.ttc'))

def txt(f,x,y,label,size=11,color=INK,bold=False,align='left'):
    f.text(x,y,label,fontproperties=font(bold),fontsize=size,color=color,va='center',ha=align)

def rule(f,y):
    f.add_artist(Line2D([.05,.95],[y,y],color=GRID,lw=.9,transform=f.transFigure))

def page(n,title,subtitle):
    f=plt.figure(figsize=(12.8,7.8),facecolor='white')
    txt(f,.05,.94,'P1    /    HGT-PPO     ·     '+['算法与消融','配对实例','训练诊断'][n-1],11,MAIN,True)
    txt(f,.95,.94,f'0{n}   /   03',11,SUB,False,'right')
    txt(f,.05,.869,title,21,INK,True)
    txt(f,.05,.809,subtitle,11.5,SUB)
    rule(f,.085)
    txt(f,.05,.046,'C4   ·   每例 16 单   ·   8 个本地节点、2 个边缘节点、2 台 AGV   ·   训练种子 44401',10,SUB)
    txt(f,.95,.046,'2026-12-18',10,SUB,False,'right')
    return f

def comparison(a):
    f=page(1,'完整模型的平均订单流动时间高于四个现有对照',
           '16 个独立测试实例等权平均，越低越好。差值为完整模型减去该行方法，负值表示完整模型更快。')
    x0,x1=.269,.636
    X=lambda v:x0+(v-35.5)/1.85*(x1-x0)
    ys=[.683,.626,.569,.512,.445,.388,.308,.251,.185,.128]
    for x,s,align in [(.05,'方法','left'),(.639,'刻','right'),
                      (.714,'均值','right'),(.821,'差值（刻）','right'),(.95,'胜 / 平 / 负','right')]:
        txt(f,x,.751,s,10,SUB,True,align)
    rule(f,.722)
    f.add_artist(Rectangle((.043,ys[4]-.028),.914,.056,fc='#E9F1FC',ec='none',transform=f.transFigure,zorder=-1))
    for v in [35.5,36,36.5,37]:
        f.add_artist(Line2D([X(v)]*2,[.105,.707],color=GRID,lw=.8,transform=f.transFigure))
        txt(f,X(v),.751,str(v),9,SUB,False,'center')
    ref=a['full'].mean()
    f.add_artist(Line2D([X(ref)]*2,[.105,.707],color=MAIN,lw=1.3,ls='--',transform=f.transFigure))
    for y,m in zip(ys,LABEL,strict=True):
        v=a[m].mean()
        diff=a['full']-a[m]
        d=diff.mean()
        color=MAIN if m=='full' else NEG if d>0 else POS
        txt(f,.05,y,LABEL[m],11.5,MAIN if m=='full' else INK,m=='full')
        if m!='full':
            f.add_artist(Line2D([X(v),X(ref)],[y,y],lw=2,color=color,alpha=.58,transform=f.transFigure))
        f.add_artist(Line2D([X(v)],[y],color=color,marker='D' if m=='full' else 'o',
                            markersize=7.8,transform=f.transFigure))
        txt(f,.714,y,f'{v:.4f}',11.5,MAIN if m=='full' else INK,True,'right')
        txt(f,.821,y,'—' if m=='full' else f'{d:+.4f}',11.5,color,True,'right')
        txt(f,.95,y,'—' if m=='full' else f'{sum(diff<0)}  /  {sum(diff==0)}  /  {sum(diff>0)}',
            11,SUB,False,'right')
    rule(f,.348)
    return f

def paired(a):
    f=page(2,'保留制造关系后，完整模型在 11 个实例中更快',
           '每格为同一实例的流动时间差（完整模型 − 行内方法，单位为刻）。列号对应实例 532001 至 532016 的末两位。')
    order=[m for m in LABEL if m!='full']
    z=np.stack([a['full']-a[m] for m in order])
    ax=f.add_axes([.22,.217,.73,.486])
    cmap=LinearSegmentedColormap.from_list('pair',[POS,'#D8EFE8','#F5F7F9','#F9DDD6',NEG])
    ax.imshow(z,cmap=cmap,norm=TwoSlopeNorm(0,-2.4,2.4),aspect='auto')
    ax.set_xticks(range(16),[f'{k:02}' for k in range(1,17)])
    ax.xaxis.tick_top()
    ax.set_yticks(range(9),[LABEL[m] for m in order],fontproperties=font(),fontsize=10.5)
    ax.tick_params(length=0,pad=9)
    for i,j in np.ndindex(z.shape):
        d=z[i,j]
        ax.text(j,i,f'{d:+.2f}' if d else '0',ha='center',va='center',
                fontsize=9,color='white' if abs(d)>=2 else INK)
    for i in np.arange(.5,15.6): ax.axvline(i,color='white',lw=1.4)
    for i in np.arange(.5,8.6): ax.axhline(i,color='white',lw=4 if i in [3.5,4.5,6.5] else 1.5)
    txt(f,.05,.144,'−  完整模型更快',11,POS,True)
    txt(f,.24,.144,'0  持平',11,SUB,True)
    txt(f,.36,.144,'+  完整模型更慢',11,NEG,True)
    txt(f,.95,.144,'颜色越深，绝对差值越大',10,SUB,False,'right')
    return f

def curves():
    f=page(3,'训练期间的流动时间随实例波动，未呈现持续下降',
           '每个点汇总连续两个训练回合，三个版本使用相同的实例顺序。各点的订单不同，曲线不能直接反映留出集表现。')
    rows=read('pilot/train/training.csv')+read('relations/train/training.csv')
    methods=['full','cut_m','cut_l']
    colors=[MAIN,'#B26311','#197F75']
    marks=['o','s','^']
    for i,m in enumerate(methods):
        x=.05+i*.226
        f.add_artist(Line2D([x+.008],[.746],marker=marks[i],color=colors[i],markersize=7,transform=f.transFigure))
        txt(f,x+.023,.746,LABEL[m],11,INK,True)
    for k,(key,title) in enumerate([('mean_flow','平均订单流动时间（刻）'),('value_mse','价值预测均方误差'),
                                   ('policy_loss','PPO 策略损失'),('clip_fraction','概率比被截断的比例（%）')]):
        x=.085+k%2*.47
        y=.46-(k//2)*.32
        txt(f,x-.035,y+.216,title,11.5,INK,True)
        ax=f.add_axes([x,y,.39,.185])
        for i,m in enumerate(methods):
            series=[r for r in rows if r['method']==m]
            ts=[int(r['episodes']) for r in series]
            assert ts==list(range(2,17,2))
            values=[float(r[key])*(100 if k==3 else 1) for r in series]
            ax.plot(ts,values,color=colors[i],marker=marks[i],markersize=5,ls=['-','--',':'][i],
                    lw=2 if not i else 1.7,zorder=5-i)
        ax.set_xticks(ts)
        ax.tick_params(length=0,labelsize=9,pad=5)
        ax.grid(axis='y',color=GRID,lw=.8)
        ax.margins(x=.03,y=.12)
        ax.set_xlabel('累计训练回合',fontproperties=font(),fontsize=9.5,color=SUB,labelpad=3)
    return f

def main():
    a=data()
    OUT.mkdir(exist_ok=True)
    with PdfPages(OUT/'hgt-ppo-results.pdf',metadata={'Title':'HGT-PPO 实验与关系消融'}) as pdf:
        for filename, f in [('comparison',comparison(a)),('paired',paired(a)),('training',curves())]:
            f.savefig(OUT/(filename+'.png'),dpi=220)
            pdf.savefig(f)
            plt.close(f)

if __name__=='__main__':
    main()
