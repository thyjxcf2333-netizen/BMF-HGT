"""Render from CSV files alone."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .analysis import OUT,read,LOADS

ink='#18334c'
green='#007969'
red='#bb4b34'
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'text.color':ink,
 'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
 'axes.edgecolor':'#c1d0d9','axes.unicode_minus':False,'xtick.color':ink,'ytick.color':ink,
 'xtick.major.size':0,'ytick.major.size':0})
fig,(a,b)=plt.subplots(1,2,figsize=(12.8,5.6))
fig.subplots_adjust(left=.083,right=.965,top=.73,bottom=.24,wspace=.34)
fig.text(.048,.90,'动态节点选择有收益，历史节点梯度与长期收益的方向不稳定',size=19,weight='bold')
fig.text(.048,.828,'P1  ·  冻结 V1-C  ·  训练种子 44401  /  左图为新场景整回合对照，右图为历史训练批次回放',size=11)
a.set_title('预计最早完成规则相对固定优先序的流动时间差',fontsize=12,loc='left',pad=12,color=ink)
a.axvline(0,color=ink,lw=1)
for i,load in enumerate(LOADS):
    r=next(r for r in read('summary') if r['rule']=='eft' and r['load']==load)
    x,l,h=[float(r[k]) for k in ('diff','lo','hi')]
    a.errorbar(x,i,xerr=[[x-l],[h-x]],fmt='o',color=green,capsize=5,lw=2.5,ms=8)
    a.text(x,i-.15,f'{x:+.3f}',ha='center',color=green,weight='bold')
a.set_yticks(range(3),['低负载','原负载','突发负载'])
a.set_xlim(-1.85,.12)
a.set_ylim(2.5,-.6)
a.set_xlabel('平均订单流动时间差（tick，负值更优）',labelpad=8)
a.grid(axis='x',color='#e1e9ec')
b.set_title('节点头梯度与配对长期收益梯度的方向余弦',fontsize=12,loc='left',pad=12,color=ink)
g=read('gradients')
y=[float(r['score_vs_mc']) for r in g]
b.axhline(0,color=ink,lw=1)
b.set_axisbelow(True)
b.grid(axis='y',color='#e1e9ec')
b.bar(range(4),y,width=.55,color=[green if x>0 else red for x in y])
for i,x in enumerate(y):
    b.text(i,x+(.1 if x>0 else -.1),f'{x:+.2f}',ha='center',va='center')
b.set_ylim(-1.17,1.05)
b.set_xticks(range(4),[r['batch'] for r in g])
b.set_xlabel('原训练批次（负值表示方向相反）',labelpad=8)
fig.text(.048,.065,'左图每档使用 8 个场景校准固定顺序、24 个场景独立比较，横线为 95% 配对重抽样区间。右图只检查各批首轮更新前的节点头。',size=10)
fig.savefig(OUT/'diagnosis.png',dpi=165)
