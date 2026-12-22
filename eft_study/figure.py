"""Plot scene-paired flow differences and localization versus realized savings."""
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from .base import OUT,read,LOADS

ink='#16334b'
green='#007869'
orange='#bf641b'
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'text.color':ink,
 'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
 'axes.edgecolor':'#bfced8','axes.unicode_minus':False,'xtick.color':ink,'ytick.color':ink,
 'xtick.major.size':0,'ytick.major.size':0})
fig,(left,right)=plt.subplots(1,2,figsize=(13,5.8))
fig.subplots_adjust(left=.11,right=.95,top=.73,bottom=.24,wspace=.37)
fig.text(.045,.90,'能识别部分高损失状态，未能稳定优于随机触发',size=20,weight='bold')
fig.text(.045,.824,'每档 48 个独立测试编号，跨负载配对   /   每场景 16 单   /   任务均按 FCFS 选择',size=11)
left.set_title('风险触发与其他策略的流动时间差',loc='left',color=ink,pad=13,size=13)
left.axvline(0,color=ink,lw=1)
left.grid(axis='x',color='#e1e9ec')
labels=['全量 − EFT','风险 − EFT','随机 − EFT','风险 − 随机','风险 − 全量']
for i,(a,b) in enumerate(['BA','DA','CA','DC','DB']):
    r=next(r for r in read('contrasts') if r['metric']=='flow' and r['load']=='all' and r['left']==a and r['right']==b)
    x,lo,hi=[float(r[k]) for k in ['diff','lo','hi']]
    color=green if hi<0 else orange if lo>0 else '#4c6790'
    left.errorbar(x,i,xerr=[[x-lo],[hi-x]],color=color,fmt='o',capsize=4,lw=2)
    left.text(x,i-.19,f'{x:+.3f}',color=color,ha='center')
left.set_yticks(range(5),labels)
left.set_ylim(4.6,-.8)
left.set_xlabel('平均订单流动时间差（tick，负值更优）',labelpad=8)
right.set_title('单次损失覆盖率与整回合收益保留率',loc='left',color=ink,pad=13,size=13)
right.set_axisbelow(True)
right.grid(axis='y',color='#e1e9ec')
for i,l in enumerate(LOADS):
    cov=next(float(r['coverage']) for r in read('risk') if r['split']=='test' and r['load']==l)
    keep=next(float(r['retain']) for r in read('cost') if r['load']==l)
    for j,(x,col,label) in enumerate([(cov,'#4c6790','风险规则覆盖的单次损失'),(keep,green,'相对全量的收益保留率')]):
        at=i+(j-.5)*.34
        right.bar(at,100*x,width=.31,color=col,label=label if not i else None)
        right.text(at,100*x+2,f'{100*x:.1f}%',ha='center',color=col)
right.set_ylim(0,104)
right.set_yticks([0,25,50,75,100],['0','25%','50%','75%','100%'])
right.set_xticks(range(3),['低负载','常规负载','突发负载'])
right.legend(loc='upper center',frameon=False,ncol=2,fontsize=9)
fig.text(.045,.058,'左图横线为按编号配对重抽样的 95% 区间。右图蓝柱来自 EFT 轨迹上单次改派的事后损失，绿柱来自独立闭环，两者分母不同。',size=10)
fig.savefig(OUT/'results.png',dpi=165)
