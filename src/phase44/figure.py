"""Static scientific figure for the phase report. Derive all cells from audited means."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from .aggregate import read,REPORT

def plot():
    names={'short':'规则直选','gnn':'GNN','rel':'关系注意力','hgt':'HGT','bmf':'BMF 直选',
           'ppo':'预训练 PPO','ddqn':'Double DQN','bmf2':'BMF Top-2','roll5':'MCTS 深度 5'}
    data={(r['mode'],r['c'],r['method']):float(r['flow']) for r in read(REPORT/'all_cells.csv')
          if r['n']=='1000'}
    font=font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    plt.rcParams.update({'font.family':font.get_name(),'font.size':12,'text.color':'#132f3c'})
    cmap=LinearSegmentedColormap.from_list('saved',['#a0412e','#f4c6b5','#f6f7f8','#a3dfd5','#006359'])
    fig,axes=plt.subplots(1,2,figsize=(12.8,7))
    fig.subplots_adjust(left=.155,right=.97,bottom=.163,top=.744,wspace=.092)
    fig.text(.035,.917,'1,000 单  /  相对规则 Top-2 的平均订单流动时间改善率',fontsize=19,weight='bold')
    fig.text(.035,.86,'正值表示节省时间，负值表示耗时增加。各列均使用同一批订单进行配对比较。',color='#465f69',size=12)
    for ax,m,label in zip(axes,'AB',['A    固定 10 个计算资源','B    扩展到 100 个计算资源']):
        arr=np.array([[100*(1-data[m,c,k]/data[m,c,'top2']) for c in ('C1','C2','C3','C4')] for k in names])
        ax.imshow(arr,cmap=cmap,vmin=-1,vmax=1,aspect='auto')
        ax.set_title(label,pad=32,loc='left',size=14,weight='bold')
        ax.set_xticks(range(4),['C1 简单链','C2 长链','C3 多分支','C4 强竞争'],size=11)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(names)),list(names.values()) if m=='A' else ['']*len(names))
        ax.tick_params(length=0,pad=8,colors='#183642')
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i,row in enumerate(arr):
            for j,value in enumerate(row):
                ax.text(j,i,f'{value:+.2f}%' if abs(value)>=.005 else f'{value:+.3f}%',va='center',ha='center',size=12,
                        color='white' if abs(value)>.77 else '#142f39')
        ax.axhline(6.5,color='white',lw=3)
    fig.text(.035,.085,'每个学习方法只训练一个种子。每种资源配置下，C1、C2 各 5 例，C3、C4 各 10 例。',color='#465f69',size=11)
    fig.text(.035,.04,'颜色在 ±1% 处饱和，数值未截断。各策略的在线计算预算不同，详见效率报告。',color='#465f69',size=11)
    fig.savefig(REPORT/'flow1000.png',dpi=160)
    plt.close(fig)

if __name__=='__main__':
    plot()
