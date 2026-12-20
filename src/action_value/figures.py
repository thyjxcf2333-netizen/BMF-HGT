"""Vector report for the archived counterfactual experiment, system Python."""
import csv
from pathlib import Path
from collections import Counter
from statistics import mean
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'reports/action_value'
DEST=ROOT/'output/pdf'
DEST.mkdir(parents=True,exist_ok=True)
pdfmetrics.registerFont(TTFont('CJK','/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',subfontIndex=0))
pdfmetrics.registerFont(TTFont('Bold','/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'))
pdfmetrics.registerFont(TTFont('Num','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'))
W,H=940,590
ink='#142F43'
muted='#466276'
grid='#D7E3EB'
blue='#245DB0'
green='#087864'
red='#BD4433'
light='#EAF2F9'
names={'zero':'零变化','nominal':'名义最短','mean':'训练均值','local':'仅任务信息',
       'competition':'加入资源竞争','graph':'竞争 + HGT','own':'仅看自身流动时间',
       'additive':'自身与其他订单相加','original':'原 HGT-PPO','visible':'可见订单前瞻'}


def read(name):
    with (DATA/name).open() as f:
        return list(csv.DictReader(f))


def text(x,y,t,size=12,color=ink,font='CJK',align='left'):
    c.setFont(font,size)
    c.setFillColor(HexColor(color))
    w=pdfmetrics.stringWidth(t,font,size)
    left=x-w*{'left':0,'right':1,'center':.5}[align]
    assert left>=0 and left+w<W,(t,left,w)
    c.drawString(left,H-y,t)


def line(x,y,z,w,color=grid,width=1):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.line(x,H-y,z,H-w)


def box(x,y,w,h,color):
    c.setFillColor(HexColor(color))
    c.rect(x,H-y-h,w,h,fill=1,stroke=0)


def dot(x,y,r,color):
    c.setFillColor(HexColor(color))
    c.circle(x,H-y,r,fill=1,stroke=0)


def page(k,section,title,sub):
    text(44,35,'P1    /    HGT-PPO      '+section,12,blue)
    text(894,35,f'{k:02}   /   04',11,muted,'Bold','right')
    text(44,81,title,24)
    text(44,111,sub,12.5,muted)
    line(44,540,896,540)
    text(44,566,'C4  ·  每例 16 单  ·  8 个本地节点与 2 个边缘节点  ·  单训练种子 44401',10.5,muted)
    text(896,566,'2026-12-20',10,muted,'Num','right')


def note(first,second):
    box(44,454,852,66,light)
    box(44,454,3,66,blue)
    text(60,479,first,12.5)
    text(60,502,second,11.5,muted)
    c.showPage()


def overview():
    page(1,'动作条件化长期价值估计','学习模型未能同时降低两项预测误差',
         '429 对留出检验数据，来自 16 个实例、349 个决策状态。比较同一任务改派边缘后相对本地的变化，误差越小越好。')
    records=read('holdout/metrics.csv')
    order=['zero','mean','local','competition','graph','visible']
    for ix,(target,title,low,high) in enumerate([('wait','其他订单累计计算等待',6.45,7.12),
                                                ('flow','整批平均订单流动时间',.525,.579)]):
        left=203+365*ix
        scale=lambda v:left+202*(v-low)/(high-low)
        text(left,157,title,14,blue)
        text(left,180,'平均绝对误差（刻）',11,muted)
        text(left+302,180,'方向命中',11,muted,'CJK','right')
        sub={r['method']:r for r in records if r['target']==target}
        ref=scale(float(sub['zero']['mae']))
        for i,m in enumerate(order):
            y=207+i*37
            if ix==0:
                text(44,y+4,names[m],12.5)
            line(left,y,left+202,y)
            row=sub[m]
            v=float(row['mae'])
            color=muted if m=='zero' else green if scale(v)<ref else red
            line(ref,y,scale(v),y,color,2.2)
            dot(scale(v),y,4.5,color)
            text(left+249,y+4,f'{v:.3f}',11.2,ink,'Bold','right')
            text(left+302,y+4,'-' if m=='zero' else f"{float(row['balanced'])*100:.1f}%",10.8,muted,'Num','right')
        c.setDash(3,3)
        line(ref,192,ref,404,muted,.85)
        c.setDash()
        for v in ([6.5,6.75,7] if ix==0 else [.53,.55,.57]):
            text(scale(v),424,str(v),10,muted,'Num','center')
    text(44,180,'预测方法',11,muted)
    note('虚线为零变化参照。绿色表示误差更小，红色表示误差更大。方向命中按真实增加、减少两类等权平均，排除真实持平。',
         '三种学习模型共用 32 个训练实例的 822 对样本。HGT 表征取自冻结权重。前瞻使用额外仿真预算，未使用未来真实信息。')


def visibility():
    page(2,'事后分组','仍有订单到达时，预测误差明显更高',
         '按真实到达记录事后分组。归一化口径不变，条形长度代表平均绝对误差，单位为仿真刻。横轴从零起。')
    data=read('arrival_diagnostic.csv')
    for j,(name,label,col) in enumerate([('zero','零变化',muted),('graph','竞争 + HGT',blue),('visible','可见订单前瞻',green)]):
        box(44+155*j,135,11,11,col)
        text(63+155*j,145,label,11.5)
    for i,(target,label,lim) in enumerate([('wait','其他订单累计计算等待',11),('flow','整批平均订单流动时间',.85)]):
        left=44+i*445
        text(left,187,label,14)
        for z,future in enumerate(['1','0']):
            y=219+z*119
            text(left,y,'仍有订单到达   /   266 对' if z==0 else '订单全部到达   /   163 对',11.5,muted)
            for j,(m,col) in enumerate([('zero',muted),('graph',blue),('visible',green)]):
                v=float(next(r for r in data if r['target']==target and r['future']==future and r['method']==m)['mae'])
                w=v*340/lim
                box(left,y+11+23*j,w,12,col)
                text(left+w+7,y+21+23*j,f'{v:.3f}',10.5,col,'Bold')
    note('266 对早期改派中，246 对改变了当时尚未到达订单的累计计算等待。未来需求会受到当前资源占用的影响。',
         '该分组同时伴随剩余仿真时长等变化，不能单独归因于未来订单。算法没有读取最后一单的到达时间。')


def conflict():
    page(3,'局部收益与整批绩效','当前订单更早完成，仍可能拖慢其他订单',
         '每个点是一对本地与边缘分支，差值均为边缘减本地。横轴看当前订单，纵轴看全部订单的平均变化，负值代表改善。')
    data=read('holdout/predictions.csv')
    points=Counter((float(r['truth_own_flow']),float(r['truth_flow'])) for r in data)
    xx=lambda a:87+502*(a+22)/39
    yy=lambda b:418-244*(b+3)/6.5
    box(xx(-22),yy(3.5),xx(0)-xx(-22),yy(0)-yy(3.5),'#FBEAE6')
    for b in range(-3,4):
        line(xx(-22),yy(b),xx(17),yy(b),grid if b else muted)
        text(76,yy(b)+3,str(b),10,muted,'Num','right')
    for a in range(-20,16,5):
        line(xx(a),yy(-3),xx(a),yy(3.5),grid if a else muted)
        text(xx(a),432,str(a),10,muted,'Num','center')
    for (x,y),n in points.items():
        dot(xx(x),yy(y),1.7+n**.5*.55,red if x<0 and y>0 else blue)
    text(44,153,'平均订单流动时间变化（刻）',11.5)
    text(591,450,'当前订单变化（刻）',10.5,muted,align='right')
    text(634,189,'72 / 214',25,red,'Bold')
    text(634,215,'当前订单更快，整批反而更慢',13)
    text(634,241,'占当前订单改善样本的 33.6%',11.5,muted)
    line(634,266,891,266)
    text(634,310,'109 / 272',23,ink,'Bold')
    text(634,336,'名义耗时更短，整批反而更慢',13)
    text(634,362,'仅比较节点速度容易漏掉排队影响',11.5,muted)
    text(634,410,'点越大，重合的样本越多',10,muted)
    note('竞争 + HGT 对自身流动时间的预测相关系数为 0.513，对其余订单流动时间总和仅为 0.099。',
         '本例固定当前任务，首动作后按同一历史策略运行至全部订单完工。真实等待和完工数据只用于回放评价。')


def loop():
    page(4,'独立闭环检验','可见订单前瞻的平均流动时间最短',
         '另取 16 个实例，保持原策略选任务，只调整计算节点。点为相对原策略的平均差，线为按实例配对重采样的 95% 区间。')
    rows=sorted([r for r in read('closed/summary.csv') if r['ref']=='original'],key=lambda r:float(r['flow']))
    x=lambda v:271+(v+1.25)*345/2.2
    for pos,t in [(44,'资源选择方法'),(271,'平均差（刻），负值更好'),(656,'均值（刻）'),(750,'平均差'),(828,'胜 / 平 / 负')]:
        text(pos,156,t,11,muted)
    line(44,168,896,168)
    for v in [-1,-.5,0,.5]:
        line(x(v),174,x(v),407,grid if v else ink,.8)
        text(x(v),429,str(v),10,muted,'Num','center')
    for i,r in enumerate(rows):
        y=186+i*30
        m=r['mode']
        diff,lo,hi=[float(r[k]) for k in ['diff','lo','hi']]
        col=green if hi<0 else blue if m=='graph' else red if diff>0 else muted
        text(44,y+4,names[m],12.5,col if m in ['visible','graph'] else ink)
        line(x(lo),y,x(hi),y,col,1.7)
        dot(x(diff),y,4.5,col)
        text(707,y+4,f"{float(r['flow']):.4f}",11,ink,'Bold','right')
        text(794,y+4,f"{diff:+.4f}",11,col,'Num','right')
        text(890,y+4,'-' if m=='original' else f"{r['win']} / {r['tie']} / {r['loss']}",11,ink,'Num','right')
    note('前瞻比原策略缩短 1.82%，但有额外推演成本。竞争 + HGT 仅缩短 0.12%，16 例中 7 胜 9 负。',
         '建议先验证未来到达不确定性和跨订单延误估计。现有预测精度不足以支持直接融合 PPO。区间不含训练种子不确定性。')


if __name__=='__main__':
    c=Canvas(str(DEST/'action-value.pdf'),pagesize=(W,H),invariant=True)
    c.setTitle('动作条件化长期价值与跨订单资源竞争反馈验证')
    c.setAuthor('HGT-PPO / P1')
    for draw in (overview,visibility,conflict,loop):
        draw()
    c.save()
