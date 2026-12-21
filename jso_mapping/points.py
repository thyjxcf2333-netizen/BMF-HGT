"""Read calibrated tick and marker centers from the same page-11 raster."""
from io import BytesIO
from subprocess import check_output
import numpy as np
from PIL import Image
from .common import PDF,TABLE,digest,save

# y-axis position, first x, x-step, y crop, reference y ticks and units (pt)
axes={4:(63,73,33.34,160,322,296,29.85,2,2),
      5:(68,77.5,32.12,380,538,527,26.14,.5,.1)}


def groups(mask,scale,minwidth):
    a=np.flatnonzero(mask)
    return [v for v in np.split(a,np.where(np.diff(a)>1)[0]+1) if len(v)>=minwidth*scale]


def measure(fig,k):
    ax,x0,dx,top,bot,tick,step,v,dv=axes[fig]
    args=['/usr/bin/pdftoppm','-singlefile','-f','11','-l','11','-png','-r',str(k*72),
          '-x',str(55*k),'-y',str(top*k),'-W',str(226*k),'-H',str((bot-top)*k),str(PDF)]
    img=np.asarray(Image.open(BytesIO(check_output(args)))).astype('int16')
    def strip(x,width):
        return img[:,round((x-55-width)*k):round((x-55+width)*k)]
    dark=(strip(ax-1.55,.55).max(axis=2)<110).mean(axis=1)>.65
    centers=[top+(r.mean()+.5)/k for r in groups(dark,k,.23)]
    ys=[]
    for j in range(5 if fig==4 else 6):
        hits=[y for y in centers if abs(tick-step*j-y)<2]
        assert len(hits)==1,(fig,centers)
        ys.append(hits[0])
    slope,intercept=np.polyfit(ys,[v+dv*i for i in range(len(ys))],1)
    result=[]
    for j,n in enumerate(TABLE):
        r,g,b=strip(x0+dx*j,.57).transpose(2,0,1)
        masks={'remote':(r>177)&(r-g>52)&(b-g>19)&(r-b>15),
               'local':(r>=110)&(r<190)&(abs(r-g)<4)&(abs(r-b)<4)}
        for key,mask in masks.items():
            spots=groups(mask.mean(axis=1)>.60,k,2.45)
            # Fig. 5 legend sits between the Local and Remote curves.
            if fig==5:
                spots=[s for s in spots if (top+s.mean()/k>480 if key=="remote" else top+s.mean()/k<420)]
            assert len(spots)==1,(fig,n,key,[(top+s.mean()/k,len(s)) for s in spots])
            y=top+(spots[0].mean()+.5)/k
            result.append(dict(fig=fig,n=n,method=key,dpi=72*k,tick0=ys[0],tick_last=ys[-1],
                               marker_y=y,estimate=y*slope+intercept))
    return result


if __name__=='__main__':
    assert digest(PDF)=='d686daa2791e1c6b3d901abe3bc8d0ecff242bc74093bf7fb8a56f2814143c92'
    rows=[r for k in (8,14) for fig in axes for r in measure(fig,k)]
    save('markers.csv',rows)
    for f in axes:
        for m in ('local','remote'):
            v=[r['estimate'] for r in rows if r['fig']==f and r['method']==m]
            print(f,m,[round(a,5) for a in v[7:]],'max diff',max(abs(a-b) for a,b in zip(v,v[7:])))
