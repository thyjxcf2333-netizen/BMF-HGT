"""Digitize only gray Local squares. Axis calibration from PDF tick marks, in pt."""
import subprocess
from io import BytesIO
from statistics import mean
import numpy as np
from PIL import Image
from .shared import PDF,TABLE,P,digest,save

# page, crop origin y, height, x ticks, two (y, value) tick pairs
CAL={
    4:(11,161,154,[72.87,106.17,139.46,172.76,206.06,239.35,272.65],(295.943,2),(236.291,6)),
    6:(11,161,154,[347.28,395.13,442.98,490.82,538.67],(315.10,300),(172.58,900)),
    7:(12,51,154,[77.02,125.24,173.46,221.69,269.91],(190.79,1.5),(79.95,3.5)),
    9:(12,94,125,[350.63,397.67,444.72,491.76,538.81],(220.49,300),(82.38,1100)),
    10:(12,284,159,[343.18,392.74,442.30,491.86,541.42],(433.98,1.5),(376.66,2.5))
}


def extract(fig,k):
    page,y,h,xt,(y0,v0),(y1,v1)=CAL[fig]
    x0=int(xt[0])-4
    args=['/usr/bin/pdftoppm','-png','-singlefile','-f',str(page),'-l',str(page),'-r',str(k*72),
          '-x',str(x0*k),'-y',str(y*k),'-W',str(int(xt[-1]+6-x0)*k),'-H',str(h*k),str(PDF)]
    rgb=np.asarray(Image.open(BytesIO(subprocess.check_output(args))))
    values=[]
    for x in xt:
        # Distinguish solid local marker from a thin gray dashed line or grid.
        col=rgb[:,round((x-x0-1.35)*k):round((x-x0+1.35)*k)]
        support=((col>=120)&(col<=190)).all(axis=2).mean(axis=1)
        runs=np.where(support>.68)[0]
        candidates=[t for t in np.split(runs,np.where(np.diff(runs)>1)[0]+1) if len(t)>2.4*k]
        assert len(candidates)==1,(fig,k,x,[(int(r[0]),len(r)) for r in candidates])
        yp=y+(float(candidates[0].mean())+.5)/k
        values.append(v0+(yp-y0)*(v1-v0)/(y1-y0))
    return values


def run():
    assert digest(PDF)=='d686daa2791e1c6b3d901abe3bc8d0ecff242bc74093bf7fb8a56f2814143c92'
    rows=[]
    power=P['kappa']*P['local_cycles_per_s']**P['zeta']
    for fig in CAL:
        low=extract(fig,6)
        high=extract(fig,10)
        keys=list(TABLE) if fig==4 else range(4,21,4) if fig in (6,7) else range(1,6)
        for x,a,b in zip(keys,low,high,strict=True):
            ms=float(TABLE[x]['Local']) if fig==4 else None
            rows.append(dict(figure=fig,x=x,unit='ms' if fig in (6,9) else 'J',
                estimate_432dpi=a,estimate_720dpi=b,resolution_delta=abs(a-b),
                apparent_power_w=b*1000/ms if ms else '',eq2_energy_j=power*ms/1000 if ms else ''))
        print(fig,[round(v,3) for v in high],'resolution diff',max(abs(a-b) for a,b in zip(low,high)))
    save('figure_local.csv',rows)
    print('Effective power',mean(r['apparent_power_w'] for r in rows if r['figure']==4))


if __name__=='__main__':
    run()
