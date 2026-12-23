"""Single hidden layer. Unused standardized columns remain zero in all passes."""
import numpy as np


def train(data,groups,cfg):
    keys=list(data[0]['features'])
    x=np.array([[row['features'][k] for k in keys] for row in data],float)
    y=np.array([row['gain'] for row in data],float)
    mu=x.mean(0)
    sd=x.std(0)
    sd[sd<1e-10]=1
    result={}
    log=[]
    for name,mask in groups.items():
        rng=np.random.default_rng(cfg['seed'])
        enabled=[k[0] in mask for k in keys]
        z=((x-mu)/sd)*enabled
        d,h=z.shape[1],cfg['width']
        params=[rng.normal(0,1/d**.5,(d,h)),np.zeros(h),rng.normal(0,1/h**.5,h),np.zeros(1)]
        m=[np.zeros_like(p) for p in params]
        v=[np.zeros_like(p) for p in params]
        step=0
        for epoch in range(cfg['epochs']):
            perm=rng.permutation(len(y))
            for i in range(0,len(y),cfg['batch']):
                ix=perm[i:i+cfg['batch']]
                W,b,w,c=params
                a=np.tanh(z[ix]@W+b)
                e=a@w+c-y[ix]
                g=e.clip(-cfg['huber'],cfg['huber'])/len(ix)
                grad=(g[:,None]*w)*(1-a**2)
                grads=[z[ix].T@grad+cfg['l2']*W,grad.sum(0),a.T@g+cfg['l2']*w,g.sum(keepdims=True)]
                step+=1
                for j,p in enumerate(params):
                    m[j]=.9*m[j]+.1*grads[j]
                    v[j]=.999*v[j]+.001*grads[j]**2
                    p-=cfg['lr']*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
            errors=np.abs(np.tanh(z@W+b)@w+c-y)
            assert np.isfinite(errors).all()
            log.append(dict(group=name,epoch=epoch+1,updates=step,mae=errors.mean(),
                            slots=d,enabled=sum(enabled),parameters=sum(p.size for p in params)))
        result[name]=dict(keys=keys,mask=mask,mu=mu.tolist(),sd=sd.tolist(),params=[p.tolist() for p in params])
    return result,log


class Predictor:
    def __init__(self,spec):
        self.mask=spec['mask']
        self.keys=spec['keys']
        self.ix=[i for i,k in enumerate(self.keys) if k[0] in self.mask]
        self.mu=np.array(spec['mu'])
        self.sd=np.array(spec['sd'])
        self.W,self.b,self.w,self.c=map(np.array,spec['params'])

    def __call__(self,rows):
        x=np.zeros((len(rows),len(self.keys)))
        x[:,self.ix]=[[r[self.keys[i]] for i in self.ix] for r in rows]
        x[:,self.ix]=(x[:,self.ix]-self.mu[self.ix])/self.sd[self.ix]
        return np.tanh(x@self.W+self.b)@self.w+self.c
