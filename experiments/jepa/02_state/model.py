"""Tiny query-conditioned joint embedding predictor. NumPy, no external weights.
Each sentence is a triple of Chinese bigram IDs, with no role annotations.
No if/else concerning persons, locations, moves, wishes or order in the model.
"""
import numpy as np
from stories import CFG, WORDS, goal

def softmax(a):
    t=np.exp(a-a.max(-1,keepdims=True))
    return t/t.sum(-1,keepdims=True)

def init(seed):
    g=np.random.default_rng(seed)
    d,h=CFG['d'],CFG['hidden']
    def w(n,m):
        return (g.normal(size=(n,m))/np.sqrt(n)).astype('float32')
    return dict(E=g.normal(size=(len(WORDS),d)).astype('float32'),
                Q=w(3*d,d),K=w(3*d,d),r=np.zeros(1,'float32'),
                A=w(3*d,h),B=w(h,3*d),C=w(3*d,24))

def forward(p,x,q):
    b,s=x.shape[:2]
    u=p['E'][x].reshape(b,s,-1)
    v=p['E'][q].reshape(b,-1)
    k=u@p['K']
    t=v@p['Q']
    pos=np.arange(s,dtype=u.dtype)
    # r, the scalar slope on sentence order, starts at 0 and is learned.
    scale=CFG['d']**-0.5
    a=softmax((k*t[:,None,:]).sum(-1)*scale+p['r']*pos)
    pooled=(u*a[:,:,None]).sum(axis=1)
    h=np.tanh(pooled@p['A'])
    z=h@p['B']
    return z,(u,v,k,t,pos,a,pooled,h)

def objective(p,ema,x,q,target,wrong,arm):
    """The target sentence is used here only after the forward pass."""
    z,cache=forward(p,x,q)
    b,s=x.shape[:2]
    u,v,k,t,pos,a,pooled,h=cache
    loss=0.
    dz=np.zeros_like(z)
    grad={}
    if arm.startswith('ce'):
        out=softmax(z@p['C'])
        y=target[:,2]-24
        idx=(np.arange(b),y)
        loss-=float(np.log(out[idx].clip(1e-30)).mean())
        out[idx]-=1
        out/=b
        grad['C']=z.T@out
        dz+=out@p['C'].T
    if arm!='ce':
        ids=wrong if 'permuted' in arm else target
        # EMA embedding of the entire resulting sentence, stop-gradient.
        err=z-ema[ids].reshape(b,-1)
        factor=CFG['latent_factor']
        loss+=float(factor*(err**2).mean())
        dz+=err*(2*factor/err.size)
    grad['B']=h.T@dz
    dh=(dz@p['B'].T)*(1-h**2)
    grad['A']=pooled.T@dh
    dp=dh@p['A'].T
    da=(u*dp[:,None,:]).sum(-1)
    dl=a*(da-(a*da).sum(-1,keepdims=True))
    grad['r']=np.array([(dl*pos).sum()],dtype=z.dtype)
    ds=dl[:,:,None]*(CFG['d']**-0.5)
    dt=(ds*k).sum(1)
    dk=ds*t[:,None,:]
    grad['Q']=v.T@dt
    grad['K']=u.reshape(b*s,-1).T@dk.reshape(b*s,-1)
    du=dp[:,None,:]*a[:,:,None]+dk@p['K'].T
    dv=dt@p['Q'].T
    dE=np.zeros_like(p['E'])
    np.add.at(dE,x.ravel(),du.reshape(-1,dE.shape[1]))
    np.add.at(dE,q.ravel(),dv.reshape(-1,dE.shape[1]))
    grad['E']=dE
    return loss,grad

def optimize(p,ema,g,m,v,step):
    for key,grad in g.items():
        m[key]=0.9*m[key]+0.1*grad
        v[key]=0.999*v[key]+0.001*grad**2
        p[key]-=CFG['lr']*(m[key]/(1-.9**step))/(np.sqrt(v[key]/(1-.999**step))+1e-8)
    ema*=CFG['ema']
    ema+=(1-CFG['ema'])*p['E']

def predict(p,ema,x,q,arm):
    z,cache=forward(p,x,q)
    if arm.startswith('ce'):
        scores=z@p['C']
    else:
        # Euclidean retrieval among all 24 legal next-state sentences.
        # For fixed query person, first two bigrams are common to all
        # candidates, so only the final bigram changes the ranking.
        e=ema[24:48]
        scores=2*z[:,-CFG['d']:]@e.T-(e**2).sum(-1)
    return scores.argmax(1)+24,cache[5]

def verify_derivatives(batch):
    p={k:v.astype('float64') for k,v in init(101).items()}
    ema=p['E'].copy()
    g=np.random.default_rng(7322)
    checks=[]
    for arm in CFG['arms']:
        val,grad=objective(p,ema,*batch,arm)
        for key,arr in grad.items():
            vec=g.normal(size=arr.shape)
            vec/=np.linalg.norm(vec)
            old=p[key].copy()
            eps=1e-5
            p[key]=old+eps*vec
            hi=objective(p,ema,*batch,arm)[0]
            p[key]=old-eps*vec
            lo=objective(p,ema,*batch,arm)[0]
            p[key]=old
            exact=(arr*vec).sum()
            delta=abs(exact-(hi-lo)/(2*eps))
            checks.append(float(delta))
    assert max(checks)<1e-7, max(checks)
    return dict(directional_checks=len(checks),max_absolute_error=max(checks))
