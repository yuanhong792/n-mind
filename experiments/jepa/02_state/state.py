"""Streaming learner. No text lookup or symbolic state/routing table.
A fixed delta update is architectural. Which token provides an address, a value,
and whether an event writes are learned from the final state-sentence loss.
"""
import numpy as np
from stories import WORDS,CFG

D=32
H=120

def init(seed):
    rng=np.random.default_rng(seed)
    def mat(i,j):
        return (rng.normal(size=(i,j))/np.sqrt(i)).astype('float32')
    return dict(E=rng.normal(size=(len(WORDS),D)).astype('float32'),
                G=mat(D,3)*0.15, K=mat(D,D),V=mat(D,D),
                A=mat(2*D,H),B=mat(H,3*D))

def blank(p,n):
    return np.zeros((n,D,D),dtype=p['E'].dtype)

def outer(x,y):
    return x[:,:,None]*y[:,None,:]

def lookup(k,M):
    return np.einsum('bi,bij->bj',k,M)

def encode(p,ids):
    # All triples, including the question, use the same encoder.
    left,rel,right=np.moveaxis(p['E'][ids],1,0)
    gates=1/(1+np.exp(-(rel@p['G'])))
    a,c,beta=np.moveaxis(gates,1,0)[:,:,None]
    diff=left-right
    z=right+a*diff
    v0=right+c*diff
    k0=z@p['K']
    norm=np.sqrt((k0*k0).sum(1,keepdims=True)+1e-8)
    k=k0/norm
    return k,v0@p['V'],beta,z,(ids,rel,diff,gates,z,v0,k,norm)

def step(p,M,event,additive=False,cache=False):
    k,v,beta,_,ec=encode(p,event)
    err=v if additive else v-lookup(k,M)
    updated=M+outer(k,beta*err)
    return (updated,(ec,k,beta,err,M)) if cache else updated

def read(p,M,q):
    k,_,_,z,ec=encode(p,q)
    inp=np.concatenate([z,lookup(k,M)],axis=1)
    h=np.tanh(inp@p['A'])
    return h@p['B'],(ec,k,inp,h)

def predict(p,ema,M,q):
    rep=read(p,M,q)[0][:,-D:]
    cities=ema[24:48]
    return (2*rep@cities.T-(cities**2).sum(1)).argmax(1)+24

def backward_enc(p,g,cache,dk,dv,db,dz):
    ids,rel,diff,gates,z,v0,k,norm=cache
    dpre=(dk-k*(dk*k).sum(1,keepdims=True))/norm
    g['K']+=z.T@dpre
    g['V']+=v0.T@dv
    dz=dz+dpre@p['K'].T
    dw=dv@p['V'].T
    a,c=gates[:,0:1],gates[:,1:2]
    dg=np.concatenate([(dz*diff).sum(1,keepdims=True),(dw*diff).sum(1,keepdims=True),db],axis=1)
    dr=dg*gates*(1-gates)
    g['G']+=rel.T@dr
    np.add.at(g['E'],ids[:,0],a*dz+c*dw)
    np.add.at(g['E'],ids[:,1],dr@p['G'].T)
    np.add.at(g['E'],ids[:,2],(1-a)*dz+(1-c)*dw)

def loss(p,ema,x,q,target,additive=False):
    # Only training keeps the tape for reverse-mode differentiation.
    M=blank(p,len(q))
    tape=[]
    for event in x.transpose(1,0,2):
        M,t=step(p,M,event,additive,True)
        tape.append(t)
    pred,(ec,k,inp,h)=read(p,M,q)
    err=pred-ema[target].reshape(len(q),-1)
    value=CFG['latent_factor']*(err*err).mean()
    grad={k:np.zeros_like(a) for k,a in p.items()}
    dy=(2*CFG['latent_factor']/err.size)*err
    grad['B']=h.T@dy
    dh=(dy@p['B'].T)*(1-h*h)
    grad['A']=inp.T@dh
    dx=dh@p['A'].T
    dz,dr=dx[:,:D],dx[:,D:]
    dm=outer(k,dr)
    dk=lookup(dr,M.transpose(0,2,1))
    backward_enc(p,grad,ec,dk,np.zeros_like(k),np.zeros_like(k[:,:1]),dz)
    for ec,k,beta,err,M0 in reversed(tape):
        dw=lookup(k,dm)
        dv=beta*dw
        db=(dw*err).sum(1,keepdims=True)
        dk=lookup(beta*err,dm.transpose(0,2,1))
        if not additive:
            dk-=lookup(dv,M0.transpose(0,2,1))
            dm=dm-outer(k,dv)
        backward_enc(p,grad,ec,dk,dv,db,0.)
    return float(value),grad

def checks(batch):
    x,q,t,_=batch
    p={k:v.astype('float64') for k,v in init(1234).items()}
    ema=p['E'].copy()
    rng=np.random.default_rng(2026)
    errors=[]
    for add in [False,True]:
        val,grad=loss(p,ema,x,q,t,add)
        for k,a in grad.items():
            for _ in range(2):
                d=rng.normal(size=a.shape)
                d/=np.linalg.norm(d)
                old=p[k].copy()
                eps=1e-5
                p[k]=old+eps*d
                hi=loss(p,ema,x,q,t,add)[0]
                p[k]=old-eps*d
                lo=loss(p,ema,x,q,t,add)[0]
                p[k]=old
                errors.append(float(abs((hi-lo)/(2*eps)-(a*d).sum())))
    assert max(errors)<1e-7
    return {'n_checks':len(errors),'max_error':max(errors)}
