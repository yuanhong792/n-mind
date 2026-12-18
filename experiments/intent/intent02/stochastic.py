"""Frozen score-only control: exact probability propagation, no sampled actions."""
from task import (np,SEEDS,UNSEEN,RESERVED,MOTION,SIM,hops,load_d,json)
def probability(b,tau):
    if tau==0: return np.eye(4)[b.argmax(-1)]
    if tau is None: return np.full_like(b,.25)
    p=np.exp((b-b.max(-1,keepdims=True))/tau)
    return p/p.sum(-1,keepdims=True)
def goal_hit(pi,s,g,e,n,reopens):
    # Probability mass indexed by (reopened?,current state). Goal is absorbing.
    dist=np.zeros((2,16))
    dist[0,s]=1.
    x=np.arange(16)
    changed=SIM[e]!=MOTION
    for _ in range(n):
        weights=pi[:,g,:].copy()
        weights[g,:]=0
        cnt=dist[:,:,None]*weights[None,:,:]
        y=np.zeros_like(dist)
        y[:,g]=dist[:,g]
        if reopens:
            np.add.at(y,(changed.astype(int),SIM[e]),cnt[0])
        else:
            np.add.at(y[0],SIM[e],cnt[0])
        np.add.at(y[1],MOTION,cnt[1])
        assert np.isclose(y.sum(),1)
        dist=y
    return float(dist[:,g].sum())
def main():
    cases=[(s,g,e) for e in RESERVED for s,g in UNSEEN if hops(s,g,e)==5]
    assert len(cases)==16
    out=[]
    for tau in (0,.125,.25,.5,1.,None):
        vals=[]
        for seed in SEEDS:
            p=probability(load_d(seed),tau)
            clear=np.mean([goal_hit(p,s,g,None,3,False) for s,g in UNSEEN])
            detour=np.mean([goal_hit(p,s,g,e,6,False) for s,g,e in cases])
            opened=np.mean([goal_hit(p,s,g,e,4,True) for s,g,e in cases])
            assert detour+opened<=1+1e-12
            vals.append([clear,detour,opened])
        if tau==0: assert np.array_equal(vals,[[1,0,1]]*3)
        out.append(dict(score_temperature=tau if tau!=None else 'uniform',
                        mean=np.mean(vals,0).tolist(),by_seed=vals))
    print(json.dumps(dict(scope='frozen stochastic policy, exact finite propagation',updates=0,
           order=['clear_three','permanent_detour_six','temporary_detour_four'],policies=out),indent=2))
if __name__=='__main__': main()
