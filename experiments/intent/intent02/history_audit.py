"""Analyze labels by grouping; no fitting or prediction at test time."""
from task import np,SEEDS,collect,load_d
from collections import defaultdict
import json

def analyze(seed):
    base=load_d(seed)
    pools,meta=collect(seed,base)
    # Equal total mass per sampling pool, all epochs, all labels. Row and action
    # tie frequencies need not fit a unique action, so this is a diagnostic.
    summary={}
    for k in [0,1,4]:
        groups=defaultdict(lambda:np.zeros(4))
        for pool in pools:
            for s,g,*rest in pool:
                key=(int(s),int(g),*map(int,rest[4-k:4]))
                groups[key][rest[-1]]+=1/(3*len(pool))
        total=sum(m.sum() for m in groups.values())
        assert abs(total-1)<1e-10
        labels=sum(m.max() for m in groups.values())
        amb=sum(m.sum() for m in groups.values() if (m>0).sum()>1)
        summary[k]=dict(groups=len(groups),max_top_one=labels,ambiguous_mass=amb)
    assert summary[0]['max_top_one']<=summary[1]['max_top_one']+1e-9
    assert summary[1]['max_top_one']<=summary[4]['max_top_one']+1e-9
    return dict(seed=seed,balance='each pool weight 1/3',group_audit=summary)
if __name__=='__main__':
    print(json.dumps([analyze(seed) for seed in SEEDS],indent=2))
