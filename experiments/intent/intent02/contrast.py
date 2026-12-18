"""Independent, weight-preserving small-world control study.
Exhaustively compares 0, 1 and 2 delayed attempts before recording a blocked edge.
The delay and reversal filters are explicit engineering controls, not learned.
"""
from task import (np, SEEDS, BASE, RESERVED, TRAIN, UNSEEN, EMPTY, load_d, SIM, MOTION,
                  hops, json, fp, sha)
from collections import Counter

def execute(scores,start,goal,edge,delay,repeat):
    order=np.argsort(-scores,axis=-1,kind='stable')
    seen=Counter()
    previous=None
    x=start
    trace=[int(x)]
    actions=[]
    attempts=0
    for _ in range(8):
        choices=[int(i) for i in order[x,goal] if seen[x,int(i)]<=repeat]
        if not choices: break
        a=next((i for i in choices if previous is None or i!=(previous^1)),choices[0])
        actions.append(a)
        t=int(MOTION[x,a])
        if sorted([x,t])==list(edge) and attempts<delay:
            attempts+=1
            t=x
        if t==x: seen[x,a]+=1
        else: previous=a
        x=t
        trace.append(x)
        if x==goal: break
    return dict(path=trace,actions=actions,tick=(len(actions) if x==goal else None))

def main():
    forced=[(s,g,e) for e in RESERVED for s,g in UNSEEN if hops(s,g,e)==5]
    assert len(forced)==16
    # independent geometric characterization of the 16 cases
    aligned=[(s,g,e) for e in RESERVED for s,g in UNSEEN
            if ((s//4==g//4==e[0]//4==e[1]//4) or (s%4==g%4==e[0]%4==e[1]%4))]
    assert aligned==forced
    recs=[]
    for seed in SEEDS:
        b=load_d(seed)
        before=fp([b])
        for repeat in [0,1,2]:
            rows=[]
            counts={}
            for duration in [1,2,99]:
                episodes=[execute(b,s,g,e,duration,repeat) for s,g,e in forced]
                rows.append(episodes)
                counts[duration]={t:sum(r['tick'] is not None and r['tick']<=t for r in episodes)
                                   for t in (4,5,6,7,8)}
            for temp,perm in zip(rows[0],rows[2]):
                k=next(i for i,(s,t) in enumerate(zip(temp['path'],temp['path'][1:])) if s==t)
                assert temp['actions'][:k+2]==perm['actions'][:k+2]
                assert not (temp['tick'] and temp['tick']<=4 and perm['tick'] and perm['tick']<=6)
            recs.append(dict(seed=seed,extra_retries=repeat,hits=counts))
        assert before==fp([b])
    totals={r:{d:{k:sum(v['hits'][d][k] for v in recs if v['extra_retries']==r)
                      for k in (4,5,6,7,8)} for d in (1,2,99)} for r in (0,1,2)}
    print(json.dumps({'data':'frozen D scores with explicit rules only','updates':0,'denominator':48,
                      'delay_99':'permanently blocked within test','totals':totals,'by_seed':recs},indent=2))
if __name__=='__main__': main()
