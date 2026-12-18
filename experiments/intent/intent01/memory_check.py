"""Unregistered follow-up, fixed weights. No learning. External action filtering.
Ablate masking a stalled move and suppressing immediate reversal within episode.
The response uses only action history and equality of consecutive observations.
"""
from challenge import EDGES,move,shortest
from run import OUT,fp
from probe import Probe,obs,HELD,states
from itertools import product
from collections import Counter
import json,numpy as np

def walk(order,s,g,edge,remember,no_reverse):
    failed=set()
    reverse=None
    path=[s]
    choices=[]
    for turn in range(6):
        legal=[a for a in order[s,g] if not remember or (s,a) not in failed]
        if not legal: break
        a=next((a for a in legal if not no_reverse or a!=reverse),legal[0])
        choices.append(a)
        t=move(s,a,edge)
        if t==s:
            if remember: failed.add((s,a))
        else:
            reverse=a^1 # paired opposite commands, a hand-coded action prior
        s=t
        path.append(s)
        if s==g: break
    return path,choices

def main():
    report=json.loads((OUT/'report.json').read_text())
    obstacles=[(s,g,e,shortest(s,g,e)) for s,g in HELD for e in EDGES]
    assert len(obstacles)==1536 and set(d for *_,d in obstacles)=={3,5}
    records=[]
    for r in report['trials']:
        if r['arm']!='D': continue
        seed=r['seed']
        net=Probe(seed)
        with np.load(OUT/f'{seed}_D.npz',allow_pickle=False) as w:
            for j,p in enumerate(net.params()): p[:]=w[f'arr_{j}']
        assert fp(net.params())==r['final']
        order={(s,g):[int(a) for a in np.argsort(-net.choose(obs(s),obs(g)),kind='stable')] for s,g in product(states,repeat=2)}
        for remember,no_reverse in product((False,True),repeat=2):
            counts=Counter()
            for s,g,e,d in obstacles:
                p,actions=walk(order,s,g,e,remember,no_reverse)
                counts['all']+=int(g in p)
                counts['need_detour' if d==5 else 'three_still_possible']+=int(g in p)
            if not remember: assert counts['all']==1344 and counts['need_detour']==0
            example=walk(order,(0,0),(0,3),((0,1),(0,2)),remember,no_reverse)
            records.append(dict(seed=seed,stall_mask=remember,avoid_reverse=no_reverse,six_step_hits=dict(counts),example=example))
        assert fp(net.params())==r['final']
    print(json.dumps(dict(scope='external, hand-coded action filter on fixed D weights. NOT neural learning',
            trials=records,updates=0,denominators=dict(all=1536,need_detour=48,three_still_possible=1488)),indent=2))
if __name__=='__main__': main()
