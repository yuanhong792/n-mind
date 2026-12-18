"""Read-only dry run of a tiny, weight-sharing, goal-conditioned controller.
Dependency: NumPy >=1.24. No training, remote services, model checkpoint or optimizer.
A preflight on synthetic states only. The symbolic solver in audit.py is never imported.
"""
from itertools import product, combinations
from pathlib import Path
import json
import numpy as np

states=tuple(product(range(4), repeat=2))
moves=((1,0),(-1,0),(0,1),(0,-1))
def step(s,a):
    return tuple(max(0,min(3,j+k)) for j,k in zip(s,moves[a]))
def distance(s,g):
    return sum(abs(x-y) for x,y in zip(s,g))
def obs(s):
    # Two one-hot categories. This discloses factorization, not distances.
    x=np.zeros(8,dtype=np.float64)
    x[s[0]]=x[4+s[1]]=1.
    return x

# Distances are only used by the external benchmark to create the splits and score.
HELD=tuple((s,g) for s,g in product(states,repeat=2) if distance(s,g)==3)
def progress(s,g):
    return {a for a in range(4) if distance(step(s,a),g)<distance(s,g)}
PAIRS=tuple((s,g,h) for s in states for g,h in combinations([y for x,y in HELD if x==s],2)
            if not progress(s,g)&progress(s,h))

def pool():
    # Full path dependency is split as a unit. Pass only designated pairs to the model.
    # Goal pairs of distance 3 never appear on either training call.
    for s in states:
        for seq in product(range(4),repeat=6):
            t=s
            observed=[]
            for a in seq:
                u=step(t,a)
                observed.append((t,a,u))
                t=u
            g=t
            if g==s or (s,g) in HELD:
                continue
            # First action after the last return to the initial state.
            clean=next(a for x,a,y in reversed(observed) if x==s)
            yield (s,g),seq[0],clean,observed

class Probe:
    def __init__(self,seed):
        generator=np.random.Generator(np.random.PCG64(seed))
        def layer(n,m):
            return generator.normal(0, np.sqrt(2/(n+m)),(n,m)),np.zeros(m)
        self.encoder=(layer(8,16),layer(16,8))
        self.predictor=(layer(12,24),layer(24,8))
        self.actor=(layer(24,24),layer(24,4))
    def params(self):
        return [p for module in (self.encoder,self.predictor,self.actor) for layer in module for p in layer]
    @staticmethod
    def forward(module,x):
        (A,b),(C,d)=module
        return np.tanh(x@A+b)@C+d
    def encode(self,x):
        return self.forward(self.encoder,x)
    def choose(self,x,goal):
        z=self.encode(x)
        diff=self.encode(goal)-z
        return self.forward(self.actor,np.concatenate((z,diff,z*diff),axis=-1))
    def predict(self,x,a):
        return self.forward(self.predictor,np.concatenate((self.encode(x),np.eye(4)[a]),axis=-1))

def score(controller):
    # Fixed controller gets arrays only. No mapping, legal actions or distance.
    good=both=change=fast=late=0
    first={}
    for s,g in HELD:
        t=s
        for i in range(6):
            a=controller(obs(t),obs(g))
            if i==0:
                first[s,g]=a
                good+=int(a in progress(s,g))
            t=step(t,a)
            if t==g:
                fast+=int(i<3)
                late+=1
                break
    for s,g,h in PAIRS:
        a,b=first[s,g],first[s,h]
        change+=int(a!=b)
        both+=int(a in progress(s,g) and b in progress(s,h))
    return dict(progress_first=good,reach_within_three=fast,reach_within_six=late,
                switched=change,paired_both_progress=both)

def main():
    if not __debug__: raise SystemExit('Use default assertion settings.')
    table=set()
    N=0
    for pair,raw,clean,observed in pool():
        table.add(pair)
        s,g=pair
        assert observed[0][1]==raw and step(s,clean)!=s
        assert all((x,y) not in HELD for x,_,y in observed)
        N+=1
    assert table.isdisjoint(HELD)
    assert len(table)+len(HELD)==16*15
    assert N==46080 and len(HELD)==64 and PAIRS
    net=Probe(1951)
    before=[p.copy() for p in net.params()]
    params=sum(p.size for p in before)
    assert params==1492
    x=np.stack([obs(s) for s,_ in HELD])
    g=np.stack([obs(g) for _,g in HELD])
    assert net.choose(x,g).shape==(len(HELD),4)
    f=net.predict(x,np.arange(len(HELD))%4)
    assert f.shape==(len(HELD),8) and np.isfinite(f).all()
    fresh=score(lambda x,y:int(net.choose(x,y).argmax()))
    blind=score(lambda x,y:int(net.choose(x,np.zeros_like(y)).argmax()))
    assert blind['switched']==blind['paired_both_progress']==0
    assert fresh['paired_both_progress']<=fresh['switched']
    # Scorer-only positive control, never used to create training labels.
    def check_metric(x,g):
        a,b=int(x[:4].argmax()),int(x[4:].argmax())
        c,d=int(g[:4].argmax()),int(g[4:].argmax())
        return 0 if a<c else (1 if a>c else (2 if b<d else 3))
    oracle=score(check_metric)
    assert oracle['reach_within_three']==len(HELD)
    assert oracle['paired_both_progress']==len(PAIRS)
    assert all(np.array_equal(p,q) for p,q in zip(before,net.params()))
    record=dict(scope='development smoke test only; NOT a trained N-MIND result',
                network_seed=1951,parameters=params,updates=0,weights_unchanged=True,
                path_count=N,eligible_pairs=len(table),held_pairs=len(HELD),
                conflicting_goal_pairs=len(PAIRS),untrained_probe=fresh,
                untrained_without_goal=blind,scorer_only_positive_control=oracle,
                numpy_version=np.__version__)
    print(json.dumps(record,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
