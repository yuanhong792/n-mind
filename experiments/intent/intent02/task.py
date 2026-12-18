"""INTENT-02. Synthetic simulator, frozen neural policy and train-only trials.
Positions are row-major integers. 0..3 movement codes follow INTENT-01.
The score function alone uses breadth-first search. Never imported as a label.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import json,hashlib
from collections import Counter,deque
from itertools import product
import numpy as np
from source.probe import Probe,obs,moves,step,states,HELD as PAIRS01

BASE=Path(__file__).resolve().parent
SEEDS=(731,947,1201)
S=range(16)
A=range(4)
UNSEEN=tuple((states.index(s),states.index(g)) for s,g in PAIRS01)
TRAIN=tuple((s,g) for s,g in product(S,repeat=2) if s!=g and (s,g) not in UNSEEN)
EDGES=tuple((s,t) for s in S for t in S if s<t and (t==s+4 or (t==s+1 and s//4==t//4)))
RESERVED=tuple([(4*r+c,4*r+c+1) for r,c in enumerate([0,1,2,1])]+
               [(4*r+c,4*r+c+4) for c,r in enumerate([1,2,1,0])])
SEEN=tuple(e for e in EDGES if e not in RESERVED)
VEC=np.array(moves,dtype=np.float64)
POSITION=(np.array(states)-1.5)@VEC.T/1.5
MOTION=np.array([[states.index(step(s,a)) for a in A] for s in states],dtype=np.int64)
assert len(EDGES)==24 and len(set(RESERVED))==8 and len(SEEN)==16 and len(TRAIN)==176
assert len(UNSEEN)==64 and not set(UNSEEN)&set(TRAIN)
def world(edge):
    t=MOTION.copy()
    if edge is not None:
        a,b=edge
        t[a,t[a]==b]=a
        t[b,t[b]==a]=b
    return t
SIM={e:world(e) for e in (None,*EDGES)}
def hops(s,g,edge):
    # Pure scoring function. Never called by collection or optimization.
    todo=deque([(s,0)])
    seen={s}
    while todo:
        x,i=todo.popleft()
        if x==g: return i
        for y in SIM[edge][x]:
            if int(y) not in seen:
                seen.add(int(y)); todo.append((int(y),i+1))
    raise ValueError
def sha(b): return hashlib.sha256(b).hexdigest()
def fp(items): return sha(b''.join(np.ascontiguousarray(v).tobytes() for v in items))
def load_d(seed):
    # Cache only frozen neural forward calls on all input pairs. No environment data.
    p=BASE/'source'
    rec=next(v for v in json.loads((p/'intent01.json').read_text())['trials'] if v['seed']==seed and v['arm']=='D')
    net=Probe(seed)
    with np.load(p/f'{seed}_D.npz',allow_pickle=False) as z:
        for j,v in enumerate(net.params()): v[:]=z[f'arr_{j}']
    assert fp(net.params())==rec['final']
    raw=np.array([[net.choose(obs(s),obs(g)) for g in states] for s in states])
    b=raw-raw.mean(axis=2,keepdims=True)
    b/=np.maximum(abs(b).max(axis=2,keepdims=True),1.)
    assert (b.argmax(-1)==raw.argmax(-1)).all()
    b.setflags(write=False)
    return b

def record(h,s,a,t):
    return h[1:]+(int(a)+4*int(s==t),)
EMPTY=(8,8,8,8)
def collect(seed,b):
    rng=np.random.Generator(np.random.PCG64(seed+20000))
    pools=[[],[],[]]
    counts=Counter()
    frozen=b.argmax(2)
    for e in SEEN:
        env=SIM[e]
        for start,g in TRAIN:
            counts['commands']+=1
            h=EMPTY
            s=start
            normal=[]
            for _ in range(6):
                a=int(frozen[s,g])
                t=int(env[s,a])
                counts['prefix_steps']+=1
                if (s,g) in TRAIN: normal.append((s,g,*h,a))
                h=record(h,s,a,t)
                if t==s: break
                s=t
                if s==g:
                    pools[0].extend(normal)
                    break
            if s==g:
                counts['normal_success']+=1
                continue
            if h[-1]<4:
                counts['timeout_no_stall']+=1
                continue
            counts['stall_contexts']+=1
            # Trial reset to identical observed context. Mix random and base moves.
            n=256
            xs=np.full(n,s,dtype=np.int64)
            acts=rng.integers(0,4,size=(6,n))
            random_mask=rng.random((6,n))<.5
            lengths=np.full(n,7)
            taken=np.zeros((6,n),dtype=np.int64)
            for tick in range(6):
                live=lengths==7
                chosen=np.where(random_mask[tick],acts[tick],frozen[xs,g])
                taken[tick]=chosen
                xs=np.where(live,env[xs,chosen],xs)
                counts['trial_steps']+=int(live.sum())
                lengths[live&(xs==g)]=tick+1
            counts['trials']+=n
            counts['trial_success']+=int((lengths<=6).sum())
            best=int(lengths.min())
            if best>6:
                counts['no_positive']+=1
                continue
            selected=np.flatnonzero(lengths==best)
            counts['tied_best_records']+=len(selected)
            for ix in selected:
                pos=s; old=h
                for j in range(best):
                    a=int(taken[j,ix])
                    t=int(env[pos,a])
                    if (pos,g) in TRAIN: pools[1 if j==0 else 2].append((pos,g,*old,a))
                    else: counts['held_rows_discarded']+=1
                    old=record(old,pos,a,t)
                    pos=t
                assert pos==g
    arrays=[np.asarray(p,dtype='<i8') for p in pools]
    assert counts['commands']==2816 and all(len(p)>0 and p.shape[1]==7 for p in arrays)
    for p in arrays:
        assert all(tuple(pair) in TRAIN for pair in np.unique(p[:,:2],axis=0))
        assert ((p[:,2:6]>=0)&(p[:,2:6]<=8)).all()
        assert ((p[:,-1]>=0)&(p[:,-1]<=3)).all()
    assert (arrays[1][:,5]>=4).all() and (arrays[1][:,5]<8).all()
    return arrays,dict(summary=dict(counts),sizes=[len(p) for p in arrays],fingerprint=fp(arrays))
def batches(pools,seed):
    rng=np.random.Generator(np.random.PCG64(seed+40000))
    for _ in range(128):
        yield np.vstack([p[rng.integers(0,len(p),size=32)] for p in pools])

def baseline_path(s,g,edge,b,mode,temporary=False):
    env=SIM[edge]
    x=s
    failed=set()
    rev=None
    path=[x]
    actions=[]
    first=None
    for i in range(6):
        order=[int(a) for a in np.argsort(-b[x,g],kind='stable')]
        valid=[a for a in order if mode=='D' or (x,a) not in failed]
        if not valid: break
        a=next((a for a in valid if mode!='rules' or a!=rev),valid[0])
        t=int(env[x,a])
        if t==x:
            failed.add((x,a))
            if first is None: first=i
            if temporary: env=MOTION
        else: rev=a^1
        path.append(t); actions.append(a)
        x=t
        if x==g: break
    return path,actions,first
def diagnostic():
    cases=[(s,g,e,hops(s,g,e)) for e in RESERVED for s,g in UNSEEN]
    assert len(cases)==512 and sum(d==5 for _,_,_,d in cases)==16
    assert {d for *_,d in cases}=={3,5}
    report={}
    for seed in SEEDS:
        b=load_d(seed)
        _,info=collect(seed,b)
        data={}
        for mode in ('D','mask','rules'):
            c=Counter()
            for s,g,e,d in cases:
                p,a,k=baseline_path(s,g,e,b,mode)
                t,r,u=baseline_path(s,g,e,b,mode,True)
                c['permanent_all']+=int(p[-1]==g)
                c['temporary_all']+=int(t[-1]==g)
                if d!=5: continue
                assert k==u and k is not None and a[:k+2]==r[:k+2] and p[:k+2]==t[:k+2]
                c['permanent_detour_6']+=int(p[-1]==g)
                c['temporary_detour_4']+=int(g in t[:5])
                c['temporary_detour_6']+=int(t[-1]==g)
                assert (int(p[-1]==g)+int(g in t[:5]))<=1
            data[mode]=dict(c)
        assert data['D']['permanent_detour_6']==0 and data['D']['temporary_detour_4']==16
        report[seed]=dict(samples=info,baselines=data)
    return dict(scope='zero-update diagnostic',cases=len(cases),detours=16,held_edges=RESERVED,seeds=report)
if __name__=='__main__': print(json.dumps(diagnostic(),indent=2))
