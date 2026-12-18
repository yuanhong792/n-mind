"""INTENT-02B. Subset of INTENT-02 simulator and frozen D forward inference.
No optimization or data sampling. Load the saved arrays directly, read only.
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
    with np.load(p/f'{seed}_D.npz',allow_pickle=False) as z:
        arrays=[z[f'arr_{j}'] for j in range(12)]
    for v in arrays: v.setflags(write=False)
    assert sum(v.size for v in arrays)==1492
    net=object.__new__(Probe)
    net.encoder,net.predictor,net.actor=[((a,b),(c,d)) for a,b,c,d in (arrays[i:i+4] for i in (0,4,8))]
    assert fp(net.params())==rec['final']
    raw=np.array([[net.choose(obs(s),obs(g)) for g in states] for s in states])
    assert fp(net.params())==rec['final']
    b=raw-raw.mean(axis=2,keepdims=True)
    b/=np.maximum(abs(b).max(axis=2,keepdims=True),1.)
    assert (b.argmax(-1)==raw.argmax(-1)).all()
    b.setflags(write=False)
    return b

