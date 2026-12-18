"""Programmed policies only. Simulation data are never passed to the planner."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import csv, json, hashlib, random, sys, io, gzip
from array import array
from collections import deque
from functools import lru_cache
from heapq import heappush, heappop
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SEEDS=(310031,310032)
NMAP=128
SHAPES=(4,8,16)
MODELS=(731,947,1201)
ARMS=('F8','V','P','R','VP','VR','PR','VPR','F4','F16','F32','Fn','C16','C32')
SCHED={'static':'X'*12,'slow':'XXXYYYXXXYYY','fast':'XY'*6}
DIRECTIONS='DURL'
MASK=511
BLOCK=512
CONF=16384
AGE=31
def sha(data): return hashlib.sha256(data).hexdigest()
def source_hashes():
    return {p.name:sha(p.read_bytes()) for p in (ROOT/'source').glob('*') if p.is_file()}
def save(name,obj):
    (ROOT/name).write_text(json.dumps(obj,indent=2,sort_keys=True,ensure_ascii=False)+'\n',encoding='utf8')
def csvfile(name,rows):
    text=io.StringIO()
    writer=csv.DictWriter(text,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader(); writer.writerows(rows)
    raw=text.getvalue().encode()
    if name.endswith('.gz'): raw=gzip.compress(raw,compresslevel=6,mtime=0)
    (ROOT/name).write_bytes(raw)
def readcsv(name):
    with (gzip.open if name.endswith('.gz') else open)(ROOT/name,'rt',encoding='utf8') as f:
        yield from csv.DictReader(f)
class Grid:
    def __init__(self,n):
        self.n=n
        self.size=n*n
        self.edges=[]
        self.neigh=[]
        codes={}
        for s in range(n*n):
            row=[]
            i,j=divmod(s,n)
            for a,(u,v) in enumerate(((1,0),(-1,0),(0,1),(0,-1))):
                if 0<=i+u<n and 0<=j+v<n:
                    t=s+n*u+v
                    k=min(s,t),max(s,t)
                    if k not in codes:
                        self.edges.append(k)
                        codes[k]=len(self.edges)
                    row.append((a,t,codes[k]))
            self.neigh.append(tuple(row))
        assert len(self.edges)==2*n*(n-1)<=MASK
        self.pairs=[(s,t) for s in range(self.size) for t in range(self.size) if self.dist(s,t)==n-1]
        self.budget=2*(n-1)+3
        self.h={g:[self.dist(s,g) for s in range(self.size)] for g in range(self.size)}
    def dist(self,s,t):
        return abs(s//self.n-t//self.n)+abs(s%self.n-t%self.n)
    def hops(self,s,g,hidden):
        todo=deque([(s,0)])
        seen={s}
        while todo:
            x,d=todo.popleft()
            for _,y,e in self.neigh[x]:
                if e in hidden or y in seen: continue
                if y==g:return d+1
                seen.add(y)
                todo.append((y,d+1))
        return -1
    def sample(self,rng):
        ids=list(range(1,len(self.edges)+1))
        rng.shuffle(ids)
        hidden=set()
        for e in ids:
            hidden.add(e)
            s,t=self.edges[e-1]
            if self.hops(s,t,hidden)<0: hidden.remove(e)
            if len(hidden)==round(.2*len(ids)):return frozenset(hidden)
        raise ValueError
    def plan(self,s,g,blocked):
        # Geometric A*: penalty dominates any difference in simple path lengths.
        h=self.h[g]
        costs={s:(0,-1)}
        heap=[(h[s],-1,0,s)]
        while heap:
            _,first,neg,x=heappop(heap)
            if costs[x]!=(-neg,first):continue
            if x==g:return self.neigh[s][first]
            for i,(_,y,e) in enumerate(self.neigh[x]):
                cost=1-neg+(self.size if e in blocked else 0)
                f=i if first<0 else first
                if y in costs and costs[y]<=(cost,f):continue
                costs[y]=cost,f
                heappush(heap,(cost+h[y],f,-cost,y))
        raise AssertionError

def frozen_rankings():
    # Direct inference only. Scores cached for all 16 x 16 inputs, never refitted.
    import numpy as np
    root=ROOT/'source'
    meta=json.loads((root/'intent01.json').read_text())
    ranked={}
    for seed in MODELS:
        expected=next(t['final'] for t in meta['trials'] if t['seed']==seed and t['arm']=='D')
        with np.load(root/f'{seed}_D.npz',allow_pickle=False) as z:
            a=[z[f'arr_{i}'] for i in range(12)]
        assert sum(x.size for x in a)==1492 and sha(b''.join(x.tobytes() for x in a))==expected
        for x in a: x.setflags(write=False)
        inputs=np.hstack([np.eye(4)[np.arange(16)//4],np.eye(4)[np.arange(16)%4]])
        z=np.tanh(inputs@a[0]+a[1])@a[2]+a[3]
        start=np.broadcast_to(z[:,None,:],(16,16,8))
        diff=z[None,:,:]-start
        emb=np.concatenate((start,diff,start*diff),axis=-1)
        actions=np.tanh(emb@a[8]+a[9])@a[10]+a[11]
        ranked[seed]=(-actions).argsort(axis=-1,kind='stable').argsort(axis=-1).tolist()
        assert sha(b''.join(x.tobytes() for x in a))==expected
    return ranked
def rank_policy(grid,ranks):
    def decide(s,g,blocked):
        ranks_here=ranks[s][g]
        return min(grid.neigh[s],key=lambda row:(row[2] in blocked,ranks_here[row[0]]))
    return decide

def unpack(w):
    return (int(w['start']),int(w['goal']),{l:frozenset(map(int,w[l].split())) for l in 'XY'},w['flip'].split('|'))

