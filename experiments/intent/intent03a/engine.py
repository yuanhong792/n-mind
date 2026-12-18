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
SEED=20261218
NMAP=128
SHAPES=(4,8,16)
MODELS=(731,947,1201)
CAP={'A':0,'B':4,'C':16,'D':4,'E':4,'D16':16}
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
def stored(mode):
    buf=array('H',[0])*(4 if mode.startswith('F') else CAP[mode])
    assert buf.itemsize==2
    return buf
def mask(mode,buf):
    if mode=='A': return frozenset()
    if mode in ('B','C'):
        status={v&MASK:bool(v&BLOCK) for v in buf if v}
        return frozenset(e for e,q in status.items() if q)
    if mode.startswith('F'):
        return frozenset(v&MASK for v in buf if v)
    if mode=='E':
        return frozenset(v&MASK for v in buf if v and (v&CONF or (v>>9&AGE)>12))
    return frozenset(v for v in buf if v)
def record(mode,buf,e,flag):
    # e is the public edge attempted. The only outcome signal here is the report.
    if mode=='A': return
    if mode in ('B','C'):
        buf[:-1]=buf[1:]
        buf[-1]=e|(BLOCK if flag else 0)
        return
    if mode.startswith('F'):
        life=int(mode[1:])
        kept=[v-512 for v in buf if v and v&MASK!=e and (v>>9)>1]
        if flag:
            kept.append((life<<9)|e)
        kept=kept[-4:]
        buf[:]=array('H',[0]*(4-len(kept))+kept)
        return
    if mode!='E':
        if not flag:
            if e in buf: buf[buf.index(e)]=0
        elif e not in buf:
            # Compact gaps, maintaining chronological order.
            kept=[v for v in buf if v]
            kept.append(e)
            if len(kept)>len(buf): kept.pop(0)
            buf[:]=array('H',[0]*(len(buf)-len(kept))+kept)
        return
    seen=False
    kept=[]
    for v in buf:
        if not v: continue
        if v&MASK==e:
            seen=True
        elif (v>>9&AGE)>1:
            kept.append(v-512)
    if flag:
        if len(kept)==4:
            k=next((i for i,v in enumerate(kept) if not v&CONF),0)
            kept.pop(k)
        kept.append(e|(16<<9)|(CONF if seen else 0))
    buf[:]=array('H',[0]*(4-len(kept))+kept)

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

def worlds(master=SEED):
    for n in SHAPES:
        grid=Grid(n)
        for i in range(NMAP):
            rng=random.Random(master*100000+n*1000+i)
            s,g=rng.choice(grid.pairs)
            x=grid.sample(rng)
            y=grid.sample(rng)
            while y==x: y=grid.sample(rng)
            flip=tuple(''.join('1' if rng.random()<.10 else '0' for _ in range(grid.budget)) for _ in range(9))
            yield dict(n=n,case=i,start=s,goal=g,budget=grid.budget,
                       X=' '.join(map(str,sorted(x))),Y=' '.join(map(str,sorted(y))),
                       distX=grid.hops(s,g,x),distY=grid.hops(s,g,y),flip='|'.join(flip))

def unpack(w):
    return (int(w['start']),int(w['goal']),{l:frozenset(map(int,w[l].split())) for l in 'XY'},w['flip'].split('|'))

def run_episode(pick,mode,buf,start,g,hidden,noise,extras=True,sample=None):
    acts=[]
    x=start
    stale=active=hits=changes=err=occupied=0
    for bit in noise:
        blocked=mask(mode,buf)
        a,y,e=pick(x,g,blocked)
        stop=e in hidden
        flag=stop^(bit=='1')
        if sample is not None: sample(x,g,buf,e,flag)
        if extras:
            hits+=stop
            err+=bit=='1'
            occupied+=sum(v!=0 for v in buf)
            if blocked:
                active+=len(blocked)
                stale+=len(blocked-hidden)
                changes+=a!=pick(x,g,frozenset())[0]
        record(mode,buf,e,flag)
        if not stop:x=y
        acts.append(DIRECTIONS[a])
        if x==g: break
    return dict(ok=int(x==g),steps=len(acts),hits=hits,flips=err,active=active,stale=stale,
                occupied=occupied,changed=changes,actions=''.join(acts))

def simulate(extra=False,pathout=True):
    before=source_hashes()
    rankings=frozen_rankings()
    prefix='extra_' if extra else ''
    modes=list(CAP)+(['F16','Fn'] if extra else [])
    cases=list(worlds(SEED+int(extra)))
    if extra:
        def keys(rows):
            return {tuple(str(w[t]) for t in ['n','start','goal','X','Y']) for w in rows}
        assert keys(cases).isdisjoint(keys(readcsv('worlds.csv')))
    if pathout:csvfile(prefix+'worlds.csv',cases)
    rows=[]
    for n in SHAPES:
        grid=Grid(n)
        strategies={'plan':grid.plan}
        if n==4:
            strategies.update({str(i):rank_policy(grid,r) for i,r in rankings.items()})
        for w in cases:
            if w['n']!=n:continue
            s,g,road,flips=unpack(w)
            for policy,func in strategies.items():
                pick=lru_cache(maxsize=8192)(func)
                for noise in (0,10):
                    for label in modes:
                        mode=('F'+str(n)) if label=='Fn' else label
                        for series in ('XXX','XYX'):
                            buf=stored(mode)
                            for r in range(9):
                                l=series[r//3]
                                vector=flips[r] if noise else '0'*grid.budget
                                cold=-1
                                if series=='XYX' and r in (3,6):
                                    cold=run_episode(pick,mode,stored(mode),s,g,road[l],vector,False)['ok']
                                out=run_episode(pick,mode,buf,s,g,road[l],vector)
                                rows.append(dict(policy=policy,n=n,case=w['case'],series=series,noise=noise,
                                                 mode=label,run=r+1,dist=w['dist'+l],cold=cold,**out))
                pick.cache_clear()
        print(n,len(rows),'episodes',flush=True)
    assert len(rows)==2*len(SHAPES)*NMAP*4*len(modes)*9
    assert before==source_hashes()
    if pathout: csvfile(prefix+'episodes.csv.gz',rows)
    return rows
if __name__=='__main__':
    if not __debug__:sys.exit('Use normal Python with assertions.')
    simulate(extra='--extra' in sys.argv)
