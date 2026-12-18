"""Independent replay using reverse Dijkstra, absolute timestamps and scalar network calls."""
import csv, json, hashlib, gzip, heapq, sys, io
from collections import deque,Counter
from pathlib import Path
from functools import lru_cache
from core import ROOT, readcsv, source_hashes, save, ARMS, SCHED, sha

def ranking():
    import numpy as np
    rows=json.loads((ROOT/'source/intent01.json').read_text())['trials']
    scores={}
    for r in rows:
        if r['arm']!='D':continue
        with np.load(ROOT/'source'/f"{r['seed']}_D.npz",allow_pickle=False) as data:
            p=tuple(data[f'arr_{i}'] for i in range(12))
        assert hashlib.sha256(b''.join(a.tobytes() for a in p)).hexdigest()==r['final']
        def enc(s):
            x=np.zeros(8)
            x[s//4]=x[s%4+4]=1.
            return np.tanh(x@p[0]+p[1])@p[2]+p[3]
        for s in range(16):
            for t in range(16):
                x=enc(s)
                y=enc(t)-x
                logits=np.tanh(np.r_[x,y,x*y]@p[8]+p[9])@p[10]+p[11]
                scores[str(r['seed']),s,t]=tuple(-float(a) for a in logits)
    return scores

@lru_cache(None)
def geometry(n):
    graph=[]
    edges={}
    for x in range(n*n):
        adj=[]
        for a,delta in enumerate([n,-n,1,-1]):
            t=x+delta
            if not 0<=t<n*n or abs(x%n-t%n)+abs(x//n-t//n)!=1:continue
            code=edges.setdefault(frozenset((x,t)),len(edges)+1)
            adj.append((a,t,code))
        graph.append(adj)
    return graph

@lru_cache(maxsize=8192)
def reverse(n,g,mask):
    graph=geometry(n)
    d=[10**9]*(n*n)
    d[g]=0
    heap=[(0,g)]
    while heap:
        v,y=heapq.heappop(heap)
        if d[y]!=v:continue
        for _,x,e in graph[y]:
            nv=v+1+(n*n if e in mask else 0)
            if d[x]>nv:
                d[x]=nv
                heapq.heappush(heap,(nv,x))
    return tuple(d)
@lru_cache(maxsize=65536)
def action(n,g,policy,x,blocked):
    graph=geometry(n)
    if policy=='plan':
        d=reverse(n,g,blocked)
        return min(graph[x],key=lambda row:(d[row[1]]+n*n*(row[2] in blocked),row[0]))
    return min(graph[x],key=lambda row:(row[2] in blocked,scores[policy,x,g][row[0]],row[0]))

from itertools import groupby
from concurrent.futures import ProcessPoolExecutor
from cases import make

def prediction(history,e,arm):
    if arm.startswith('F'):return int(arm[1:])
    counts={}
    for edge,f in history:counts.setdefault(edge,[]).append(f)
    target=counts.pop(e,[])
    length=8
    if 'V' in arm:
        a=sum(len(v)-1 for v in counts.values())
        b=sum(sum(x!=y for x,y in zip(v,v[1:])) for v in counts.values())
        if a>=4 and b/a<=.125:length*=2
        if a>=4 and b/a>=1/3:length/=2
    if 'P' in arm:
        prob=(1+sum(target))/(2+len(target))
        if 1-prob>.5:length/=2
    if 'R' in arm:
        for i in reversed(target[-2:]):
            if not i:break
            length*=2
    return int(max(2,min(32,length)))

def init():
    global scores
    scores=ranking()

def check(req):
    w,rows=req
    n=int(w['n'])
    s,g=int(w['start']),int(w['goal'])
    walls={l:frozenset(map(int,w[l].split())) for l in 'XY'}
    for l,e in walls.items():
        d=reverse(n,g,e)
        assert max(d)<n*n and d[s]==int(w['dist'+l])
    flips=w['flip'].split('|')
    assert len(flips)==12
    steps=nr=checks=0
    groups=set()
    base={}
    for r in rows:
        pol,m,sch,no=r['policy'],r['arm'],r['schedule'],int(r['noise'])
        key=pol,m,sch,no
        j=int(r['trip'])
        if j==1:
            previous=key
            assert key not in groups
            groups.add(key)
            history=deque(maxlen=int(m[1:]) if m.startswith('C') else 32)
            live={}
            t=0
            last=0
        assert previous==key and j==last+1
        last=j
        x=s
        h=walls[SCHED[sch][j-1]]
        active=stale=hits=errors=0
        exps=''
        for k,letter in enumerate(r['actions']):
            assert x!=g
            if m.startswith('C'):
                active_edges=frozenset(e for e,f in dict(history).items() if f)
            else:
                active_edges=frozenset(live)
            a,y,e=action(n,g,pol,x,active_edges)
            assert letter=='DURL'[a],(w['case'],r,k,x,a,active_edges)
            t+=1
            active+=len(active_edges)
            stale+=len(active_edges-h)
            fail=e in h
            if fail:hits+=1
            else:x=y
            flip=(no==10 and flips[j-1][k]=='1')
            errors+=int(flip)
            flag=fail!=flip
            if not m.startswith('C'):
                for item in list(live):
                    if live[item]<=t or item==e:del live[item]
                if flag:
                    ttl=prediction(history,e,m if m!='Fn' else 'F'+str(n))
                    checks+=1
                    exps+=str({2:1,4:2,8:3,16:4,32:5}[ttl])
                    if len(live)==4:del live[next(iter(live))]
                    live[e]=t+ttl
            history.append((e,flag))
        assert len(r['actions'])<=int(w['budget']) and (x==g or len(r['actions'])==int(w['budget']))
        assert [int(r[f]) for f in ['ok','steps','hits','flips','active','stale']]==[int(x==g),len(r['actions']),hits,errors,active,stale]
        assert exps==r['exponents']
        tag=(sch,no,pol,j)
        if m=='F'+str(n):base[tag]=r['actions']
        if m=='Fn':assert r['actions']==base[tag]
        steps+=len(r['actions']); nr+=1
    assert len(groups)==(4 if n==4 else 1)*len(ARMS)*6 and nr==12*len(groups)
    return nr,steps,checks

def packages(ww):
    parts=groupby(readcsv('episodes.csv.gz'),key=lambda r:(int(r['n']),int(r['case'])))
    for w,(key,recs) in zip(ww,parts,strict=True):
        assert key==(int(w['n']),int(w['case']))
        yield w,list(recs)
def main():
    record=json.loads((ROOT/'run.json').read_text())
    assert record['sources']==source_hashes()
    assert record['worlds']==sha((ROOT/'worlds.csv').read_bytes())
    assert record['protocol']==sha((ROOT/'protocol.md').read_bytes())
    with gzip.open(ROOT/'episodes.csv.gz','rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==record['episodes_sha256_uncompressed']
    ww=list(readcsv('worlds.csv'))
    assert ww==[{k:str(v) for k,v in w.items()} for w in make()]
    with ProcessPoolExecutor(max_workers=3,initializer=init) as pool:
        zs=list(pool.map(check,packages(ww)))
    totals=list(map(sum,zip(*zs)))
    assert totals[0]==774144 and source_hashes()==record['sources']
    info=dict(world_pairs=len(zs),episodes=totals[0],actions=totals[1],lifetimes_checked=totals[2],
              network_updates=0,independent_replay=True)
    if '--write' in sys.argv:save('validation.json',info)
    else:assert info==json.loads((ROOT/'validation.json').read_text())
    print(info)
if __name__=='__main__':
    if not __debug__:sys.exit('Enable assertions')
    main()
