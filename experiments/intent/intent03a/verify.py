"""Independent replay using reverse Dijkstra, absolute timestamps and scalar network calls."""
import csv, json, hashlib, gzip, heapq, sys, io
from collections import deque,Counter
from pathlib import Path
from functools import lru_cache
from engine import ROOT, readcsv, source_hashes, save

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

class Reference:
    def __init__(self,m,n):
        self.m=m
        self.n=n
        self.t=0
        self.log=deque(maxlen={'A':0,'B':4,'C':16}.get(m,0))
        self.events={}
    def read(self):
        if self.m in ('A','B','C'):
            return len(self.log),frozenset(e for e,f in dict(self.log).items() if f)
        if self.m=='E':
            return len(self.events),frozenset(e for e,(k,hot) in self.events.items() if hot or self.t-k<4)
        return len(self.events),frozenset(self.events)
    def advance(self,edge,flag):
        self.t+=1
        m=self.m
        if m in ('A','B','C'):
            self.log.append((edge,flag))
            return
        q=self.events
        seen=edge in q
        if m=='E' or m.startswith('F'):
            life=16 if m in ('E','F16') else self.n
            for e in list(q):
                if self.t-q[e][0]>=life:del q[e]
            q.pop(edge,None)
        if not flag:
            q.pop(edge,None)
        elif edge not in q:
            if len(q)==(16 if m=='D16' else 4):
                if m=='E': drop=min(q,key=lambda k:(q[k][1],q[k][0]))
                else: drop=min(q,key=lambda k:q[k][0])
                del q[drop]
            q[edge]=(self.t,seen)

def replay(ref,n,policy,start,g,hidden,flips):
    x=start
    empty=frozenset()
    acts=''
    hits=errors=occupied=changed=active=stale=0
    for f in flips:
        cnt,blocked=ref.read()
        occupied+=cnt
        active+=len(blocked)
        stale+=len(blocked.difference(hidden))
        a,y,e=action(n,g,policy,x,blocked)
        changed+=a!=action(n,g,policy,x,empty)[0]
        acts+='DURL'[a]
        if e in hidden: hits+=1
        else:x=y
        errors+=int(f)
        ref.advance(e,(e in hidden)!=bool(int(f)))
        if x==g:break
    return dict(ok=int(x==g),steps=len(acts),hits=hits,flips=errors,active=active,stale=stale,
                occupied=occupied,changed=changed,actions=acts)

def verify(prefix='',nmaps=128):
    before=source_hashes()
    global scores
    scores=ranking()
    worlds={}
    for w in readcsv(prefix+'worlds.csv'):
        n,i,s,g=map(int,(w['n'],w['case'],w['start'],w['goal']))
        assert abs(s//n-g//n)+abs(s%n-g%n)==n-1
        assert (n,i) not in worlds
        w['flip']=w['flip'].split('|')
        assert len(w['flip'])==9 and all(len(r)==2*n+1 for r in w['flip'])
        for m in 'XY':
            hidden=frozenset(map(int,w[m].split()))
            assert len(hidden)==round(.4*n*(n-1))
            ds=reverse(n,g,hidden)
            assert max(ds)<n*n and ds[s]==int(w['dist'+m])
            w[m]=hidden
        assert w['X']!=w['Y']
        worlds[n,i]=w
    assert len(worlds)==3*nmaps
    total=cold=steps=0
    seen=set()
    for r in readcsv(prefix+'episodes.csv.gz'):
        n,i,j,noise=map(int,(r['n'],r['case'],r['run'],r['noise']))
        policy,seq,m=r['policy'],r['series'],r['mode']
        w=worlds[n,i]
        key=n,i,policy,seq,m,noise
        if j==1:
            assert key not in seen
            seen.add(key)
            ref=Reference(m,n)
            previous=key
            index=0
        assert key==previous and j==index+1
        index=j
        tag=seq[(j-1)//3]
        assert int(r['dist'])==int(w['dist'+tag])
        args=(n,policy,int(w['start']),int(w['goal']),w[tag],w['flip'][j-1] if noise else '0'*int(w['budget']))
        if seq=='XYX' and j in (4,7):
            assert replay(Reference(m,n),*args)['ok']==int(r['cold'])
            cold+=1
        else:assert int(r['cold'])==-1
        z=replay(ref,*args)
        for fld,val in z.items():assert str(val)==r[fld],(r,fld,val)
        steps+=z['steps']
        total+=1
    nmode=6 if not prefix else 8
    assert total==6*nmaps*4*nmode*9==len(seen)*9 and cold==total//9
    assert before==source_hashes()
    results=dict(main_episodes=total,actions=steps,paired_cold_starts=cold,world_pairs=len(worlds),
                 independent_replay=True,neural_updates=0,sources=before,unchanged=True)
    name=prefix+'verified.json'
    if '--write' in sys.argv:save(name,results)
    else:assert results==json.loads((ROOT/name).read_text())
    print(prefix,total,cold,steps,'independent replay OK',flush=True)
if __name__=='__main__':
    if not __debug__:sys.exit('Use default Python assertions')
    verify('extra_' if '--extra' in sys.argv else '')
