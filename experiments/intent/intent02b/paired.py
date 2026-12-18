"""Paired environment construction. Exogenous moves, no feedback to a learned policy."""
from task import MOTION,SIM,UNSEEN,EDGES,RESERVED,A,hops
from collections import deque
from functools import lru_cache
M=MOTION.tolist()
W={e:t.tolist() for e,t in SIM.items()}
def scenarios(edges):
    for s,g in UNSEEN:
        es=[tuple(sorted((s,M[s][a]))) for a in A if hops(M[s][a],g,None)==2]
        if len(es)==2 and all(e in edges for e in es): yield s,g,*es

def joint(s,g,e,f,direct,bound=12):
    """Shortest common command sequence, lexicographic tie break down/up/right/left.
    direct: end on a real stall in e but success in f at the same destination s.
    neutral comparison: ignore stall source, demand exactly 3 final equal records.
    """
    P,Q=W[e],W[f]
    initial=(s,s,0,0,-1)
    q=deque([(initial,())])
    vis={initial}
    while q:
        (x,y,balance,mask,delay),h=q.popleft()
        if x==y==s and not balance and mask==3 and delay==(0 if direct else 3):
            return h
        if len(h)>=bound: continue
        for a in A:
            X,Y=P[x][a],Q[y][a]
            if X==g or Y==g: continue
            i,j=int(x==X),int(y==Y)
            m=mask|(i*(x!=M[x][a]))|(2*j*(y!=M[y][a]))
            if direct:
                d=0 if i and not j and M[x][a]!=x and X==Y==s else -1
            else:
                d=0 if i!=j else (-1 if delay<0 else min(4,delay+1))
            p=(X,Y,balance+i-j,m,d)
            if p in vis: continue
            vis.add(p)
            q.append((p,h+(a,)))
    return None

def loop(s,g):
    # Detour to an adjacent boundary on a nonprogress axis. No access to the hidden edge.
    for a in A:
        t=M[s][a]
        if t!=s and M[t][a]==t and hops(t,g,None)==4:
            return {0:(),2:(a,a^1),3:(a,a,a^1),4:(a,a^1,a,a^1)}
    raise AssertionError

def trace(s,g,e,h):
    path=[s]
    symbols=[]
    for a in h:
        x=path[-1]
        t=W[e][x][a]
        assert t!=g
        path.append(t)
        symbols.append('.' if t!=x else ('B' if M[x][a]==x else 'X'))
    assert path[-1]==s and 'X' in symbols
    return tuple(path),''.join(symbols),tuple(a+4*int(v!='.') for a,v in zip(h,symbols))

@lru_cache(None)
def optimal(s,g,e):
    return frozenset(a for a in A if hops(W[e][s][a],g,e)==2)

def build():
    data=[]
    for s,g,e,f in scenarios(EDGES):
        assert len(optimal(s,g,e))==len(optimal(s,g,f))==1
        assert not optimal(s,g,e)&optimal(s,g,f)
        reserved=(e in RESERVED and f in RESERVED)
        def add(kind,probe,d,h):
            L,R=(trace(s,g,E,h) for E in (e,f))
            assert L[1].count('.')==R[1].count('.')
            assert L[2][-1-d]!=R[2][-1-d] and (not d or L[2][-d:]==R[2][-d:])
            assert L[0][-1-d:]==R[0][-1-d:]
            if kind=='direct':
                assert L[1][-1-d]+R[1][-1-d]==('X.' if probe==0 else '.X')
                assert not d or ('X' not in L[1][-d:]+R[1][-d:])
            data.append((kind,s,g,e,f,reserved,probe,d,h,L,R))
        add('unrestricted',-1,3,joint(s,g,e,f,False))
        # Both orientations: a real stall at s and an arrival from the opposite
        # neighbour must each be possible for both goal-progress directions.
        if s//4 not in (1,2) or s%4 not in (1,2): continue
        for probe,(w,v) in enumerate(((e,f),(f,e))):
            seq=joint(s,g,w,v,True)
            assert seq
            for d,h in loop(s,g).items(): add('direct',probe,d,seq+h)
    return data
