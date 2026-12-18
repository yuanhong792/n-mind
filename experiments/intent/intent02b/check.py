"""Recompute moves, distances, frozen action scores and counterexamples independently.
Only the Python standard library and NumPy are required. This script only reads files
unless --write is supplied (rebuilds counterfactuals.csv and check.json).
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
from collections import Counter,defaultdict
from itertools import product
import json,csv,io,sys,hashlib
import numpy as np
B=Path(__file__).resolve().parent
D={'D':4,'U':-4,'R':1,'L':-1}
V=range(16)
def adjacent(x,y):
    return y in V and abs(x//4-y//4)+abs(x%4-y%4)==1
E=[(x,y) for x in V for y in V if x<y and adjacent(x,y)]
def move(x,a,edge):
    y=x+D[a]
    if not adjacent(x,y): return x,'B'
    if (min(x,y),max(x,y))==edge: return x,'X'
    return y,'.'
def replay(x,cmd,edge):
    path=[x]
    flags=''
    for a in cmd:
        x,z=move(x,a,edge)
        path.append(x)
        flags+=z
    return path,flags
def valid(x,goal,edge):
    return {a for a,b,c in product(D,repeat=3) if replay(x,a+b+c,edge)[0][-1]==goal}
def frozen(seed):
    with np.load(B/'source'/f'{seed}_D.npz',allow_pickle=False) as raw:
        W=[raw[f'arr_{i}'] for i in range(12)]
    assert sum(x.size for x in W)==1492
    Y=np.eye(4)[[x//4 for x in V]]
    X=np.concatenate([Y,np.eye(4)[[x%4 for x in V]]],axis=1)
    Z=np.tanh(X@W[0]+W[1])@W[2]+W[3]
    A=np.broadcast_to(Z[:,None,:],(16,16,8))
    gap=Z[None,:,:]-A
    H=np.concatenate([A,gap,A*gap],axis=2)
    return np.tanh(H@W[8]+W[9])@W[10]+W[11]
def independent_choice(mode,log,s,g,raw,pre):
    ranking=sorted(D,key=lambda a:-raw[s,g,list(D).index(a)])
    banned=set()
    if mode.startswith('veto'):
        for x,a,y in log[-int(mode[-1]):]:
            if x==s==y: banned.add(a)
    elif mode!='D':
        prior=log[:pre] if mode=='locked' else log
        for x,a,y in reversed(prior):
            if x!=y: continue
            if not adjacent(x,x+D[a]):
                if mode=='last_stall': break
                continue
            edge={x,x+D[a]}
            banned={u for u in D if {s,s+D[u]}==edge}
            break
    return next((a for a in ranking if a not in banned),ranking[0])
def verify_rollouts(cases,tables):
    raw=json.loads((B/'recovery.json').read_text())
    with open(B/'recovery.csv',encoding='utf8') as f: rows=list(csv.DictReader(f))
    assert len(rows)==2304
    keys=set()
    for r in rows:
        i=int(r['episode_index'])
        which=r['environment']
        source=cases[i]
        assert source['kind']=='direct' and source['delay']=='3'
        s,g=int(source['s']),int(source['g'])
        mode,seed=r['mode'],r['seed']
        keys.add((i,which,mode,seed))
        assert r['original']==source['original_edges']
        assert r['edge']==cases[i if which=='static' else i^1]['edge']
        e=tuple(map(int,r['edge'].split('-')))
        p=list(map(int,source['path'].split()))
        h=list(zip(p,source['commands'],p[1:]))
        length=len(h)
        path=[s]
        assert 1<=len(r['actions'])<=6
        for a in r['actions']:
            assert s!=g and a==independent_choice(mode,h,s,g,tables[seed],length)
            y=move(s,a,e)[0]
            h.append((s,a,y))
            s=y
            path.append(y)
        assert path==list(map(int,r['path'].split()))
        assert s==g or len(path)==7
        assert int(r['steps_or_7_if_failed'])==(len(path)-1 if s==g else 7)
    assert len(keys)==len(rows)
    for scope in ['all','original_subset']:
        for label in ('static','switch'):
            for m,t in raw[scope][label].items():
                ns=[int(r['steps_or_7_if_failed']) for r in rows if r['mode']==m and r['environment']==label and
                    (scope=='all' or r['original']=='1')]
                assert t['n']==len(ns)
                for lim,n in t['within'].items(): assert sum(d<=int(lim) for d in ns)==n
    with open(B/'event.csv',encoding='utf8') as f: events=list(csv.DictReader(f))
    assert len(events)==len(cases)*3
    for i,r in enumerate(events):
        src=cases[i//3]
        alt=cases[(i//3)^1]
        p=list(map(int,src['path'].split()))
        h=list(zip(p,src['commands'],p[1:]))
        for m in ('D','veto1','veto4','last_stall','internal'):
            a=independent_choice(m,h,int(src['s']),int(src['g']),tables[r['seed']],len(h))
            assert list(D).index(a)==int(r[m])
        assert list(D).index(src['answer'])==int(r['static_target'])
        assert list(D).index(alt['answer'])==int(r['switch_target'])
    return len(rows),len(events)

def run():
    data=json.loads((B/'audit.json').read_text())
    for name,h in data['source_hashes'].items():
        assert hashlib.sha256((B/'source'/name).read_bytes()).hexdigest()==h
    with open(B/'episodes.csv',encoding='utf-8') as f: cases=list(csv.DictReader(f))
    tables={str(i):frozen(i) for i in (731,947,1201)}
    assert all(int(v['episode_index'])==i for i,v in enumerate(cases))
    split=Counter()
    twin=[]
    assert len(cases)==352
    for first,second in zip(cases[::2],cases[1::2]):
        s,g=int(first['s']),int(first['g'])
        assert first['s']==second['s'] and first['g']==second['g']
        cmd=first['commands']
        assert cmd==second['commands'] and first['answer']!=second['answer']
        d=int(first['delay'])
        assert first['observations'].count('.')==second['observations'].count('.')
        assert [i for i,(u,v) in enumerate(zip(first['observations'],second['observations'])) if (u=='.')!=(v=='.')][-1]==len(cmd)-1-d
        for own,alt in ((first,second),(second,first)):
            e=tuple(map(int,own['edge'].split('-')))
            f=tuple(map(int,alt['edge'].split('-')))
            path,flags=replay(s,cmd,e)
            assert path==list(map(int,own['path'].split())) and flags==own['observations']
            assert s==path[-1] and g not in path
            assert valid(s,g,e)=={own['answer']}
            compatible=[w for w in E if replay(path[-5],cmd[-4:],w)[0]==path[-5:]]
            assert e in compatible and len(compatible)==int(own['possible_edges4'])
            main=own['kind']=='direct' and d==3
            if main and own['certain4']=='0':
                # Use exactly the same four commands from exactly the same location.
                # Retain all observed states, flip only the hidden edge.
                assert f in compatible
                assert valid(s,g,f)=={alt['answer']}
                assert path[-5:]==replay(path[-5],cmd[-4:],f)[0]
                twin.append(dict(start4=path[-5],position=s,goal=g,commands4=cmd[-4:],
                             path4=' '.join(map(str,path[-5:])),edge_A=own['edge'],
                             edge_B=alt['edge'],answer_A=own['answer'],answer_B=alt['answer']))
            if main and own['certain4']=='1': assert compatible==[e]
            for seed,t in tables.items():
                rank=sorted(D,key=lambda a:-t[s,g,list(D).index(a)])
                assert own['D_'+seed]==rank[0]
                for k,r,tag in [(1,own,'veto1'),(4,own,'veto4'),(4,alt,'swap4')]:
                    pos=list(map(int,r['path'].split()))
                    rejected={cmd[j] for j in range(len(cmd)-k,len(cmd)) if pos[j]==pos[j+1]==s}
                    act=next(a for a in rank if a not in rejected)
                    assert act==own[tag+'_'+seed]
                if main:
                    group='certain' if own['certain4']=='1' else 'ambiguous'
                    split[group+'_cases']+=1
                    split[group+'_correct']+=int(own['veto4_'+seed]==own['answer'])
    assert len(twin)==32
    assert len({(r['goal'],r['path4'],r['commands4']) for r in twin})==32
    out=io.StringIO()
    w=csv.DictWriter(out,fieldnames=twin[0].keys(),lineterminator='\n')
    w.writeheader();w.writerows(twin)
    nroll,nevent=verify_rollouts(cases,tables)
    stats=dict(rollouts=nroll,event_rows=nevent,episodes=len(cases),direct_delay3=dict(split),twin_pairs=len(twin),
               twin_cases=len(twin)*2,identical_last_four=True,disjoint_answers=True,updates=0)
    return {'counterfactuals.csv':out.getvalue(),'check.json':json.dumps(stats,indent=2,sort_keys=True)+'\n'}
if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']): sys.exit('python check.py [--write]')
    for n,t in run().items():
        if sys.argv[1:]==['--write']: (B/n).write_bytes(t.encode())
        else: assert (B/n).read_text(encoding='utf-8')==t
    print('Independent replay and counterfactuals verified. Zero updates.')
