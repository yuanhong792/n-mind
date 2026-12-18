"""INTENT-02B, deterministic simulation and diagnostics only. No fit or training."""
from task import (SEEDS,UNSEEN,RESERVED,EDGES,A,BASE,load_d,fp,hops,sha,states)
from paired import build,M,W,optimal
from collections import defaultdict,Counter
from functools import lru_cache
from pathlib import Path
from itertools import product
import io,csv,json,sys

DIR='DURL'
def snapshot():
    return {p.name:sha(p.read_bytes()) for p in sorted((BASE/'source').glob('*')) if p.is_file()}

def man(s,g):
    return sum(abs(a-b) for a,b in zip(states[s],states[g]))
def one_move(x,g,last):
    # Geometric comparator. Uses coordinates, fixed outer boundary, and last record only.
    opts=[a for a in A if M[x][a]!=x]
    if last is not None:
        if last<4: opts=[a for a in opts if a!=(last^1)]
        else: opts=[a for a in opts if a//2!=(last-4)//2]
    return min(opts,key=lambda a: man(M[x][a],g))
def play(s,g,e,temporary=False):
    last=None
    env=W[e]
    path=[s]
    for tick in range(6):
        a=one_move(s,g,last)
        t=env[s][a]
        path.append(t)
        if t==g: break
        last=a+4*int(t==s)
        if temporary and t==s: env=M
        s=t
    return path
def classic(edges):
    c=Counter()
    paths=[]
    for e,(s,g) in product(edges,UNSEEN):
        dist=hops(s,g,e)
        p=play(s,g,e)
        q=play(s,g,e,True)
        c['episodes']+=1
        c['static_6']+=int(p[-1]==g)
        c['static_3']+=int(g in p[:4])
        if dist==5:
            c['must_detour']+=1
            c['detour_static_6']+=int(p[-1]==g)
            c['detour_temporary_4']+=int(g in q[:5])
            c['detour_temporary_6']+=int(q[-1]==g)
            paths.append(dict(s=s,g=g,edge=e,static=p,temporary=q))
    return dict(counts=dict(c),required_paths=paths)

def rewind(s,history):
    # Recover only past moves from a known endpoint, with no edge or opponent input.
    x=s
    for code in reversed(history):
        a=code%4
        start=x if code>=4 else M[x][a^1]
        assert code>=4 or x!=start
        yield start,a,x
        x=start
@lru_cache(None)
def possible(s,hist):
    # Independent diagnostic. Start of the truncated history is unspecified.
    transitions=tuple(rewind(s,hist))
    return tuple(e for e in EDGES if all(W[e][x][a]==y for x,a,y in transitions))
def certain(s,g,hist):
    opts=set(A)
    for e in possible(s,hist): opts.intersection_update(optimal(s,g,e))
    return len(opts)==1
def screen(order,s,hist):
    # External rule. Never reads the goal, a map of blocked edges or a target action.
    veto={a for x,a,y in rewind(s,hist) if x==s==y}
    return next((a for a in order if a not in veto),order[0])
def scores(table,s,g):
    return tuple(sorted(A,key=lambda a:-table[s,g,a]))

def audit(rows,tables):
    counts=Counter()
    bins=defaultdict(lambda:defaultdict(Counter))
    details=[]
    grouped={}
    for kind,s,g,e,f,r,probe,d,h,L,R in rows:
        counts['pairs']+=1
        for mode in ('D','veto1','veto4','swap4'):
            for seed in SEEDS: grouped[mode,seed]=[]
        for j,(own,other,edge) in enumerate(((L,R,e),(R,L,f))):
            path,mark,codes=own
            ans=next(iter(optimal(s,g,edge)))
            counts['cases']+=1
            counts['true_block_in_last4']+=int('X' in mark[-4:])
            counts['true_block_at_difference']+=int(mark[-d-1]=='X')
            for k in (0,1,2,3,4,5,len(h)+99):
                hist=codes[-k:] if k else ()
                name='full' if k>99 else str(k)
                bins[name][s,g,hist][ans]+=1
                assert edge in possible(s,hist)
                counts['certain_'+name]+=int(certain(s,g,hist))
            for key,signal in [('commands',h),('flags4',tuple(t>=4 for t in codes[-4:])),
                               ('total_stalls',sum(t>=4 for t in codes))]:
                bins[key][s,g,signal][ans]+=1
            rec=dict(kind=kind,s=s,g=g,original_edges=int(r),probe=probe,delay=d,
                     side=j,edge='-'.join(map(str,edge)),commands=''.join(DIR[a] for a in h),
                     path=' '.join(map(str,path)),observations=mark,
                     last4=' '.join(map(str,codes[-4:])),answer=DIR[ans],
                     possible_edges4=len(possible(s,codes[-4:])),certain4=int(certain(s,g,codes[-4:])))
            for seed,table in tables.items():
                order=scores(table,s,g)
                for mode,act in [('D',order[0]),('veto1',screen(order,s,codes[-1:])),
                                 ('veto4',screen(order,s,codes[-4:])),
                                 ('swap4',screen(order,s,other[2][-4:]))]:
                    rec[f'{mode}_{seed}']=DIR[act]
                    grouped[mode,seed].append(int(act==ans))
            details.append(rec)
        for (mode,seed),vals in grouped.items():
            counts[f'{mode}_{seed}_ok']+=sum(vals)
            counts[f'{mode}_{seed}_both']+=int(all(vals))
    ceiling={k:sum(max(z.values()) for z in group.values()) for k,group in bins.items()}
    return dict(counts=dict(counts),label_ceiling=ceiling), details

def run():
    before=snapshot()
    b={seed:load_d(seed) for seed in SEEDS}
    f0=fp(b.values())
    results=dict(experiment='INTENT-02B',updates=0,source_hashes=before,
                 clear=classic((None,)),original=classic(RESERVED),extended=classic(EDGES))
    assert results['clear']['counts']['static_3']==64
    assert results['original']['counts']['must_detour']==16
    assert results['extended']['counts']['must_detour']==48
    rows=build()
    results['paired']={}
    episodes=[]
    for original,scope in ((False,'all'),(True,'original_subset')):
        stats=results['paired'][scope]={}
        for kind,ds in [('direct',[0,2,3,4]),('unrestricted',[3])]:
            for d in ds:
                batch=[i for i in rows if i[0]==kind and i[7]==d and (not original or i[5])]
                report,traces=audit(batch,b)
                stats[kind+str(d)]=report
                if not original: episodes.extend(traces)
                c=report['counts']; n=c['cases']; cap=report['label_ceiling']
                for k in range(6): assert cap[str(k)]==n//2 if k<=d else cap[str(k)]==n
                assert cap['commands']==cap['total_stalls']==n//2
                if kind=='direct':
                    if d>=2: assert cap['flags4']==n//2
                    assert c['certain_4']==(n//2 if d<4 else 0)
                assert all(c[f'D_{seed}_ok']==n//2 for seed in SEEDS)
    assert f0==fp(b.values()) and before==snapshot()
    assert len(episodes)==352
    results['weights_unchanged']=True
    results['scores_unchanged']=True
    # Keep one shared episode order across the three exports.
    index={(v['kind'],v['s'],v['g'],v['probe'],v['delay'],v['side']):v for v in episodes}
    assert len(index)==len(episodes)
    episodes=[index[t,s,g,p,d,j] for t,s,g,_,_,_,p,d,*_ in rows for j in (0,1)]
    for i,v in enumerate(episodes): v['episode_index']=i
    stream=io.StringIO()
    out=csv.DictWriter(stream,fieldnames=episodes[0].keys(),lineterminator='\n')
    out.writeheader()
    out.writerows(episodes)
    return {'audit.json':json.dumps(results,sort_keys=True,indent=2)+'\n','episodes.csv':stream.getvalue()}

if __name__=='__main__':
    if not __debug__: sys.exit('Run with normal assertions')
    if sys.argv[1:] not in ([],['--write']): sys.exit('python audit.py [--write]')
    for name,content in run().items():
        if sys.argv[1:]==['--write']: (BASE/name).write_bytes(content.encode('utf-8'))
        else: assert (BASE/name).read_text(encoding='utf-8')==content
    print('INTENT-02B | 352 histories | frozen D x 3 | 0 updates | all checks passed')
