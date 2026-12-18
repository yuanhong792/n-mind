"""Pure external memory comparator. Uses a known 4x4 outer boundary and undirected edges.
The controller never receives the true hidden edge. One integer code lives for one episode.
"""
from paired import M,W,build,optimal
from task import SEEDS,EDGES,RESERVED,UNSEEN,BASE,load_d,hops,fp
from audit import scores,screen,snapshot
from collections import Counter
from itertools import product
import sys,csv,json,io
CODE={e:i for i,e in enumerate(EDGES,1)}
def channel(x,a):
    return CODE.get(tuple(sorted((x,M[x][a]))),0)
def observe(state,x,a,y,mode):
    if x!=y: return state
    hit=channel(x,a)
    return hit if hit or mode=='last_stall' else state

def choose(order,s,code):
    if not code: return order[0]
    return next(a for a in order if channel(s,a)!=code)

def play(table,s,g,e,mode,temp):
    mem=0
    env=W[e]
    for tick in range(1,7):
        a=choose(scores(table,s,g),s,mem)
        y=env[s][a]
        if y==g: return tick
        mem=observe(mem,s,a,y,mode)
        if temp and s==y: env=M
        s=y
    return 7

def run():
    source=snapshot()
    table={seed:load_d(seed) for seed in SEEDS}
    start=fp(table.values())
    results=dict(memory_codes_including_empty=1+len(CODE),updates=0)
    episodes=[]
    for kind,s,g,e,f,r,probe,d,h,L,R in build():
        for j,(own,edge,alt) in enumerate(((L,e,f),(R,f,e))):
            path,markers,hist=own
            mem={'last_stall':0,'internal':0}
            for x,a,y in zip(path,h,path[1:]):
                for key in mem: mem[key]=observe(mem[key],x,a,y,key)
            # Test generator guarantees that both hidden obstacles were probed.
            assert mem['internal']==CODE[edge]
            fixed=next(iter(optimal(s,g,edge)))
            changed=next(iter(optimal(s,g,alt)))
            assert fixed!=changed
            for seed,b in table.items():
                order=scores(b,s,g)
                answers=dict(D=order[0],veto1=screen(order,s,hist[-1:]),veto4=screen(order,s,hist[-4:]))
                for name,code in mem.items(): answers[name]=choose(order,s,code)
                rec=dict(test=kind+str(d),s=s,g=g,original=int(r),probe=probe,side=j,seed=seed,
                         static_target=fixed,switch_target=changed,**mem_as_codes(mem),**answers)
                episodes.append(rec)
    for subset in (False,True):
        out=results['original_subset' if subset else 'all']={}
        for test in sorted(set(i['test'] for i in episodes)):
            batch=[r for r in episodes if r['test']==test and (not subset or r['original'])]
            totals=out[test]=dict(cases=len(batch))
            for label in ('static_target','switch_target'):
                totals[label]={m:sum(q[label]==q[m] for q in batch) for m in answers}
    results['original_unprompted']={}
    for mode in mem:
        counts=Counter()
        for b in table.values():
            for s,g in UNSEEN:
                counts['clear_3']+=int(play(b,s,g,None,mode,False)<=3)
                for e in RESERVED:
                    n=play(b,s,g,e,mode,False)
                    counts['static_6']+=int(n<=6)
                    if hops(s,g,e)==5:
                        counts['must_static_6']+=int(n<=6)
                        counts['must_temporary_4']+=int(play(b,s,g,e,mode,True)<=4)
                        counts['must_temporary_6']+=int(play(b,s,g,e,mode,True)<=6)
        results['original_unprompted'][mode]=dict(counts)
    assert source==snapshot() and start==fp(table.values())
    stream=io.StringIO()
    csvout=csv.DictWriter(stream,fieldnames=episodes[0].keys(),lineterminator='\n')
    csvout.writeheader()
    csvout.writerows(episodes)
    return {'event.json':json.dumps(results,indent=2,sort_keys=True)+'\n','event.csv':stream.getvalue()}
def mem_as_codes(mem): return {k+'_code':v for k,v in mem.items()}
if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']): sys.exit('python event.py [--write]')
    for n,t in run().items():
        if sys.argv[1:]==['--write']: (BASE/n).write_bytes(t.encode())
        else: assert (BASE/n).read_text(encoding='utf-8')==t
    print('One stored channel. Zero updates. Static and switched outcomes checked.')
