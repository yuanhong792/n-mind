"""Test immediate and delayed success, including a stale-memory ablation."""
from event import observe,choose
from paired import build,W
from task import SEEDS,BASE,load_d,fp
from audit import scores,screen,snapshot
from collections import Counter,defaultdict
import sys,csv,json,io
MODES=('D','veto1','veto4','last_stall','internal','locked')
def advance(b,s,g,world,mode,probe,hist):
    x=s
    mem=0
    path=[s]
    acts=[]
    p,cmd=probe
    for u,a,v in zip(p,cmd,p[1:]): mem=observe(mem,u,a,v,mode)
    for _ in range(6):
        order=scores(b,x,g)
        if mode=='D': a=order[0]
        elif mode.startswith('veto'): a=screen(order,x,hist[-int(mode[-1]):])
        else: a=choose(order,x,mem)
        y=W[world][x][a]
        hist=hist+(a+4*int(y==x),)
        if mode!='locked': mem=observe(mem,x,a,y,mode)
        acts.append('DURL'[a])
        path.append(y)
        x=y
        if x==g: break
    return ''.join(acts),' '.join(map(str,path)),len(acts) if path[-1]==g else 7
def run():
    src=snapshot()
    b={seed:load_d(seed) for seed in SEEDS}
    f0=fp(b.values())
    data=[]
    all_pairs=build()
    for i,(kind,s,g,e,f,r,probe,d,h,L,R) in enumerate(all_pairs):
        if kind!='direct' or d!=3: continue
        for j,(own,edge,alt) in enumerate(((L,e,f),(R,f,e))):
            for seed,table in b.items():
                for mode in MODES:
                    first=[]
                    for label,world in [('static',edge),('switch',alt)]:
                        acts,path,elapsed=advance(table,s,g,world,mode,(own[0],h),own[2])
                        first.append(acts[0])
                        data.append(dict(episode_index=2*i+j,s=s,g=g,original=int(r),probe=probe,side=j,
                            seed=seed,mode=mode,environment=label,edge='-'.join(map(str,world)),
                            actions=acts,path=path,steps_or_7_if_failed=elapsed))
                    assert first[0]==first[1]
    assert len(data)==192*6*2 and f0==fp(b.values()) and snapshot()==src
    results=dict(updates=0,rows=len(data))
    for sub in (False,True):
        out=results['original_subset' if sub else 'all']={}
        for label in ('static','switch'):
            out[label]={}
            for mode in MODES:
                batch=[row['steps_or_7_if_failed'] for row in data if row['mode']==mode and
                       row['environment']==label and (not sub or row['original'])]
                out[label][mode]=dict(n=len(batch),within={k:sum(v<=k for v in batch) for k in (3,4,5,6)})
    stream=io.StringIO()
    w=csv.DictWriter(stream,fieldnames=data[0].keys(),lineterminator='\n')
    w.writeheader()
    w.writerows(data)
    return {'recovery.json':json.dumps(results,indent=2,sort_keys=True)+'\n','recovery.csv':stream.getvalue()}
if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']): sys.exit('python recovery.py [--write]')
    for n,t in run().items():
        if sys.argv[1:]==['--write']: (BASE/n).write_bytes(t.encode())
        else: assert (BASE/n).read_text(encoding='utf-8')==t
    print('2,304 policy rollouts checked. No weight or model changes.')
