"""Post-hoc, separate worlds. Independent pure-Python replay available with --check."""
from core import *
from simulate import factors,life,engine
from validate import action,prediction
import cases
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from itertools import groupby
import numpy as np
EX=('F8','VPR','F16','C16','G8','Gmix','Reset')
def new_worlds():
    old=cases.SEEDS
    try:
        cases.SEEDS=(310034,310035)
        return [r for r in cases.make() if r['n']==16]
    finally:cases.SEEDS=old
def program(w):
    s,g,road,flips=unpack(w)
    grid,methods=engine(16)
    pick=lru_cache(maxsize=16384)(methods['plan'])
    output=[]
    for name,sched in SCHED.items():
        for noise in [0,10]:
            for mode in EX:
                log=deque(maxlen=32)
                mem={}
                for j,tag in enumerate(sched):
                    if mode=='Reset':mem.clear()
                    top=set()
                    seen=set()
                    x=s
                    path=''
                    rep=hits=0
                    for bit in flips[j]:
                        if mode=='C16':
                            ban=frozenset(e for e,v in {v&MASK:v&BLOCK for v in list(log)[-16:]}.items() if v)
                        else:ban=frozenset(mem)
                        a,y,e=pick(x,g,ban)
                        path+=DIRECTIONS[a]
                        stop=e in road[tag]
                        if stop:
                            hits+=1
                            rep+=int(e in seen)
                            seen.add(e)
                        else:x=y
                        flag=stop^(noise==10 and bit=='1')
                        if mode!='C16':
                            mem={k:v-1 for k,v in mem.items() if k!=e and (v>1 or k in top)}
                            if flag:
                                if len(mem)==4:del mem[next(iter(mem))]
                                if mode in ('VPR','Gmix'):lifeval=life('VPR',factors(log,e))
                                else:lifeval=16 if mode=='F16' else 8
                                mem[e]=lifeval
                                if mode in ('G8','Gmix','Reset'):top.add(e)
                        if mode in ('VPR','Gmix','C16'):log.append(e+512*flag)
                        if x==g:break
                    mem={k:v for k,v in mem.items() if v>0}
                    output.append(dict(case=w['case'],schedule=name,noise=noise,arm=mode,trip=j+1,ok=int(x==g),
                                       steps=len(path),hits=hits,repeat_hits=rep,actions=path))
    return output
def replay(data):
    w,rows=data
    s,g,road,flips=unpack(w)
    for r in rows:
        j=int(r['trip'])-1
        mode=r['arm']
        if j==0:
            t=0;history=[];alive={}
        if mode=='Reset':alive={}
        x=s
        events=[]
        hidden=road[SCHED[r['schedule']][j]]
        assert 1<=len(r['actions'])<=33
        for k,ch in enumerate(r['actions']):
            if mode=='C16':avoid=frozenset(e for e,f in dict(history[-16:]).items() if f)
            else:
                expired=[e for e,(end,start) in alive.items() if end<=t and not (mode in ('G8','Gmix','Reset') and start==j)]
                for e in expired:del alive[e]
                avoid=frozenset(alive)
            a,y,e=action(16,g,'plan',x,avoid)
            assert x!=g and ch=='DURL'[a]
            stop=e in hidden
            if stop:events.append(e)
            else:x=y
            f=stop!=(r['noise']=='10' and flips[j][k]=='1')
            t+=1
            if mode!='C16':
                # A record used on its final decision frees the slot before insertion.
                for edge,(end,start) in list(alive.items()):
                    if end<=t and not (mode in ('G8','Gmix','Reset') and start==j):
                        del alive[edge]
                alive.pop(e,None)
                if f:
                    ttl=prediction(history[-32:],e,{'Gmix':'VPR','G8':'F8','Reset':'F32'}.get(mode,mode))
                    if len(alive)>=4:alive.pop(next(iter(alive)))
                    alive[e]=(t+ttl,j)
            history.append((e,f))
        assert x==g or len(r['actions'])==33
        assert [int(r[f]) for f in ['ok','steps','hits','repeat_hits']]==[int(x==g),len(r['actions']),len(events),len(events)-len(set(events))]
    return len(rows)
def summarize(write):
    arms=defaultdict(lambda:np.zeros((128,12,4),int))
    for r in readcsv('extra_episodes.csv.gz'):
        key=r['schedule'],int(r['noise']),r['arm']
        arms[key][int(r['case']),int(r['trip'])-1]=[int(r[z]) for z in ('ok','hits','repeat_hits','steps')]
    idx=np.random.default_rng(310033).integers(0,128,(2000,128))
    out=[];pairs=[]
    for name in SCHED:
        for pc in (0,10):
            for m in EX:
                a=arms[name,pc,m]
                f=a[:,[3,6,9],:]
                out.append(dict(schedule=name,noise=pc,arm=m,success=int(f[:,:,0].sum()),total=384,
                                hits=int(f[:,:,1].sum()),repeat_hits=int(f[:,:,2].sum()),steps=int(f[:,:,3].sum()),
                                full_success=int(a[:,:,0].sum()),full_total=1536))
            for m,b in [('Gmix','VPR'),('G8','F8'),('Gmix','G8'),('VPR','F8'),('Reset','Gmix'),('Gmix','C16'),('Gmix','F16'),('Reset','C16')]:
                d=(arms[name,pc,m]-arms[name,pc,b])[:,[3,6,9],0]
                scores=d.mean(1)*100
                lo,hi=np.quantile(scores[idx].mean(1),[.025,.975])
                pairs.append(dict(schedule=name,noise=pc,left=m,right=b,wins=int((d>0).sum()),losses=int((d<0).sum()),
                                  delta=round(float(scores.mean()),4),low=round(float(lo),4),high=round(float(hi),4)))
    for name,rows in [('extra_summary.csv',out),('extra_pairs.csv',pairs)]:
        if write:csvfile(name,rows)
        else:assert list(readcsv(name))==[{k:str(v) for k,v in r.items()} for r in rows]
def main():
    ww=new_worlds()
    assert not cases.keys(ww)&cases.keys(readcsv('worlds.csv'))
    write='--write' in sys.argv
    if write:
        csvfile('extra_worlds.csv',ww)
        with ProcessPoolExecutor(max_workers=3) as pool:
            csvfile('extra_episodes.csv.gz',[x for a in pool.map(program,ww) for x in a])
    assert list(readcsv('extra_worlds.csv'))==[{k:str(v) for k,v in row.items()} for row in ww]
    grouped=groupby(readcsv('extra_episodes.csv.gz'),key=lambda r:int(r['case']))
    jobs=[(ww[i],list(rows)) for i,rows in grouped]
    with ProcessPoolExecutor(max_workers=3) as pool:
        count=sum(pool.map(replay,jobs))
    assert count==128*3*2*7*12
    summarize(write)
    print('Supplemental replay OK',count)
if __name__=='__main__':
    if not __debug__:sys.exit('Enable assertions')
    main()
