"""Train V2 and baselines. The five V1 originals are evaluated separately."""
from run import *
from stories import PG,LG,CITIES
import state,model
PRO=json.loads((ROOT/'protocol.json').read_text(encoding='utf8'))
ARMS=PRO['arms']

def modified(base):
    r=np.random.default_rng(6374)
    for x,q,t,w in base:
        if x.shape[1]==3:
            yield x,q,t,w
            continue
        x=x.copy()
        b=len(x)
        rows=np.arange(b)
        who=x[:,3,0]
        x[:,3,1]=V['去了']
        x[:,5,0]=who
        x[:,5,1]=V['去了']
        # Pick a fresh place from training-allowed pairs. No repeats in a story.
        score=r.random((b,24))
        score[PG[who,None]==LG[None,:]]=-1
        loc=np.maximum(x[:,:5,0],x[:,:5,2])
        score[rows[:,None],loc-24]=-1
        x[:,5,2]=score.argmax(1)+24
        # Half of queries ask the mover. Others cover both bystanders.
        first=np.minimum(x[:,:3,0],x[:,:3,2])
        other=first[first!=who[:,None]].reshape(b,2)
        who_q=other[rows,r.integers(2,size=b)]
        ix=r.permutation(b)[:b//2]
        who_q[ix]=who[ix]
        q=stories.query(who_q)
        answer=np.array([reference(a,c) for a,c in zip(x,q)])
        t=goal(who_q,answer)
        w=t.copy()
        for group in range(4):
            ids=np.flatnonzero(PG[who_q]==group)
            w[ids,2]=t[r.permutation(ids),2]
        yield x,q,t,w

import stories
def prep():
    base=list(train_batches())
    repeat=list(modified(base))
    return base,repeat

def train_one(job):
    arm,seed,folder=job
    base,repeat=prep()
    data=base if arm=='state_original' else repeat
    v1=arm=='v1_repeat'
    p=model.init(seed) if v1 else state.init(seed)
    p.pop('C',None)
    ema=p['E'].copy()
    m,v=({k:np.zeros_like(a) for k,a in p.items()} for _ in range(2))
    trace=[]
    start=time.perf_counter()
    if arm!='untrained':
        for i,(x,q,t,w) in enumerate(data,1):
            if v1:
                value,g=model.objective(p,ema,x,q,t,w,'jepa')
            else:
                value,g=state.loss(p,ema,x,q,w if arm=='wrong_repeat' else t,arm=='sum_repeat')
            assert np.isfinite(value)
            model.optimize(p,ema,g,m,v,i)
            trace.append(value)
    secs=round(time.perf_counter()-start,3)
    name=arm+'_'+str(seed)
    num=sum(x.size for x in p.values())
    assert num<=PRO['max_parameters']
    np.savez_compressed(folder/'weights'/(name+'.npz'),ema=ema,**p)
    write(folder/'losses'/(name+'.json'),trace)
    row=dict(arm=arm,seed=seed,params=num,steps=len(trace),seconds=secs,last_loss=trace[-1] if trace else None)
    print(row,flush=True)
    return row

def main():
    import multiprocessing as mp
    a=argparse.ArgumentParser()
    a.add_argument('--folder',type=Path,default=ROOT/'repeat')
    a.add_argument('--jobs',type=int,default=2)
    args=a.parse_args()
    folder=args.folder
    folder.mkdir(parents=True,exist_ok=False)
    (folder/'weights').mkdir()
    (folder/'losses').mkdir()
    base,repeat=prep()
    check=dict(original=audit(base,dict(tests())),repeat=audit(repeat,dict(tests())),
               delta_and_additive_gradients=state.checks(repeat[1]))
    write(folder/'checks.json',check)
    print(check,flush=True)
    jobs=[(a,s,folder) for s in CFG['seeds'] for a in ARMS[1:]]
    with mp.get_context('spawn').Pool(args.jobs) as pool:
        out=pool.map(train_one,jobs,chunksize=1)
    csv_write(folder/'log.csv',out)
if __name__=='__main__':
    main()
