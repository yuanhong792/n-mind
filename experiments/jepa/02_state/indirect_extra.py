"""Exploratory paired intervention on one event; extra mixed streams."""
from indirect import *
from stories import PS,ordered
def disabled_only_at_visit(p,ema,x,who):
    M=state.blank(p,len(x))
    for row in x.transpose(1,0,2):
        usual=step2(p,M,row)
        skip=step2(p,M,row,False)
        M=np.where((row[:,1]==JOIN)[:,None,None],skip,usual)
    return state.predict(p,ema,M,query(who))

def async_world():
    r=np.random.default_rng(24813)
    n=512
    rows=np.arange(n)
    gid=r.integers(4,size=n)
    people=ordered(r,PS[gid])[:,:3]
    y=ordered(r,LS[gid])[:,:3]
    base=facts(people,y,r.random((n,3))<.5)
    out=[y.copy()]; acts=[]
    for t in range(32):
        i=r.integers(3,size=n); j=(i+r.integers(1,3,size=n))%3
        kind=r.choice([50,51,54],size=n,p=[.4,.2,.4])
        dest=LS[gid,r.integers(6,size=n)]
        update=np.where(kind==JOIN,y[rows,j],np.where(kind==V['去了'],dest,y[rows,i]))
        y[rows,i]=update
        acts.append(np.stack([people[rows,i],kind,np.where(kind==JOIN,people[rows,j],dest)],1))
        out.append(y.copy())
    x=np.concatenate([base,np.stack(acts,1)],1)
    gold=np.stack(out,1)
    assert held(people[:,None,:],gold).all()
    for t in range(33):
        for idx in range(n):
            for j in range(3):
                assert oracle2(x[idx,:t+3],(people[idx,j],))==gold[idx,t,j]
    return people,x,gold

def extra(folder,verify):
    who,a,b,alt,y,z,yalt=construct(np.random.default_rng(META['eval_seed']),1200,True)
    people,x,gold=async_world()
    outcomes=[]
    values=dict(people=people,x=x,gold=gold)
    for seed in CFG['seeds']:
        p,ema=network('indirect',seed,folder)
        v=disabled_only_at_visit(p,ema,a,who[:,0])
        w=disabled_only_at_visit(p,ema,b,who[:,0])
        M=state.blank(p,len(x))
        preds=[]
        for idx,row in enumerate(x.transpose(1,0,2)):
            M=step2(p,M,row)
            if idx>=2:
                preds.append(np.stack([state.predict(p,ema,M,query(person)) for person in people.T],1))
        vals=np.stack(preds,1)
        ok=vals==gold
        values[f'pred_{seed}']=vals
        values[f'cut_{seed}']=np.stack([v,w],1)
        outcomes.append(dict(seed=seed,cut_pairs=int(((v==y[:,0])&(w==z[:,0])).sum()),end3=int(ok[:,-1].all(1).sum()),perfect=int(ok.all((1,2)).sum()),single=int(ok.sum())))
    if verify:
        with np.load(folder/'extra.npz',allow_pickle=False) as f:
            assert all(np.array_equal(v,f[k]) for k,v in values.items())
    else:
        csv_write(folder/'extra.csv',outcomes)
        np.savez_compressed(folder/'extra.npz',**values)
    print(outcomes)
    print('Pooled rates',[(k,round(100*np.mean([r[k]/n for r in outcomes]),4)) for k,n in zip(['cut_pairs','end3','perfect','single'],[1200,512,512,50688])])
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--folder',type=Path,default=ROOT/'results')
    a.add_argument('--verify',action='store_true')
    args=a.parse_args()
    extra(args.folder,args.verify)
