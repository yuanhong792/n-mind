"""An event with NO city word. Read an address from the running state before writing.
Only the synthetic data generator and oracle know the semantics of the extra token.
"""
from probes import *
from stories import WORDS
JOIN=len(WORDS)
WORDS2=WORDS+['投奔']
CN2=np.array(WORDS2)
META=json.loads((ROOT/'indirect_design.json').read_text(encoding='utf8'))

def init2(seed):
    p=state.init(seed)
    rng=np.random.default_rng(seed+104)
    p['E']=np.vstack((p['E'],rng.normal(size=(1,32)).astype('float32')))
    p['U']=rng.normal(scale=.03,size=(32,1)).astype('float32')
    return p

def step2(p,M,event,enable=True,cache=False):
    k,v,b,z,ec=state.encode(p,event)
    _,rel,_,_,_,u,_,_=ec
    raw=u@p['K']
    norm=np.sqrt((raw*raw).sum(1,keepdims=True)+1.e-8)
    source=raw/norm
    gate=1/(1+np.exp(-(rel@p['U']))) if enable else np.zeros_like(b)
    external=state.lookup(source,M)
    error=(1-gate)*v+gate*external-state.lookup(k,M)
    after=M+state.outer(k,b*error)
    return (after,(ec,k,v,b,source,norm,gate,external,error,M)) if cache else after

def loss2(p,ema,x,q,target,enable=True):
    M=state.blank(p,len(q))
    tape=[]
    for row in x.transpose(1,0,2):
        M,t=step2(p,M,row,enable,True)
        tape.append(t)
    y,(ec,k,inp,h)=state.read(p,M,q)
    err=y-ema[target].reshape(len(q),-1)
    val=2*(err**2).mean()
    grad={k:np.zeros_like(a) for k,a in p.items()}
    dy=(4/err.size)*err
    grad['B']=h.T@dy
    dh=(dy@p['B'].T)*(1-h*h)
    grad['A']=inp.T@dh
    dx=dh@p['A'].T
    dz,dr=dx[:,:32],dx[:,32:]
    dm=state.outer(k,dr)
    dk=state.lookup(dr,M.transpose(0,2,1))
    state.backward_enc(p,grad,ec,dk,np.zeros_like(k),np.zeros_like(k[:,:1]),dz)
    for ec,k,v,b,source,norm,gate,external,error,prev in reversed(tape):
        ids,rel,diff,gates,_,u,_,_=ec
        back=state.lookup(k,dm)
        db=(back*error).sum(1,keepdims=True)
        de=b*back
        dk=state.lookup(b*error,dm.transpose(0,2,1))-state.lookup(de,prev.transpose(0,2,1))
        dv=(1-gate)*de
        dlookup=gate*de
        dm=dm-state.outer(k,de)+state.outer(source,dlookup)
        state.backward_enc(p,grad,ec,dk,dv,db,0.)
        dg=(de*(external-v)).sum(1,keepdims=True)*gate*(1-gate)
        grad['U']+=rel.T@dg
        ds=state.lookup(dlookup,prev.transpose(0,2,1))
        dpre=(ds-source*(ds*source).sum(1,keepdims=True))/norm
        grad['K']+=u.T@dpre
        du=dpre@p['K'].T
        c=gates[:,1:2]
        dc=(du*diff).sum(1,keepdims=True)*c*(1-c)
        grad['G'][:,1:2]+=rel.T@dc
        np.add.at(grad['E'],ids[:,0],c*du)
        np.add.at(grad['E'],ids[:,2],(1-c)*du)
        np.add.at(grad['E'],ids[:,1],dg@p['U'].T+dc@p['G'][:,1:2].T)
    return float(val),grad

def oracle2(x,q):
    d={}
    for l,r,h in x:
        if r==JOIN: d[l]=d[h]
        elif r==V['住着']: d[h]=l
        elif r!=V['想去']: d[l]=h
    return d[q[0]]

def construct(r,b,novel):
    p,l,rev,m,o=make(r,b,novel)
    base=arrange(facts(p,l[:,0],rev),o[:,0])
    join=np.stack([p[:,0],np.full(b,JOIN),p[:,1]],1)
    move=updates(p[:,1],l[:,1,1],np.ones(b,dtype=bool))
    noise=updates(p[:,2],l[:,1,2],m[:,0,2])
    ea=np.stack([join,move,noise],1)
    # Position of distractor varies; the two focal events exchange positions.
    flip=np.argmin(o[:,1],1)>np.argmax(o[:,1]==1,1)
    order=o[:,1].copy()
    order[flip]=np.array([1,0,2])[order[flip]]
    ev=arrange(ea,order)
    ev2=arrange(ea[:,[1,0,2]],order)
    taken=np.where(m[:,0,2],l[:,1,2],l[:,0,2])
    y=np.stack([l[:,0,1],l[:,1,1],taken],1)
    y2=y.copy()
    y2[:,0]=l[:,1,1]
    a=np.concatenate([base,ev],1)
    b2=np.concatenate([base,ev2],1)
    alt=np.concatenate([arrange(facts(p,l[:,0,[1,0,2]],rev),o[:,0]),ev],1)
    yalt=y.copy()
    yalt[:,0]=l[:,0,0]
    for x,expect in ((a,y),(b2,y2),(alt,yalt)):
        assert np.all(held(p,expect)==novel)
        assert np.all(held(p[:,0],l[:,0,1])==novel)
    return p,a,b2,alt,y,y2,yalt

def batches2():
    r=np.random.default_rng(META['seed'])
    for step,(x,q,t,_) in enumerate(train_batches()):
        if step%4 in (1,2):
            n=len(q)
            p,a,b,_,y,z,_=construct(r,n,False)
            first=r.random(n)<.5
            x=np.where(first[:,None,None],a,b)
            j=r.choice(3,size=n,p=[.6,.2,.2])
            rows=np.arange(n)
            who=p[rows,j]
            q=query(who)
            t=goal(who,np.where(first[:,None],y,z)[rows,j])
        yield x,q,t

def audit2(data):
    seen=set()
    for x,q,t in data:
        assert not held(q[:,0],t[:,2]).any()
        for row,person,correct in zip(x,q,t[:,2]):
            assert oracle2(row,person)==correct
            for a,v,b in row:
                if v==JOIN:
                    assert PG[a]==PG[b]
                else:
                    u,w=min(a,b),max(a,b)
                    assert PG[u]!=LG[w-24]
                    seen.add((u,w))
    p={k:v.astype('float64') for k,v in init2(312).items()}
    ema=p['E'].copy()
    checks=[]
    rng=np.random.default_rng(1001)
    for enabled in [True,False]:
        _,gr=loss2(p,ema,*data[1],enabled)
        for key,gg in gr.items():
            v=rng.normal(size=gg.shape)
            v/=np.linalg.norm(v)
            eps=1.e-5
            a=p[key].copy()
            p[key]=a+eps*v
            hi=loss2(p,ema,*data[1],enabled)[0]
            p[key]=a-eps*v
            lo=loss2(p,ema,*data[1],enabled)[0]
            p[key]=a
            checks.append(float(abs((gg*v).sum()-(hi-lo)/(2*eps))))
    assert max(checks)<1.e-7 and len(seen)==432
    return dict(train_pairs=len(seen),tests=len(checks),worst_error=max(checks))

def train2(args):
    arm,seed,folder=args
    data=list(batches2())
    p=init2(seed)
    ema=p['E'].copy()
    m,v=({k:np.zeros_like(a) for k,a in p.items()} for _ in range(2))
    trace=[]
    for i,(x,q,t) in enumerate(data,1):
        val,g=loss2(p,ema,x,q,t,arm=='indirect')
        assert np.isfinite(val)
        model.optimize(p,ema,g,m,v,i)
        trace.append(val)
    np.savez_compressed(folder/'weights'/f'{arm}_{seed}.npz',ema=ema,**p)
    write(folder/'losses'/f'{arm}_{seed}.json',trace)
    print(arm,seed,trace[-1],flush=True)

def execute2(p,ema,x,people,enabled):
    M=state.blank(p,len(x))
    for step in x.transpose(1,0,2):
        M=step2(p,M,step,enabled)
    return np.stack([state.predict(p,ema,M,query(u)) for u in people.T],axis=1)

def assess2(folder,verify):
    pids,a,b,alt,y,z,yalt=construct(np.random.default_rng(META['eval_seed']),1200,True)
    for x,expected in ((a,y),(b,z),(alt,yalt)):
        for j in range(3):
            assert all(oracle2(row,person)==correct for row,person,correct in zip(x,query(pids[:,j]),expected[:,j]))
    raw=dict(people=pids,a=a,b=b,alt=alt,y=y,z=z,yalt=yalt)
    rows=[]
    for arm in ['indirect','no_read','gate_off']:
        for s in CFG['seeds']:
            p,ema=network('indirect' if arm=='gate_off' else arm,s,folder)
            A,B,C=[execute2(p,ema,x,pids,arm=='indirect') for x in (a,b,alt)]
            raw[f'{arm}_{s}']=np.stack([A,B,C],1)
            i=A==y; j=B==z; k=C==yalt
            scores=dict(arm=arm,seed=s,n=len(i),before=int(i[:,0].sum()),after=int(j[:,0].sum()),
                both=int((i[:,0]&j[:,0]).sum()),all_six=int((i&j).all(1).sum()),
                suffix_pair=int((i[:,0]&k[:,0]).sum()),all_suffix=int((i&k).all(1).sum()))
            for w in [48,49,50,51,54]:
                scores[WORDS2[w]]=float(1/(1+np.exp(-(p['E'][w]@p['U'][...,0])))) if arm=='indirect' else 0.
            print(scores,flush=True)
            rows.append(scores)
    if verify:
        with np.load(folder/'indirect.npz',allow_pickle=False) as f:
            assert set(f.files)==set(raw) and all(np.array_equal(v,f[k]) for k,v in raw.items())
    else:
        csv_write(folder/'indirect.csv',rows)
        np.savez_compressed(folder/'indirect.npz',**raw)
if __name__=='__main__':
    import multiprocessing as mp
    a=argparse.ArgumentParser()
    a.add_argument('--folder',type=Path,default=ROOT/'results')
    a.add_argument('--verify',action='store_true')
    a.add_argument('--jobs',type=int,default=3)
    args=a.parse_args()
    if not args.verify:
        assert not (args.folder/'weights/indirect_11.npz').exists(), 'Choose a fresh experiment folder'
        cert=audit2(list(batches2()))
        print(cert,flush=True)
        write(args.folder/'indirect_checks.json',cert)
        jobs=[(a,seed,args.folder) for seed in CFG['seeds'] for a in ['indirect','no_read']]
        with mp.get_context('spawn').Pool(args.jobs) as pool:
            pool.map(train2,jobs,chunksize=1)
    assess2(args.folder,args.verify)
