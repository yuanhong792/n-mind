"""Frozen-weight tests. Paired old rankings, asynchronous streams and state transplants."""
from train import *
from diagnostics import order_trials
from stories import make,query,updates,facts,arrange,LS
def network(arm,seed,folder):
    path=ROOT/'reference'/f'jepa_{seed}.npz' if arm=='v1_original' else folder/'weights'/f'{arm}_{seed}.npz'
    with np.load(path,allow_pickle=False) as f:
        p=dict(f)
    ema=p.pop('ema')
    p.pop('C',None)
    return p,ema

def generate_stream():
    spec=PRO['new_stream']
    rng=np.random.default_rng(spec['seed'])
    n=spec['stories']
    rows=np.arange(n)
    people=rng.random((n,24)).argsort(1)[:,:3]
    def city(p,old):
        allowed=LS[PG[p]]
        r=rng.random(allowed.shape)
        r[allowed==old[...,None]]=-1
        return np.take_along_axis(allowed,r.argmax(-1)[...,None],axis=-1)[...,0]
    cur=city(people,np.zeros_like(people))
    rv=rng.integers(2,size=(n,3),dtype=bool)
    init=arrange(facts(people,cur,rv),rng.random((n,3)).argsort(1))
    gold=[cur.copy()]
    acts=[]; ids=[]; changes=[]
    for t in range(spec['extra_events']):
        i=rng.integers(3,size=n)
        move=rng.random(n)<0.6
        who=people[rows,i]
        new=city(who,cur[rows,i])
        assert held(who,new).all()
        acts.append(updates(who,new,move))
        cur[rows[move],i[move]]=new[move]
        gold.append(cur.copy()); ids.append(i); changes.append(move)
    x=np.concatenate([init,np.stack(acts,1)],axis=1)
    y=np.stack(gold,1)
    out=dict(x=x,people=people,y=y,ids=np.stack(ids,1),changes=np.stack(changes,1))
    # Independent check using a dictionary-based, sequential text interpreter.
    for a in range(n):
        for j in range(3):
            Q=query(people[a,j])
            for t in range(y.shape[1]):
                assert reference(x[a,:3+t],Q)==y[a,t,j]
    return out

def generate_twins():
    spec=PRO['restore']
    rng=np.random.default_rng(spec['seed'])
    n=spec['pairs']
    p,l,rev,m,o=make(rng,n,True)
    a=arrange(facts(p,l[:,0],rev),o[:,0])
    b=arrange(facts(p,l[:,0,[1,0,2]],rev),o[:,0])
    # No further sentence names the two queried people.
    who=p[:,2]
    extra=[updates(who,LS[PG[who],rng.integers(6,size=n)],rng.random(n)<0.6)
           for _ in range(spec['suffix_events'])]
    return dict(a=a,b=b,suffix=np.stack(extra,1),people=p[:,:2],y=l[:,0,:2])

def replay(p,x,add=False,M=None):
    if M is None: M=state.blank(p,len(x))
    for row in x.transpose(1,0,2):
        M=state.step(p,M,row,add)
    return M

def classic(p,ema,old,add,cases):
    pred={}
    for k,(x,q,_) in cases.items():
        if old: pred[k]=model.predict(p,ema,x,q,'jepa')[0]
        else: pred[k]=state.predict(p,ema,replay(p,x,add),q)
    return pred

def stream_score(p,ema,old,add,data):
    x,y,persons=data['x'],data['y'],data['people']
    qs=[query(persons[:,i]) for i in range(3)]
    outputs=[]
    if not old: M=replay(p,x[:,:3],add)
    for t in range(y.shape[1]):
        if old:
            ans=[model.predict(p,ema,x[:,:t+3],q,'jepa')[0] for q in qs]
        else:
            if t: M=state.step(p,M,x[:,2+t],add)
            # Questions are presented only after the same shared state is available.
            ans=[state.predict(p,ema,M,q) for q in qs]
        outputs.append(np.stack(ans,1))
    output=np.stack(outputs,1)
    right=(output==y)
    all3=right.all(2)
    target=(data['ids'][:,:,None]==np.arange(3))
    changes=data['changes']
    score=dict(end3=int(all3[:,-1].sum()),perfect=int(all3.all(1).sum()),
               all3=int(all3.sum()),single=int(right.sum()),
               real=int(right[:,1:][target&changes[:,:,None]].sum()),
               intended=int(right[:,1:][target&~changes[:,:,None]].sum()),
               other=int(right[:,1:][~target].sum()))
    return score,output

def restore_score(p,ema,old,add,data):
    qs=[query(w) for w in data['people'].T]
    if old:
        def infer(x):
            return np.stack([model.predict(p,ema,x,q,'jepa')[0] for q in qs],1)
        a,b=[infer(np.concatenate([data[k],data['suffix']],1)) for k in ['a','b']]
        zero=infer(data['suffix'])
    else:
        # Serialize two alternative prefix states. Resume using only one
        # byte buffer at a time. No event identifiers, tokens or history in it.
        def pack(events):
            snap=replay(p,events,add)
            assert snap.dtype==np.float32 and snap.nbytes==len(events)*4096
            return snap.tobytes()
        def resume(buf):
            M=np.frombuffer(buf,dtype=np.float32).copy().reshape(-1,32,32)
            M=replay(p,data['suffix'],add,M)
            return np.stack([state.predict(p,ema,M,q) for q in qs],1)
        first,second=pack(data['a']),pack(data['b'])
        a,b=resume(first),resume(second)
        zero=resume(bytes(len(first)))
    gold=data['y']
    return dict(twins=int(((a==gold)&(b==gold[:,::-1])).all(1).sum()),zero=int((zero==gold).sum())),np.stack([a,b,zero],1)

def datasets():
    bench=dict(tests())
    trial,keep=order_trials(bench)
    cases={k:v for k,v in bench.items() if k.startswith('held_')}
    cases.update(trial)
    data=generate_stream()
    twins=generate_twins()
    return cases,keep,data,twins

def lengths(data,twins,keep):
    n,T,r=data['y'].shape
    b=len(twins['a'])
    return dict(swap=len(keep),change=len(keep),two=int(keep.sum()),reverse6=int(keep.sum()),
      reverse9=int(keep.sum()),end3=n,perfect=n,all3=n*T,single=n*T*r,
      real=int(data['changes'].sum()),intended=int((~data['changes']).sum()),other=n*(T-1)*(r-1),
      twins=b,zero=b*2)

def score(arm,seed,folder,dataset):
    cases,keep,data,twins=dataset
    p,ema=network(arm,seed,folder)
    old=arm.startswith('v1')
    add=arm=='sum_repeat'
    pred=classic(p,ema,old,add,cases)
    c={k:pred[k]==cases[k][2] for k in cases}
    row=dict(arm=arm,seed=seed,
        swap=int((c['held_base']&c['held_swap']).sum()),
        change=int((c['held_go']&c['held_wish']).sum()),
        two=int(c['held_long'][keep].sum()),
        reverse6=int((c['6a']&c['6b']).sum()),reverse9=int((c['9a']&c['9b']).sum()))
    stream,pred['stream']=stream_score(p,ema,old,add,data)
    tw,pred['resumed']=restore_score(p,ema,old,add,twins)
    row.update(stream,**tw)
    if not old:
        for word in ['住在','住着','去了','想去']:
            row[word]=float(1/(1+np.exp(-(p['E'][V[word]]@p['G'][:,2]))))
    else: row.update({k:'' for k in ['住在','住着','去了','想去']})
    return row,pred

def evaluate(folder,verify=False):
    data=datasets()
    cases,keep,stream,twins=data
    den=lengths(stream,twins,keep)
    if not verify:
        (folder/'pred').mkdir(exist_ok=True)
        np.savez_compressed(folder/'stream.npz',**stream)
        np.savez_compressed(folder/'twins.npz',**twins)
    rows=[]
    for arm in ARMS:
        for seed in CFG['seeds']:
            row,pred=score(arm,seed,folder,data)
            path=folder/'pred'/f'{arm}_{seed}.npz'
            if verify:
                with np.load(path,allow_pickle=False) as f:
                    assert set(f.files)==set(pred)
                    for k,a in pred.items(): assert np.array_equal(a,f[k]),(arm,seed,k)
            else: np.savez_compressed(path,**pred)
            rows.append(row)
            print(arm,seed,*(f'{k}={100*row[k]/den[k]:.2f}' for k in ['reverse6','two','end3','perfect','twins']),flush=True)
    summary={}
    for arm in ARMS:
        sub=[r for r in rows if r['arm']==arm]
        summary[arm]={}
        for k,n in den.items():
            counts=[r[k] for r in sub]
            summary[arm][k]=dict(counts=counts,n=n,mean=sum(counts)/len(counts)/n,
                                low=min(counts)/n,high=max(counts)/n)
    v1=json.loads((ROOT/'reference/v1_summary.json').read_text(encoding='utf8'))['scores']['jepa']
    for k,old in zip(['swap','change','two','reverse6','reverse9'],['held_swap_pair','held_change_pair','move_twice','order_6_pair','order_9_pair']):
        assert v1[old]['per_seed_correct']==summary['v1_original'][k]['counts']
    passed=all(summary['state_repeat'][k]['low']>=.9 for k in ['reverse6','reverse9','end3','twins'])
    print('Meets protocol:',passed)
    result=dict(den=den,summary=summary,passed=passed)
    if verify:
        assert json.loads((folder/'summary.json').read_text(encoding='utf8'))==result
        print('All saved model predictions and aggregate results matched.')
    else:
        csv_write(folder/'counts.csv',rows)
        write(folder/'summary.json',result)
    return result
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--folder',type=Path,default=ROOT/'results')
    a.add_argument('--verify',action='store_true')
    args=a.parse_args()
    evaluate(args.folder,args.verify)
