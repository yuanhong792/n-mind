"""Exploratory stress tests after inspecting the primary results. No training."""
from probes import *

def make_stress(h=3,n=192,events=128):
    r=np.random.default_rng(88232+h)
    people=r.random((n,24)).argsort(1)[:,:h]
    def pick(who,last):
        allowed=LS[PG[who]]
        score=r.random(allowed.shape)
        score[allowed==last[...,None]]=-1.
        return np.take_along_axis(allowed,score.argmax(-1)[...,None],axis=-1)[...,0]
    y=pick(people,np.zeros_like(people))
    x=arrange(facts(people,y,r.random(y.shape)<.5),r.random(y.shape).argsort(1))
    ys=[y.copy()]
    xs=[]
    rows=np.arange(n)
    for i in range(events):
        j=r.integers(h,size=n)
        who=people[rows,j]
        loc=pick(who,y[rows,j])
        move=r.random(n)<.6
        xs.append(updates(who,loc,move))
        y[rows[move],j[move]]=loc[move]
        if i+1 in (32,128): ys.append(y.copy())
    x=np.concatenate([x,np.stack(xs,1)],1)
    for i in range(n):
        yy={}
        for j,(a,b,c) in enumerate(x[i],1):
            if b==V['住着']: yy[c]=a
            elif b!=V['想去']: yy[a]=c
            if j-h in [0,32,128]:
                key=[0,32,128].index(j-h)
                assert [yy[t] for t in people[i]]==list(ys[key][i])
    return x,people,np.stack(ys,1)

def many(p,ema,x,people,y):
    h=people.shape[1]
    M=state.blank(p,len(x))
    preds=[]
    for i,line in enumerate(x.transpose(1,0,2),1):
        M=state.step(p,M,line)
        if i-h in [0,32,128]:
            preds.append(np.stack([state.predict(p,ema,M,query(person)) for person in people.T],1))
    pred=np.stack(preds,1)
    ok=pred==y
    return pred,{'all'+str(t):int(ok[:,i].all(1).sum()) for i,t in enumerate([0,32,128])},int(ok[:,-1].sum())

def wishes(p,ema):
    # Fixed starting point and a distinct wished-for city, both held out.
    who=np.repeat(np.arange(24),6)
    rows=np.arange(len(who))
    old=LS[PG[who],rows%6]
    dest=LS[PG[who],(rows+1)%6]
    M=state.step(p,state.blank(p,len(who)),facts(who,old,np.zeros(len(who),dtype=bool)))
    event=updates(who,dest,np.zeros(len(who),dtype=bool))
    ticks=[0,1,4,8,16,32,64,128,256]
    pred=[]
    for t in range(max(ticks)+1):
        if t in ticks: pred.append(state.predict(p,ema,M,query(who)))
        M=state.step(p,M,event)
    pred=np.stack(pred,1)
    return pred,dict(who=who,old=old,dest=dest,ticks=ticks),{'w'+str(t):int((pred[:,i]==old).sum()) for i,t in enumerate(ticks)}

def crosscheck(p,ema,data):
    # Independent float64 recurrent evaluation, including the full target
    # sentence in nearest-neighbour distance, without state.py operations.
    p={k:v.astype('float64') for k,v in p.items()}
    E=p['E']
    ema=ema.astype('float64')
    def transform(ids):
        left,rel,right=E[ids].transpose(1,0,2)
        u,v,w=(.5+.5*np.tanh(.5*(rel@p['G']))).T
        z=u[:,None]*left+(1-u[:,None])*right
        key=z@p['K']
        key/=np.sqrt(np.linalg.norm(key,axis=1,keepdims=True)**2+1.e-8)
        value=(v[:,None]*left+(1-v[:,None])*right)@p['V']
        return key,value,w,z
    n=len(data['x'])
    matrix=np.zeros((n,32,32))
    scores=[]
    qvec=[]
    for who in data['people'].T:
        k,_,_,z=transform(query(who))
        cand=goal(np.broadcast_to(who[:,None],(n,24)),np.tile(np.arange(24,48),(n,1)))
        qvec.append((k,z,ema[cand].reshape(n,24,96)))
    for i,line in enumerate(data['x'].transpose(1,0,2),1):
        k,v,g,_=transform(line)
        # M is transposed relative to state.py
        delta=v-(matrix@k[:,:,None])[:,:,0]
        matrix+=g[:,None,None]*(delta[:,:,None]@k[:,None,:])
        if i>=3:
            ps=[]
            for q,z,cand in qvec:
                mem=(matrix@q[:,:,None])[:,:,0]
                y=np.tanh(np.column_stack((z,mem))@p['A'])@p['B']
                ps.append(((cand-y[:,None,:])**2).sum(2).argmin(1)+24)
            scores.append(np.stack(ps,1))
    return np.stack(scores,1)

def main(folder,verify):
    counts=[]; wishes_rows=[]; evidence={}
    dims=[3,6,12,18,24]
    probes={h:make_stress(h) for h in dims}
    for h,(x,names,gold) in probes.items():
        evidence.update({f'{h}_x':x,f'{h}_names':names,f'{h}_gold':gold})
    primary=generate_stream()
    num=0
    for arm in ['state_original','state_repeat']:
        for seed in CFG['seeds']:
            p,ema=network(arm,seed,folder)
            tag=arm+'_'+str(seed)
            expected=np.load(folder/'pred'/(tag+'.npz'),allow_pickle=False)['stream']
            alt=crosscheck(p,ema,primary)
            assert np.array_equal(alt,expected)
            num+=alt.size
            for h in dims:
                pred,tot,correct=many(p,ema,*probes[h])
                evidence[f'{tag}_{h}']=pred
                counts.append(dict(arm=arm,seed=seed,people=h,stories=len(pred),**tot,
                                 person_correct128=correct,person_total128=len(pred)*h))
            pred,details,record=wishes(p,ema)
            evidence[tag+'_wishes']=pred
            evidence.update(details)
            wishes_rows.append(dict(arm=arm,seed=seed,n=len(pred),**record))
    if verify:
        with np.load(folder/'stress.npz',allow_pickle=False) as f:
            assert set(f.files)==set(evidence) and all(np.array_equal(a,f[k]) for k,a in evidence.items())
    else:
        np.savez_compressed(folder/'stress.npz',**evidence)
        csv_write(folder/'load.csv',counts)
        csv_write(folder/'wish.csv',wishes_rows)
    print('Independent float64 full-sentence retrieval matched',num,'online decisions.')
    for arm in ['state_original','state_repeat']:
        for h in dims:
            sub=[r for r in counts if r['arm']==arm and r['people']==h]
            print(arm,h,{k:round(100*np.mean([r[k]/r['stories'] for r in sub]),3) for k in ('all0','all32','all128')},'single at 128',round(100*np.mean([r['person_correct128']/r['person_total128'] for r in sub]),3))
        print(arm,'wish retention',[(k,round(100*np.mean([r[k]/r['n'] for r in wishes_rows if r['arm']==arm]),2)) for k in record])
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--folder',type=Path,default=ROOT/'results')
    a.add_argument('--verify',action='store_true')
    args=a.parse_args()
    main(args.folder,args.verify)
