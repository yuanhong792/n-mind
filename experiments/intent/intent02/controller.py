"""A neural residual actor over the last k observed transitions. No action filters."""
from task import (np, POSITION, VEC, BASE, SEEDS, load_d, collect, batches, fp, sha,
                  SIM, MOTION, UNSEEN, RESERVED, EMPTY, record, hops, json)
from collections import Counter

# An action is an commanded direction; stall means before and after were identical.
# No observation of the obstacle identity, graph distance, or safe alternatives.
REL=np.zeros((9,4,3))
for c in range(8):
    dot=VEC@VEC[c%4]
    REL[c,:,0]=dot
    REL[c,:,1]=float(c>=4)
    REL[c,:,2]=float(c>=4)*dot

def init(seed):
    r=np.random.Generator(np.random.PCG64(seed+30000))
    def mat(i,j): return r.normal(0,np.sqrt(2/(i+j)),size=(i,j))
    return [mat(3,8),mat(8,8),np.zeros(8),mat(10,16),np.zeros(16),mat(16,1),np.zeros(1)]

def forward(theta,rows,base,k,grad=False):
    U,W,c,V,d,R,e=theta
    s,g=rows[:,0],rows[:,1]
    b=base[s,g]
    n=len(s)
    cache=[]
    h=np.zeros((n*4,8))
    for j in range(6-k,6):
        code=rows[:,j]
        x=REL[code].reshape(-1,3)
        keep=np.repeat(code!=8,4)[:,None]
        cand=np.tanh(x@U+h@W+c)
        if grad: cache.append((h,x,cand,keep))
        h=np.where(keep,cand,h)
    z=np.column_stack((h,POSITION[s].reshape(-1),b.reshape(-1)))
    r=np.tanh(z@V+d)
    logits=b+(r@R+e).reshape(n,4)
    if not grad: return logits
    scores=logits-logits.max(axis=1,keepdims=True)
    exp=np.exp(scores)
    denom=exp.sum(axis=1)
    idx=np.arange(n),rows[:,6]
    loss=float(np.mean(np.log(denom)-scores[idx]))
    diff=exp/denom[:,None]
    diff[idx]-=1.
    ds=diff.reshape(-1,1)/n
    dr=(ds@R.T)*(1-r*r)
    dh=(dr@V.T)[:,:8]
    dU,dW,dc=(np.zeros_like(t) for t in theta[:3])
    for before,x,cand,keep in cache[::-1]:
        dpre=dh*keep*(1-cand*cand)
        dU+=x.T@dpre
        dW+=before.T@dpre
        dc+=dpre.sum(0)
        dh=dpre@W.T+dh*(~keep)
    grads=[dU,dW,dc,z.T@dr,dr.sum(0),r.T@ds,ds.sum(0)]
    assert np.isfinite(loss) and all(np.isfinite(v).all() for v in grads)
    return loss,grads

def preflight():
    assert sha((BASE/'prereg.md').read_bytes().replace(b'\r\n',b'\n'))=='c319303b83000d8d2ed33e8797c6ef0b94469c7e2cee4fc7f628a22201541c8d'
    b=load_d(731)
    theta=init(5173)
    f0=fp(theta)
    assert sum(p.size for p in theta)==289
    pools,meta=collect(731,b)
    batch=next(batches(pools,5173))
    errors=[]
    rng=np.random.default_rng(5174)
    eps=1e-5
    for k in (1,4):
        loss,grads=forward(theta,batch,b,k,True)
        for i,p in enumerate(theta):
            for _ in range(4):
                perturb=rng.normal(size=p.shape)
                perturb/=np.linalg.norm(perturb)
                vals=[]
                for sign in (-1,1):
                    test=theta.copy()
                    test[i]=p+sign*eps*perturb
                    vals.append(forward(test,batch,b,k,True)[0])
                errors.append(abs((vals[1]-vals[0])/(2*eps)-np.sum(grads[i]*perturb)))
    assert max(errors)<1e-7 and fp(theta)==f0
    # Label independence and identity under empty earlier observations.
    nohist=batch.copy()
    nohist[:,2:5]=8
    assert np.array_equal(forward(theta,batch,b,1),forward(theta,nohist,b,4))
    assert np.array_equal(forward(theta,batch,b,4),forward(theta,batch[:,:6],b,4))
    assert np.array_equal(forward(theta,batch,b,0),forward(theta,nohist,b,0))
    return dict(gradient_directions=len(errors),max_error=float(max(errors)),params=289,
                label_free_forward=True,masking_pass=True,updates=0)
def evaluate(theta,b,k,variant='direct',paths=False):
    # Silent temporary reopening after first attempted crossing of the hidden edge.
    # A fixed per-episode time limit applies. No learning or online weight updates.
    edges=(None,)+RESERVED
    inputs=[(s,g,i,temporary) for i in range(len(edges)) for s,g in UNSEEN
            for temporary in ([False,True] if i else [False])]
    n=len(inputs)
    s,g,eid,temp=[np.array(z) for z in zip(*inputs)]
    live_edge=eid.copy()
    blocked_map=np.stack([SIM[x] for x in edges])
    h=np.full((n,4),8,dtype=np.int64)
    starts=s.copy()
    path=[s.copy()]
    acts=[]
    for tick in range(6):
        hist=h.copy()
        if variant=='blank': hist.fill(8)
        elif variant=='turned':
            # Counterfactual: change logged motor commands to the opposite,
            # preserving whether the agent moved. Same action coordinates at output.
            hist=np.where(hist==8,8,hist^1)
        elif variant=='last': hist[:,:-1]=8
        elif variant=='no_stall_history':
            hist=np.where((hist>=4)&(hist<8),8,hist)
        elif variant!='direct': raise ValueError(variant)
        row=np.column_stack((s,g,hist))
        a=forward(theta,row,b,k).argmax(axis=1)
        active=s!=g
        t=np.where(active,blocked_map[live_edge,s,a],s)
        actual_block=active & (s==t) & (MOTION[s,a]!=s)
        live_edge[temp & actual_block]=0
        h=np.column_stack((h[:,1:],a+4*(s==t)))
        acts.append(a.copy())
        path.append(t.copy())
        s=t
    score=Counter()
    samples=[]
    first_steps={}
    for i,(start,goal,ei,temporary) in enumerate(inputs):
        p=[int(x[i]) for x in path]
        moves=[int(x[i]) for x in acts]
        if goal in p:
            p=p[:p.index(goal)+1]; moves=moves[:len(p)-1]
        if ei==0:
            score['clear_three']+=int(goal in p[:4])
            score['clear_six']+=int(goal in p)
            continue
        edge=edges[ei]
        forced=hops(start,goal,edge)==5
        kind='temporary' if temporary else 'permanent'
        score[kind+'_all_six']+=int(goal in p)
        if not forced: continue
        score[kind+'_cases']+=1
        score[kind+'_six']+=int(goal in p)
        score[kind+'_four']+=int(goal in p[:5])
        first=next((j for j,a in enumerate(moves) if p[j]==p[j+1] and MOTION[p[j],a]!=p[j]),None)
        if first is not None and first+1<len(moves):
            score[kind+'_collision_observed']+=1
            score[kind+'_changed']+=int(moves[first]!=moves[first+1])
        ID=(ei,start,goal)
        if temporary:
            old=first_steps[ID]
            assert first==old[0] and (first is None or moves[:first+2]==old[1][:first+2])
            assert (int(goal in p[:5])+old[2])<=1
        else:
            first_steps[ID]=(first,moves,int(goal in p))
        if paths: samples.append(dict(start=start,goal=goal,edge=edge,kind=kind,path=p,actions=moves))
    assert score['temporary_cases']==score['permanent_cases']==16
    if variant=='blank':
        assert score['permanent_changed']==0
    return dict(counts=dict(score),examples=samples)
if __name__=='__main__': print(json.dumps(preflight(),indent=2))
