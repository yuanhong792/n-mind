"""Read-only, independent per-action neural replay of the preregistered held edges."""
from run import load_net,OUT,SEEDS,K
from task import (json,np,BASE,load_d,fp,UNSEEN,RESERVED,states,moves,step,hops,record,
                  EMPTY,TRAIN)
from controller import forward
from collections import Counter
def choose(weights,b,k,x,g,observed):
    U,W,c,V,d,R,e=weights
    values=[]
    s=states[x]
    for a,(dr,dc) in enumerate(moves):
        h=np.zeros(8)
        for m,nochange in observed[-k:]:
            mx,my=moves[m]
            sim=dr*mx+dc*my
            h=np.tanh(np.array([sim,nochange,sim*nochange])@U+h@W+c)
        direction=((s[0]-1.5)*dr+(s[1]-1.5)*dc)/1.5
        f=np.array([*h,direction,b[x,g,a]])
        v=(np.tanh(f@V+d)@R+e)[0]+b[x,g,a]
        values.append(float(v))
    return int(np.argmax(values)),values
def play(w,b,k,start,g,edge,temporary):
    s=start
    path=[s]
    seen=[]
    first=None
    for i in range(6):
        a,_=choose(w,b,k,s,g,seen)
        t=states.index(step(states[s],a))
        if tuple(sorted((s,t)))==edge and (first is None or not temporary):
            t=s
            if first is None:first=i
        seen.append((a,int(t==s)))
        path.append(t)
        s=t
        if s==g: break
    return dict(path=path,actions=[a for a,_ in seen],first_collision=first)
def trace(net,b,k):
    results=[]
    counter=Counter()
    for s,g in UNSEEN:
        path=play(net,b,k,s,g,None,False)['path']
        counter['clear_three']+=int(g in path[:4]); counter['clear_six']+=int(g in path)
    for e in RESERVED:
        for s,g in UNSEEN:
            forced=hops(s,g,e)==5
            for name in ('permanent','temporary'):
                p=play(net,b,k,s,g,e,name=='temporary')
                counter[name+'_all_six']+=int(g in p['path'])
                if not forced: continue
                counter[name+'_cases']+=1
                counter[name+'_six']+=int(g in p['path'])
                counter[name+'_four']+=int(g in p['path'][:5])
                i=p['first_collision']
                if i is not None and i+1<len(p['actions']):
                    counter[name+'_collision_observed']+=1
                    counter[name+'_changed']+=int(p['actions'][i]!=p['actions'][i+1])
                results.append(dict(s=s,g=g,edge=e,kind=name,**p))
    return dict(counter),results
def main():
    if not (OUT/'report.json').exists():
        from controller import init
        b=load_d(731)
        net=init(5173)
        rng=np.random.default_rng(9258)
        for k in K:
            for _ in range(100):
                s,g=(int(z) for z in rng.integers(0,16,size=2))
                history=[(int(q),int(v)) for q,v in zip(rng.integers(0,4,4),rng.integers(0,2,4))]
                a,sc=choose(net,b,k,s,g,history)
                row=np.array([[s,g,*(q+4*v for q,v in history)]])
                assert np.allclose(sc,forward(net,row,b,k)[0],atol=1e-12,rtol=0)
        print('Untrained preflight only: 200 scalar and batched outputs matched.')
        return
    trial=json.loads((OUT/'report.json').read_text())
    cases=[]
    for r in trial['rows']:
        s=r['seed'];k=r['k']
        w=load_net(s,k)
        assert fp(w)==r['final']
        summary,data=trace(w,load_d(s),k)
        assert Counter(summary)==Counter(r['direct'])
        cases.append(dict(seed=s,window=k,cases=data))
    print(json.dumps(cases,indent=2))
if __name__=='__main__':main()
