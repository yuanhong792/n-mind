"""One command to run the controlled study or verify all saved predictions."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import json, time, argparse, platform, csv, sys
import numpy as np
from stories import CFG,ROOT,CN,held,show,parse,train_batches,tests,V,goal
from model import init,forward,objective,optimize,predict,verify_derivatives

def write(f,obj):
    f.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf8')

def csv_write(f,rows):
    with open(f,'w',encoding='utf-8-sig',newline='') as s:
        w=csv.DictWriter(s,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def reference(x,q):
    # Independent audit oracle scans the visible text in sequence.
    # Not passed to the model or the optimizer.
    state={}
    for u,v,w in x:
        if v==V['住着']:
            state[w]=u
        elif v==V['住在'] or v==V['去了']:
            state[u]=w
        else:
            assert v==V['想去']
    return state[q[0]]

def audit(data,bench):
    seen=set()
    pairs=set()
    held_pairs=set()
    same=0
    n=0
    for x,q,t,w in data:
        n+=len(q)
        seq=np.c_[x.reshape(len(q),-1),q]
        seen.update(z.tobytes() for z in seq)
        f=x.reshape(-1,3)
        people=np.minimum(f[:,0],f[:,2])
        places=np.maximum(f[:,0],f[:,2])
        assert not held(people,places).any()
        assert not held(q[:,0],t[:,2]).any() and not held(q[:,0],w[:,2]).any()
        assert (np.sort(w[:,2])==np.sort(t[:,2])).all()
        pairs.update(zip(people,places))
        same+=int((w[:,2]==t[:,2]).sum())
        for row,question,answer in zip(x,q,t[:,2]):
            assert reference(row,question)==answer
    assert len(pairs)==432
    item_count=0
    for name,(x,q,y) in bench.items():
        seq=np.c_[x.reshape(len(q),-1),q]
        assert not any(z.tobytes() in seen for z in seq)
        f=x.reshape(-1,3)
        people=np.minimum(f[:,0],f[:,2])
        places=np.maximum(f[:,0],f[:,2])
        assert (held(people,places)==name.startswith('held_')).all()
        if name.startswith('held_'):
            held_pairs.update(zip(people,places))
        for row,question,answer in zip(x,q,y):
            assert reference(row,question)==answer
            xx,qq=parse(show(row,question))
            assert np.array_equal(xx,row) and np.array_equal(qq,question)
            item_count+=1
    assert len(held_pairs)==144 and not (held_pairs & pairs)
    for s in ('known_','held_'):
        x,q,y=bench[s+'go']
        a,b,c=bench[s+'wish']
        assert np.all((a!=x).sum((1,2))==1) and np.all(q==b) and np.all(y!=c)
        assert np.all(bench[s+'base'][2]!=bench[s+'swap'][2])
        assert np.all(bench[s+'base'][2]==bench[s+'order'][2])
    return dict(train_examples=n,unique_train_prompts=len(seen),seen_pairs=len(pairs),
                withheld_pairs=len(held_pairs),overlap_pairs=0,identical_train_test_prompts=0,
                test_prompts_checked=item_count,permutation_same_location_fraction=same/n,
                seed_list=CFG['seeds'],numpy=np.__version__,python=platform.python_version(),
                device='CPU',**verify_derivatives(data[1]))

def metrics(pred,bench):
    out={}
    correct={key:pred[key]==bench[key][2] for key in bench}
    for prefix in ['known_','held_']:
        pairs=dict(swap_pair=('base','swap'),change_pair=('go','wish'),
                   query_pair=('base','other'),both_orders=('base','order'))
        for name,(u,v) in pairs.items():
            correct[prefix+name]=correct[prefix+u]&correct[prefix+v]
    for key,s in correct.items():
        out[key]=int(s.sum())
    return out

def all_predictions(p,ema,arm,bench):
    pred={}
    for k,(x,q,y) in bench.items():
        pred[k]=np.concatenate([predict(p,ema,x[i:i+128],q[i:i+128],arm)[0]
                                   for i in range(0,len(q),128)])
    return pred

def run_one(arm,seed,data,bench,folder):
    p=init(seed)
    ema=p['E'].copy()
    t0=time.perf_counter()
    m,v=({k:np.zeros_like(a) for k,a in p.items()} for _ in range(2))
    trace=[]
    for i,batch in enumerate(data,start=1):
        l,g=objective(p,ema,*batch,arm)
        assert np.isfinite(l)
        optimize(p,ema,g,m,v,i)
        trace.append(l)
    elapsed=time.perf_counter()-t0
    name=arm+'_'+str(seed)
    np.savez_compressed(folder/'weights'/(name+'.npz'),ema=ema,**p)
    pred=all_predictions(p,ema,arm,bench)
    np.savez_compressed(folder/'predictions'/(name+'.npz'),**pred)
    city=ema[24:48]
    unit=city/np.linalg.norm(city,axis=1,keepdims=True)
    row=dict(arm=arm,seed=seed,trainable=sum(p[k].size for k in g),
             elapsed_seconds=round(elapsed,4),learned_order=float(p['r'][0]),
             ema_mean_offdiag_cosine=float(((unit@unit.T).sum()-24)/(24*23)),
             **metrics(pred,bench))
    print(name,round(elapsed,2),'seconds; held correct /',CFG['test_stories_per_split'],
          {k:row['held_'+k] for k in CFG['primary']},flush=True)
    return row,trace

def verify(folder,bench):
    rows=list(csv.DictReader((folder/'counts.csv').open(encoding='utf-8-sig')))
    total=0
    for row in rows:
        path=row['arm']+'_'+row['seed']+'.npz'
        with np.load(folder/'weights'/path,allow_pickle=False) as f:
            p=dict(f)
        pred=all_predictions(p,p.pop('ema'),row['arm'],bench)
        with np.load(folder/'predictions'/path,allow_pickle=False) as f:
            for k,y in pred.items():
                assert np.array_equal(f[k],y),(k,path)
                total+=len(y)
        for k,num in metrics(pred,bench).items():
            assert num==int(row[k])
    print('Verified all',total,'answers directly from',len(rows),'checkpoints.')
    return total

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    folder=args.out or (ROOT/('results' if args.verify else 'repeat'))
    bench=dict(tests())
    if args.verify:
        verify(folder,bench)
        return
    folder.mkdir(exist_ok=False,parents=True)
    for f in ['predictions','weights']:
        (folder/f).mkdir()
    data=list(train_batches())
    checks=audit(data,bench)
    write(folder/'audit.json',checks)
    print('Audit passed',checks,flush=True)
    rows,losses=[],[]
    for seed in CFG['seeds']:
        for arm in CFG['arms']:
            row,trace=run_one(arm,seed,data,bench,folder)
            rows.append(row)
            losses.append(dict(model=arm+'_'+str(seed),**{str(i+1):z for i,z in enumerate(trace)}))
    csv_write(folder/'counts.csv',rows)
    csv_write(folder/'losses.csv',losses)
    checks['reloaded_predictions']=verify(folder,bench)
    write(folder/'audit.json',checks)

if __name__=='__main__':
    main()
