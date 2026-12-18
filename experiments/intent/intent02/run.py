"""NM-INTENT-02-768. Default mode verifies existing results or runs checks only."""
from controller import (np,init,forward,evaluate,preflight,BASE,SEEDS,fp,sha,
                        json,load_d,collect,batches)
import os,sys,time,signal,platform
from statistics import mean

AUTH='NM-INTENT-02-768'
OUT=BASE/'trial'
LIMIT=768
BUDGET_S=180
K=(1,4)
def save(p,z):
    with p.open('x',encoding='utf-8',newline='\n') as h:
        json.dump(z,h,ensure_ascii=False,indent=2)
        h.write('\n')
def sources():
    paths=[BASE/name for name in ('prereg.md','task.py','controller.py','run.py','diagnostic.json')]
    paths+=list((BASE/'source').glob('*.npz'))+[BASE/'source'/'probe.py',BASE/'source'/'intent01.json']
    return {path.relative_to(BASE).as_posix():sha(path.read_bytes()) for path in sorted(paths)}
def get_data(seed,b):
    pools,meta=collect(seed,b)
    assert meta==json.loads((BASE/'diagnostic.json').read_text())['seeds'][str(seed)]['samples']
    bs=list(batches(pools,seed))
    assert len(bs)==128 and all(v.shape==(96,7) for v in bs)
    return bs
def summary(rows):
    def val(seed,k,field,variant='direct'):
        item=next(z for z in rows if z['seed']==seed and z['k']==k)
        return item[variant][field]
    diff=[val(s,4,'permanent_six')-val(s,1,'permanent_six') for s in SEEDS]
    masked=[val(s,4,'permanent_six')-val(s,4,'permanent_six','blank') for s in SEEDS]
    clear=[val(s,4,'clear_three') for s in SEEDS]
    return dict(paired_count=diff,delta_pp=mean(diff)*100/16,clear_pct=mean(clear)*100/64,
        blank_drop_pp=mean(masked)*100/16,
        signal=bool(min(diff)>0 and mean(diff)/16>=.10 and mean(clear)/64>=.95 and mean(masked)/16>=.2))
def evaluate_all(net,b,k):
    return {tag:evaluate(net,b,k,tag)['counts'] for tag in
            ('direct','blank','last','turned','no_stall_history')}
def check_inputs():
    diag=preflight()
    for seed in SEEDS:
        b=load_d(seed)
        get_data(seed,b)
    return diag
def execute():
    if OUT.exists(): raise SystemExit('Existing run. New training blocked.')
    if os.environ.get('NM_AUTH_ONCE')!=AUTH: raise SystemExit('An explicit one-time authorization is required.')
    start=time.monotonic()
    if hasattr(signal,'alarm'): signal.alarm(BUDGET_S)
    diag=check_inputs()
    OUT.mkdir(exist_ok=False)
    prev=sources()
    save(OUT/'meta.json',dict(id=AUTH,budget_s=BUDGET_S,updates_limit=LIMIT,
         cpu_threads=1,seeds=SEEDS,windows=K,numpy=np.__version__,python=platform.python_version(),
         params_frozen=1492,params_new=289,preflight=diag,source_sha256=prev))
    n=0
    rows=[]
    with (OUT/'ledger.jsonl').open('x',encoding='utf-8',newline='\n') as f:
        def log(event,**values):
            f.write(json.dumps(dict(id=n,seed=seed,k=k,step=t,event=event,
                                 elapsed_s=round(time.monotonic()-start,6),**values))+'\n')
            f.flush(); os.fsync(f.fileno())
        for seed in SEEDS:
            b=load_d(seed)
            data=get_data(seed,b)
            for k in K:
                net=init(seed)
                initial=fp(net)
                m=[np.zeros_like(z) for z in net]
                v=[np.zeros_like(z) for z in net]
                for t,x in enumerate(data,1):
                    loss,grads=forward(net,x,b,k,True)
                    if n>=LIMIT or t>128 or time.monotonic()-start>=BUDGET_S: raise RuntimeError('Budget')
                    n+=1
                    log('reserve',batch=fp([x]),before=fp(net))
                    for j,(p,g) in enumerate(zip(net,grads,strict=True)):
                        m[j]=.9*m[j]+.1*g
                        v[j]=.999*v[j]+.001*g*g
                        p-=.015*(m[j]/(1-.9**t))/(np.sqrt(v[j]/(1-.999**t))+1e-8)
                    assert all(np.isfinite(p).all() for p in net)
                    log('complete',after=fp(net),loss=loss)
                final=fp(net)
                assert final!=initial
                np.savez_compressed(OUT/f'{seed}_H{k}.npz',*net)
                rows.append(dict(seed=seed,k=k,initial=initial,final=final,**evaluate_all(net,b,k)))
                assert fp(net)==final
    assert n==LIMIT and prev==sources() and time.monotonic()-start<BUDGET_S
    record=dict(id=AUTH,updates=n,elapsed_s=round(time.monotonic()-start,6),rows=rows,summary=summary(rows))
    save(OUT/'report.json',record)
    if hasattr(signal,'alarm'): signal.alarm(0)
    print(record['summary'])
def load_net(seed,k):
    with np.load(OUT/f'{seed}_H{k}.npz',allow_pickle=False) as z:
        net=[z[f'arr_{i}'] for i in range(7)]
    assert sum(q.size for q in net)==289
    return net
def verify():
    if not OUT.exists():
        print('ZERO-UPDATES | no run | preflight only',check_inputs())
        return
    meta=json.loads((OUT/'meta.json').read_text())
    report=json.loads((OUT/'report.json').read_text())
    logs=[json.loads(l) for l in (OUT/'ledger.jsonl').read_text().splitlines()]
    assert meta['id']==report['id']==AUTH
    assert report['updates']==LIMIT and len(logs)==2*LIMIT and report['elapsed_s']<=180
    assert meta['source_sha256']==sources()
    assert len(report['rows'])==6
    n=0
    for seed in SEEDS:
        b=load_d(seed)
        data=get_data(seed,b)
        for k in K:
            row=report['rows'][n//128]
            last=fp(init(seed))
            assert row['seed']==seed and row['k']==k and last==row['initial']
            for t,x in enumerate(data,1):
                a,c=logs[2*n:2*n+2]
                n+=1
                for event,l in [('reserve',a),('complete',c)]:
                    assert (l['event'],l['id'],l['seed'],l['k'],l['step'])==(event,n,seed,k,t)
                assert last==a['before'] and last!=c['after'] and a['batch']==fp([x])
                assert a['elapsed_s']<=c['elapsed_s']<=180
                last=c['after']
            net=load_net(seed,k)
            assert fp(net)==last==row['final']
            for tag,v in evaluate_all(net,b,k).items(): assert row[tag]==v
    assert n==LIMIT and summary(report['rows'])==report['summary']
    print('Verified 768 ledger pairs, all data batches, 6 checkpoints and 30 result sets. No new training.')
if __name__=='__main__':
    if not __debug__: raise SystemExit('Run with assertions enabled.')
    if sys.argv[1:]==['--execute-once']: execute()
    elif sys.argv[1:]==['--preflight']: print(check_inputs())
    elif sys.argv[1:]==[]: verify()
    else: raise SystemExit('Use python run.py to check the bundle.')
