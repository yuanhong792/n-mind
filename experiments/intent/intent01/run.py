"""Independent NM-INTENT-01-768 pilot. No network, no legacy checkpoints.
Default command is strictly read-only and verifies saved results. This
authorized session may be run once, never again from the delivered bundle.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS',
            'OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import sys,json,hashlib,time,platform,signal
from pathlib import Path
from statistics import mean
import numpy as np
from probe import Probe,obs,pool,score,HELD,PAIRS,step
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'trial'
AUTH='NM-INTENT-01-768'
SEEDS=(731,947,1201)
ARMS='ABCD'
LIMIT=768
STEPS=64
def digest(b):
    return hashlib.sha256(b).hexdigest()
def fp(items):
    return digest(b''.join(np.ascontiguousarray(p).tobytes() for p in items))
def save(path,obj):
    with path.open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(obj,stream,ensure_ascii=False,indent=2)
        stream.write('\n')
def plans(records,seed):
    rng=np.random.Generator(np.random.PCG64(seed+10000))
    for _ in range(STEPS):
        indices=rng.integers(0,len(records),size=32)
        cols=[[] for _ in range(7)]
        for i in indices:
            (s,g),raw,clean,trajectory=records[i]
            mobile=[p for p in trajectory if p[0]!=p[2]]
            x,a,y=mobile[int(rng.integers(0,len(mobile)))]
            assert s!=g and (s,g) not in HELD and (x,y) not in HELD
            assert step(x,a)==y and step(s,clean)!=s
            for col,z in zip(cols,(obs(s),obs(g),raw,clean,obs(x),a,obs(y))):
                col.append(z)
        yield tuple(np.asarray(c) for c in cols)
def mlp(net,x):
    (A,b),(C,d)=net
    h=np.tanh(x@A+b)
    def back(dy):
        dh=(dy@C.T)*(1-h*h)
        return dh@A.T,(x.T@dh,dh.sum(0),h.T@dy,dy.sum(0))
    return h@C+d,back
def ce(scores,actions):
    logits=scores-scores.max(1,keepdims=True)
    idx=np.arange(len(logits))
    m=np.exp(logits)
    sums=m.sum(1)
    val=np.mean(np.log(sums)-logits[idx,actions])
    d=m/sums[:,None]
    d[idx,actions]-=1
    return float(val),d/len(logits)
def gradients(net,rows,arm,constants=None):
    s,g,raw,clean,x,a,y=rows
    local=arm in 'CD'
    label=clean if arm in 'BD' else raw
    if constants is None:
        constants=net.encode(g),net.encode(y)
    grads=[np.zeros_like(p) for p in net.params()]
    def add(offset,part):
        for i,u in enumerate(part):
            grads[offset+i]+=u
    def intent(inp,dest,targets,weight,attached):
        z,bz=mlp(net.encoder,inp)
        if attached:
            endpoint,be=mlp(net.encoder,dest)
        else:
            endpoint=constants[0]
        d=endpoint-z
        logits,bo=mlp(net.actor,np.concatenate((z,d,z*d),axis=1))
        value,dlogit=ce(logits,targets)
        dconcat,part=bo(weight*dlogit)
        add(8,part)
        dz,dd,dmul=np.split(dconcat,3,axis=1)
        ddelta=dd+dmul*z
        add(0,bz(dz+dmul*d-ddelta)[1])
        if attached: add(0,be(ddelta)[1])
        return value
    G=intent(s,g,label,.5 if local else 1.,False)
    L=intent(x,y,a,.5,True) if local else None
    zx,bx=mlp(net.encoder,x)
    forecast,bp=mlp(net.predictor,np.concatenate((zx,np.eye(4)[a]),axis=1))
    err=forecast-constants[1]
    F=float(np.mean(err**2))
    din,parts=bp(.25*2*err/err.size)
    add(4,parts)
    add(0,bx(din[:,:8])[1])
    cost=.25*F+((G+L)/2 if local else G)
    assert np.isfinite(cost) and all(np.isfinite(p).all() for p in grads)
    return dict(loss=cost,goal=G,forward=F,local=L),grads
def checks(records):
    assert len(records)==46080 and len(HELD)==64 and len(PAIRS)==8
    assert len({r[0] for r in records})==176
    assert all(r[0] not in HELD and all((x,y) not in HELD for x,_,y in r[3]) for r in records)
    assert digest((ROOT/'prereg.md').read_bytes().replace(b'\r\n',b'\n'))=='87d0c45e3ececf1f92826a6057c6376441468a615392822d70c2d69ffe2c03ab'
    # Numerical derivative check: ephemeral function evaluations, no optimizer.
    # Fix stopped tensors at central point. Use a non-trial seed.
    net=Probe(1951)
    origin=fp(net.params())
    rows=next(plans(records,1951))
    assert sum(p.size for p in net.params())==1492
    s,g,raw,clean,x,a,y=rows
    constants=net.encode(g),net.encode(y)
    eps=1e-5
    rng=np.random.default_rng(1952)
    errors=[]
    for arm in ARMS:
        values,grads=gradients(net,rows,arm,constants)
        assert abs(values['goal']-ce(net.choose(s,g),clean if arm in 'BD' else raw)[0])<1e-12
        if arm in 'CD':
            assert abs(values['local']-ce(net.choose(x,y),a)[0])<1e-12
        assert np.isclose(values['forward'],np.mean((net.predict(x,a)-constants[1])**2))
        for i,p in enumerate(net.params()):
            vec=rng.normal(size=p.shape)
            vec/=np.linalg.norm(vec)
            estimates=[]
            for sign in [-1,1]:
                tmp=Probe(1951)
                tmp.params()[i][:]=p+sign*eps*vec
                estimates.append(gradients(tmp,rows,arm,constants)[0]['loss'])
            errors.append(abs((estimates[1]-estimates[0])/(2*eps)-np.sum(grads[i]*vec)))
    assert max(errors)<1e-7 and fp(net.params())==origin
    return dict(checks=len(errors),max_derivative_error=max(errors),updates=0,
                held_count=len(HELD),n_paths=len(records),initial_weights_unchanged=True)
def evaluate(net):
    direct=score(lambda x,g:int(net.choose(x,g).argmax()))
    blind=score(lambda x,g:int(net.choose(x,np.zeros_like(g)).argmax()))
    assert blind['paired_both_progress']==0 and blind['switched']==0
    return direct,blind
def summarize(stats):
    by={arm:[x for x in stats if x['arm']==arm] for arm in ARMS}
    def delta(a,b):
        return [(x['direct']['reach_within_three']-y['direct']['reach_within_three'])*100/64
                for x,y in zip(by[a],by[b])]
    diffs={a+'-'+b:delta(a,b) for a,b in ['DB','BA','DC','CA']}
    blind=[(x['direct']['reach_within_three']-x['blind']['reach_within_three'])*100/64 for x in by['D']]
    diffs['D-maskedD']=blind
    return dict(means_pct={a:{**{k:100*mean(x['direct'][k] for x in rows)/(8 if k in
        ('switched','paired_both_progress') else 64) for k in rows[0]['direct']},
        'no_goal_three':100*mean(x['blind']['reach_within_three'] for x in rows)/64} for a,rows in by.items()},
        deltas_pp=diffs,mean_pp={k:mean(v) for k,v in diffs.items()},
        primary_gate=bool(min(diffs['D-B'])>0 and mean(diffs['D-B'])>=5 and mean(blind)>=10))
def trial():
    if OUT.exists(): raise SystemExit('Run exists. No new updates permitted.')
    if os.environ.get('INTENT_ONCE')!=AUTH: raise SystemExit('No run authorization provided.')
    start=time.monotonic()
    if hasattr(signal,'alarm'): signal.alarm(180)
    records=list(pool())
    audit=checks(records)
    OUT.mkdir(exist_ok=False)
    save(OUT/'meta.json',dict(id=AUTH,seeds=SEEDS,arms=ARMS,deadline_s=180,step_limit=LIMIT,
         steps_per_group=STEPS,python=platform.python_version(),numpy=np.__version__,CPU_threads=1,
         input_hash={f:digest((ROOT/f).read_bytes()) for f in ('probe.py','prereg.md','run.py')},
         preflight=audit))
    n=0
    stats=[]
    with (OUT/'ledger.jsonl').open('x',encoding='utf-8',newline='\n') as stream:
        def log(event,**fields):
            stream.write(json.dumps(dict(id=n,seed=seed,arm=arm,step=t,event=event,
                             elapsed_s=round(time.monotonic()-start,6),**fields))+'\n')
            stream.flush()
            os.fsync(stream.fileno())
        for seed in SEEDS:
            batches=list(plans(records,seed))
            for arm in ARMS:
                net=Probe(seed)
                before=fp(net.params())
                m=[np.zeros_like(p) for p in net.params()]
                v=[np.zeros_like(p) for p in net.params()]
                for t,rows in enumerate(batches,1):
                    meta,grads=gradients(net,rows,arm)
                    if n>=LIMIT or t>STEPS or time.monotonic()-start>=180: raise RuntimeError('Limit')
                    n+=1
                    log('reserve',batch=fp(rows),before=fp(net.params()))
                    for j,(p,grad) in enumerate(zip(net.params(),grads,strict=True)):
                        m[j]=.9*m[j]+.1*grad
                        v[j]=.999*v[j]+.001*grad**2
                        p-=.01*(m[j]/(1-.9**t))/(np.sqrt(v[j]/(1-.999**t))+1e-8)
                    assert all(np.isfinite(p).all() for p in net.params())
                    log('complete',after=fp(net.params()),**meta)
                final=fp(net.params())
                assert before!=final
                np.savez_compressed(OUT/f'{seed}_{arm}.npz',*net.params())
                direct,blind=evaluate(net)
                stats.append(dict(seed=seed,arm=arm,initial=before,final=final,direct=direct,blind=blind))
    assert n==LIMIT and len(stats)==12 and time.monotonic()-start<=180
    report=dict(id=AUTH,updates=n,elapsed_s=round(time.monotonic()-start,6),
                trials=stats,summary=summarize(stats))
    save(OUT/'report.json',report)
    if hasattr(signal,'alarm'): signal.alarm(0)
    print(json.dumps(report['summary'],indent=2))
def verify():
    meta=json.loads((OUT/'meta.json').read_text())
    for f,h in meta['input_hash'].items():
        assert digest((ROOT/f).read_bytes().replace(b'\r\n',b'\n'))==h
    lines=[json.loads(l) for l in (OUT/'ledger.jsonl').read_text().splitlines()]
    report=json.loads((OUT/'report.json').read_text())
    assert meta['id']==report['id']==AUTH and report['updates']==LIMIT and report['elapsed_s']<=180
    assert len(lines)==LIMIT*2 and len(report['trials'])==12
    records=list(pool())
    checks(records)
    n=0
    for seed in SEEDS:
        batch_ids=[fp(rows) for rows in plans(records,seed)]
        for arm in ARMS:
            record=report['trials'][n//STEPS]
            assert (record['seed'],record['arm'])==(seed,arm)
            net=Probe(seed)
            last=fp(net.params())
            assert record['initial']==last
            for i in range(STEPS):
                r,c=lines[n*2:n*2+2]
                n+=1
                for event,a in [('reserve',r),('complete',c)]:
                    assert (a['id'],a['event'],a['seed'],a['arm'],a['step'])==(n,event,seed,arm,i+1)
                assert r['batch']==batch_ids[i] and r['before']==last and last!=c['after']
                assert r['elapsed_s']<=c['elapsed_s']<=180
                last=c['after']
            with np.load(OUT/f'{seed}_{arm}.npz',allow_pickle=False) as weights:
                for j,p in enumerate(net.params()):
                    p[:]=weights[f'arr_{j}']
            assert fp(net.params())==record['final']==last
            assert evaluate(net)==(record['direct'],record['blind'])
    assert report['summary']==summarize(report['trials']) and n==LIMIT
    print('PASS: 768 ledger entries, matched data, all 12 checkpoints and scores; no new training.')
if __name__=='__main__':
    if not __debug__: raise SystemExit('Use default assertion settings.')
    if sys.argv[1:]==['--preflight']: print(checks(list(pool())))
    elif sys.argv[1:]==['--execute-once']: trial()
    elif sys.argv[1:]==[]: verify()
    else: raise SystemExit('Run with no arguments to verify, or --preflight for read-only checks.')
