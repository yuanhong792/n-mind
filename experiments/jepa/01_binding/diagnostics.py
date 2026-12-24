"""Post-hoc probes. Does the model follow the newest of two actual moves?
Reads only frozen checkpoints. No optimization, no model selection.
"""
from run import *
from stories import NAMES,CITIES

def order_trials(bench):
    x,q,y=bench['held_long']
    ids=np.arange(len(y))
    matches=(x[:,:,0]==q[:,0,None])&(x[:,:,1]==V['去了'])
    keep=matches.sum(1)==2
    assert np.all(matches.sum(1)>=1)
    ii=ids[keep]
    rows=np.arange(len(ii))
    a=x[keep].copy()
    locs=np.nonzero(matches[keep])[1].reshape(-1,2)
    l,r=locs.T
    assert (l>=3).all() and (r>=6).all()
    b=a.copy()
    b[rows,l,2]=a[rows,r,2]
    b[rows,r,2]=a[rows,l,2]
    # Reverse the two destinations for the same person; all other words held fixed.
    # Shorten to 6 by keeping 3 initial facts, both moves and one distractor.
    rng=np.random.default_rng(5776)
    noise=rng.random((len(rows),9))
    noise[:,:3]=-1
    noise[rows,l]=noise[rows,r]=-1
    distract=noise.argmax(1)
    take=np.c_[np.tile(np.arange(3),(len(rows),1)),np.sort(np.c_[l,r,distract],axis=1)]
    short_a=a[rows[:,None],take]
    short_b=b[rows[:,None],take]
    trials={}
    for name,xx,yy in [('9a',a,y[keep]),('9b',b,a[rows,l,2]),
                       ('6a',short_a,y[keep]),('6b',short_b,a[rows,l,2])]:
        trials[name]=(xx,q[keep],yy)
        assert all(reference(f,j)==k for f,j,k in zip(xx,q[keep],yy))
    return trials,keep

def cheap_rule(row,question):
    # Deliberately wrong for multiple moves: first positive move wins.
    who=question[0]
    fallback=None
    for left,rel,right in row:
        if left==who and rel==V['去了']:
            return right
        if left==who and rel==V['住在']:
            fallback=right
        if right==who and rel==V['住着']:
            fallback=left
    return fallback

def extra_stats(pred,bench,trial,keep):
    correct={k:pred[k]==case[2] for k,case in trial.items()}
    c=pred['held_long']==bench['held_long'][2]
    return {**{k:int(m.sum()) for k,m in correct.items()},
            'move_twice':int(c[keep].sum()),'move_then_wish':int(c[~keep].sum()),
            **{'order_'+n+'_pair':int((correct[n+'a']&correct[n+'b']).sum()) for n in ('6','9')}}

def analyze(folder):
    bench=dict(tests())
    trial,keep=order_trials(bench)
    cases={**bench,**trial}
    rule={k:np.array([cheap_rule(f,h) for f,h in zip(x,q)]) for k,(x,q,y) in cases.items()}
    extra=[]
    raw={}
    for seed in CFG["seeds"]:
        for arm in CFG["arms"]:
            tag=f'{arm}_{seed}'
            with np.load(folder/'weights'/(tag+'.npz'),allow_pickle=False) as f:
                p=dict(f)
            pred=all_predictions(p,p.pop('ema'),arm,cases)
            raw[tag]=pred
            extra.append(dict(arm=arm,seed=seed,**extra_stats(pred,bench,trial,keep)))
    csv_write(folder/'extra_counts.csv',extra)
    # All test prompts plus their model predictions; grouped for direct auditing.
    with (folder/'examples.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['case','row_1based','text','gold','rule_first_go',*raw])
        for k,(x,q,y) in cases.items():
            for i in range(len(y)):
                w.writerow([k,i+1,show(x[i],q[i]),CN[y[i]],CN[rule[k][i]],
                          *(CN[p[k][i]] for p in raw.values())])
    counts=list(csv.DictReader((folder/'counts.csv').open(encoding='utf-8-sig')))
    rows=[]
    for a,d in zip(counts,extra):
        assert a['arm']==d['arm'] and int(a['seed'])==d['seed']
        rows.append({**a,**d})
    keys=['held_swap_pair','held_change_pair','held_query_pair','held_both_orders','held_long',
          'move_twice','move_then_wish','order_6_pair','order_9_pair',
          'known_swap_pair','known_change_pair','known_long']
    n={k:len(keep) for k in keys}
    for k in ('move_twice','order_6_pair','order_9_pair'):
        n[k]=int(keep.sum())
    n['move_then_wish']=int((~keep).sum())
    rule_scores={**metrics(rule,bench),**extra_stats(rule,bench,trial,keep)}
    summary={}
    vals={}
    for arm in CFG['arms']+['rule_first_go']:
        family=[z for z in rows if z['arm']==arm] if arm!='rule_first_go' else [rule_scores]
        summary[arm]={}
        for k in keys:
            raw_scores=[int(z[k]) for z in family]
            v=np.array(raw_scores)*100/n[k]
            summary[arm][k]=dict(correct=sum(raw_scores),n=len(v)*n[k],per_seed_correct=raw_scores,
                                 mean_pct=float(v.mean()),min_pct=float(v.min()),max_pct=float(v.max()))
            vals[arm,k]=v
    change={k:(vals['ce_jepa',k]-vals['ce',k]).round(4).tolist() for k in keys}
    passed=all((vals['jepa',k]>=80).all() and (vals['jepa',k]-vals['permuted',k]>=30).all()
               for k in ['held_swap_pair','held_change_pair'])
    write(folder/'summary.json',dict(primary_screen=bool(passed),trials_per_model=n,
               scores=summary,paired_ce_jepa_minus_ce_pp=change))
    print('Metric, denominator per seed, arms (CE, joint, shuffled joint, JEPA, shuffled JEPA, first-move rule)')
    for k in keys:
        print(k,n[k],*(round(summary[arm][k]['mean_pct'],3) for arm in summary))
    print('Pass:',passed,'Paired percentage-point differences',change)
    return summary

if __name__=='__main__':
    analyze(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
