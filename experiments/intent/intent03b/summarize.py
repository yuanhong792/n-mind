"""Map-pair cluster bootstrap. Do not treat repeated runs or frozen seeds as independent."""
from core import *
from itertools import groupby
from collections import defaultdict,Counter
import numpy as np

def wr(name,rows):
    if '--write' in sys.argv:csvfile(name,rows)
    else:assert list(readcsv(name))==[{k:str(v) for k,v in r.items()} for r in rows],name
def pct(a,b):return round(float(100*a/b),4) if b else ''
def analyze():
    dataset={}
    process=defaultdict(Counter)
    split_by=lambda r:(int(r['n']),int(r['case']),r['policy'],r['schedule'],int(r['noise']),r['arm'])
    for (n,i,policy,s,no,m),rr in groupby(readcsv('episodes.csv.gz'),key=split_by):
        f=policy!='plan'
        pol='frozen' if f else 'plan'
        r=list(rr)
        assert [int(t['trip']) for t in r]==list(range(1,13))
        d=dataset.setdefault((pol,n,s,no),{})
        if m not in d:d[m]=np.zeros((128,3 if f else 1,12),np.int16)
        d[m][i,MODELS.index(int(policy)) if f else 0]=[int(t['ok']) for t in r]
        z=process[pol,n,s,no,m]
        for k,t in enumerate(r,1):
            for field in ('active','stale','steps','hits','flips'):
                value=int(t[field])
                z[field]+=value
                if k in (4,7,10):z['focus_'+field]+=value
            z.update(t['exponents'])
    sums=[]; pairs=[]; signals=[]
    rng=np.random.default_rng(310033)
    idx=rng.integers(0,128,size=(2000,128))
    weights=np.array([np.bincount(q,minlength=128) for q in idx],dtype=float)/128.
    def contrast(a,b):
        diff=(a.astype(float)-b.astype(float)).reshape((128,-1))
        by_case=diff.mean(1)*100
        lo,hi=np.quantile(weights@by_case,[.025,.975])
        return dict(delta=round(float(by_case.mean()),4),low=round(float(lo),4),high=round(float(hi),4),
            half1=round(float(by_case[:64].mean()),4),half2=round(float(by_case[64:].mean()),4))
    for (pol,n,s,no),d in sorted(dataset.items()):
        key=dict(policy=pol,n=n,schedule=s,noise=no)
        assert np.array_equal(d['Fn'],d['F'+str(n)])
        allmetrics={}
        for arm in ARMS:
            data=d[arm]
            windows=data[:,:,3:].reshape(128,-1,3)
            metrics=dict(focus=windows[:,:,0],overall=data.reshape(128,-1),any3=windows.max(2),all3=windows.min(2))
            if s!='static':metrics['after_change']=data[:,:,(3,6,9)] if s=='slow' else data[:,:,1:]
            allmetrics[arm]=metrics
            row=dict(**key,arm=arm)
            for title in ('focus','overall','any3','all3','after_change'):
                arr=metrics.get(title)
                row[title+'_hits']=int(arr.sum()) if arr is not None else ''
                row[title+'_total']=arr.size if arr is not None else ''
                row[title+'_pct']=pct(int(arr.sum()),arr.size) if arr is not None else ''
            row['focus_first_half']=int(metrics['focus'][:64].sum())
            row['focus_second_half']=int(metrics['focus'][64:].sum())
            z=process[pol,n,s,no,arm]
            for pre in ('','focus_'):
                for fld in ('active','stale','steps','hits','flips'):row[pre+('wall_hits' if fld=='hits' else fld)]=z[pre+fld]
                row[pre+'wrong_pct']=pct(z[pre+'stale'],z[pre+'active'])
            total=0;ttl=0
            for k in range(1,6):
                row['ttl'+str(2**k)]=z[str(k)]
                total+=z[str(k)]
                ttl+=z[str(k)]*(2**k)
            row['mean_ttl']=round(ttl/total,4) if total else ''
            assert row['focus_hits']<=row['focus_total'] and row['focus_pct']==pct(row['focus_hits'],row['focus_total'])
            sums.append(row)
        for a,b in [('VPR',m) for m in ARMS if m!='VPR']+[(m,'F8') for m in ('V','P','R','F4','F16','F32','Fn')]:
            for label,arr in allmetrics[a].items():
                other=allmetrics[b][label]
                pairs.append(dict(**key,metric=label,left=a,right=b,total=arr.size,wins=int((arr>other).sum()),losses=int((arr<other).sum()),**contrast(arr,other)))
        for label in ('focus','overall'):
            for factor in 'VPR':
                active=[m for m in ARMS[:8] if factor in m]
                passive=[m.replace(factor,'') or 'F8' for m in active]
                avg=lambda modes:np.mean([allmetrics[m][label] for m in modes],axis=0)
                signals.append(dict(**key,metric=label,factor=factor,**contrast(avg(active),avg(passive))))
    wr('summary.csv',sums);wr('contrasts.csv',pairs);wr('factorial.csv',signals)
    print('Verified',len(sums),'conditions,',len(pairs),'paired contrasts and',len(signals),'factor effects.')
if __name__=='__main__':
    if not __debug__:sys.exit('Enable assertions')
    analyze()
