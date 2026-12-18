"""Paired descriptive statistics and a map-pair cluster bootstrap."""
from collections import defaultdict,Counter
from itertools import groupby
from engine import ROOT, readcsv, csvfile, CAP, NMAP, MODELS
import sys,io,math,csv
import numpy as np
def ratio(a,b):
    return round(100*a/b,4) if b else ''
def compare(data,series,blocks=2000):
    rows=[]
    for key,counts in sorted(data.items()):
        setname,policy,n,noise,scope=key
        pairs=[('D','B'),('D','C'),('E','D'),('D16','D'),('C','B')]
        if setname=='extra':
            pairs.extend([('F16','C'),('F16','D'),('Fn','D'),('Fn','C'),('Fn','F16'),('Fn','B')])
        for x,y in pairs:
            group=counts[x,y]
            assert len(group)==NMAP
            sizes={v['total'] for v in group.values()}
            assert len(sizes)==1
            size=sizes.pop()
            total=size*NMAP
            delta=np.array([group[i]['advantage'] for i in range(NMAP)])
            means=100*(delta[series].sum(1)/total)
            lo,hi=np.quantile(means,[.025,.975])
            rows.append(dict(batch=setname,policy=policy,n=n,noise=noise,scope=scope,pair=x+'-'+y,
                total=total,delta_pp=round(100*float(sum(delta))/total,4),
                lo_pp=round(float(lo),4),hi_pp=round(float(hi),4),
                wins=sum(v['wins'] for v in group.values()),losses=sum(v['losses'] for v in group.values()),
                identical_actions=sum(v['identical'] for v in group.values())))
    return rows

def main(write=False):
    ag=defaultdict(Counter)
    diffs=defaultdict(lambda:defaultdict(lambda:defaultdict(Counter)))
    def block(r):return r['policy'],int(r['n']),int(r['case']),int(r['noise'])
    for batch,pre in [('main',''),('extra','extra_')]:
        for (policy,n,i,noise),group in groupby(readcsv(pre+'episodes.csv.gz'),key=block):
            ctrl='plan' if policy=='plan' else 'frozen'
            rows={}
            for r in group:
                m,seq,j=r['mode'],r['series'],int(r['run'])
                z={f:int(r[f]) for f in ('ok','hits','steps','dist','cold','stale','active','occupied','changed','flips')}
                z['path']=r['actions']
                rows[m,seq,j]=z
            modes=list(CAP)+(['F16','Fn'] if pre else [])
            assert len(rows)==len(modes)*18
            if pre and n in (4,16):
                for seq in ['XXX','XYX']:
                    for j in range(1,10):
                        alt=rows['B' if n==4 else 'F16',seq,j]
                        assert rows['Fn',seq,j]['path']==alt['path']
            for m in modes:
                assert all(rows[m,'XXX',j]==rows[m,'XYX',j] for j in (1,2,3))
                for j in range(1,10):
                    if m=='A':
                        assert rows[m,'XYX',j]['path']==rows[m,'XYX',1 if j<=3 or j>6 else 4]['path']
                    for seq in ('XXX','XYX'):
                        z=rows[m,seq,j]
                        assert z['ok'] or z['steps']==2*n+1
                        assert z['steps']>=z['dist'] or not z['ok']
                        scopes=[seq]
                        if seq=='XYX' and j in (4,7):
                            scopes+=['shift','switch' if j==4 else 'return']
                        if seq=='XYX' and j in (1,3,6,9): scopes+=['run'+str(j)]
                        for scope in scopes:
                            key=batch,ctrl,n,noise,scope
                            c=ag[key+(m,)]
                            for fld in ('ok','hits','steps','dist','stale','active','occupied','changed','flips'):
                                c[fld]+=z[fld]
                            c['n']+=1
                            c['feasible']+=int(z['dist']<=2*n+1)
                            c['exact']+=int(z['ok'] and z['steps']==z['dist'])
                            if z['cold']>=0 and scope in ['shift','switch','return']:
                                c['cold']+=z['cold']
                                c['hurt']+=int(z['cold']==1 and not z['ok'])
                                c['help']+=int(z['cold']==0 and z['ok']==1)
                                k=next((t+1 for t in range(3) if rows[m,seq,j+t]['ok']),4)
                                c['first'+str(k)]+=1
                            if scope in ['XXX','XYX','shift','switch','return']:
                                for other in modes:
                                    if m==other:continue
                                    v=rows[other,seq,j]
                                    a=diffs[key][m,other][i]
                                    diff=z['ok']-v['ok']
                                    a['total']+=1
                                    a['advantage']+=diff
                                    a['wins']+=int(diff>0)
                                    a['losses']+=int(diff<0)
                                    a['identical']+=int(z['path']==v['path'])
    out=[]
    for (batch,ctrl,n,noise,scope,m),c in sorted(ag.items()):
        size=c['n']
        special=scope in ('shift','switch','return')
        if special:
            assert c['ok']==c['cold']+c['help']-c['hurt']==c['first1']
            assert sum(c['first'+str(t)] for t in range(1,5))==size
        out.append(dict(batch=batch,policy=ctrl,n=n,noise=noise,scope=scope,mode=m,ok=c['ok'],total=size,
            pct=ratio(c['ok'],size),feasible=c['feasible'],optimal=c['exact'],mean_steps=round(c['steps']/size,4),
            hits=c['hits'],steps=c['steps'],flips=c['flips'],active=c['active'],stale=c['stale'],
            stale_pct=ratio(c['stale'],c['active']),used_mean=round(c['occupied']/c['steps'],4),
            changed_pct=ratio(c['changed'],c['steps']),
            **{f:(c[f] if special else '') for f in ('cold','help','hurt','first1','first2','first3','first4')}))
    index=np.random.default_rng(7310947).integers(0,NMAP,(2000,NMAP))
    delta=compare(diffs,index)
    for name,rows in [('summary.csv',out),('pairs.csv',delta)]:
        if write:csvfile(name,rows)
        else:
            data=list(readcsv(name))
            assert [{k:str(v) for k,v in r.items()} for r in rows]==data
    print('Aggregate and paired checks passed',len(out),len(delta))
if __name__=='__main__':
    if not __debug__:sys.exit('Use default Python assertions.')
    main('--write' in sys.argv)
