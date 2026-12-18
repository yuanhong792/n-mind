"""Same reports for all signal calculations, drawn from fixed-eight-step traces."""
from core import *
from collections import Counter,defaultdict
from simulate import factors,life
def frac(u,v):return round(100*u/v,3) if v else ''
def main():
    tables=defaultdict(Counter)
    w={(int(v['n']),int(v['case'])):unpack(v) for v in readcsv('worlds.csv')}
    path={}
    for r in readcsv('episodes.csv.gz'):
        if r['arm']!='F8':continue
        n,i,j=int(r['n']),int(r['case']),int(r['trip'])-1
        if n not in path:path[n]=Grid(n).neigh
        s,g,roads,plans=w[n,i]
        sch,pc=r['schedule'],int(r['noise'])
        ctrl='plan' if r['policy']=='plan' else 'frozen'
        if j==0:log=deque(maxlen=32)
        c=tables[ctrl,n,sch,pc]
        blocked=roads[SCHED[sch][j]]
        for ch,flip in zip(r['actions'],plans[j]):
            _,y,e=next(z for z in path[n][s] if DIRECTIONS[z[0]]==ch)
            stop=e in blocked
            flag=stop^(pc==10 and flip=='1')
            if flag:
                signals=factors(log,e)
                v,p,rr,trials,disagree,k,b=signals
                c['count']+=1
                c['eligible']+=int(trials>=4)
                c['vplus']+=int(v==1)
                c['vminus']+=int(v==-1)
                c['pminus']+=int(p==-1)
                c['rplus']+=int(rr>0)
                c['length']+=life('VPR',signals)
                c['length2']+=life('PR',signals)
                c['length3']+=life('VR',signals)
                c['length4']+=life('VP',signals)
                c['false']+=int(not stop)
                c['raws']+=trials;c['flips']+=disagree
                c['known']+=int(k>0)
                c['err_sum']+=1-(b+1)/(k+2)
                c['short']+=int(life('VPR',signals)<8)
                c['long']+=int(life('VPR',signals)>8)
            log.append(e+512*flag)
            if not stop:s=y
    out=[]
    for (ctrl,n,s,pc),c in sorted(tables.items()):
        z=c['count']
        out.append(dict(policy=ctrl,n=n,schedule=s,noise=pc,reports=z,
            change_ratio=frac(c['flips'],c['raws']),**{k+'_pct':frac(c[k],z) for k in
            ('eligible','vplus','vminus','pminus','rplus','false','known','short','long')},
            mean_error=round(c['err_sum']/z,4),**{a:round(c[b]/z,4) for a,b in
            [('VPR','length'),('PR','length2'),('VR','length3'),('VP','length4')]}))
    if '--write' in sys.argv:csvfile('common_history.csv',out)
    else:assert list(readcsv('common_history.csv'))==[{k:str(v) for k,v in r.items()} for r in out]
    print('Common input diagnostic checked',len(out))
if __name__=='__main__':
    if not __debug__:sys.exit('Enable assertions')
    main()
