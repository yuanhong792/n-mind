"""Supplementary matched-time comparison. All counts refer to the same run indices."""
from engine import ROOT, readcsv, csvfile, NMAP
from collections import defaultdict
from itertools import groupby
import sys
import numpy as np
def main(write=False):
    table=defaultdict(lambda:defaultdict(list))
    def key(r):return r['policy'],int(r['n']),int(r['case']),int(r['noise'])
    for batch,prefix in [('main',''),('extra','extra_')]:
        for (policy,n,i,noise),group in groupby(readcsv(prefix+'episodes.csv.gz'),key=key):
            cases={(r['series'],r['mode'],int(r['run'])):int(r['ok']) for r in group}
            ctrl='plan' if policy=='plan' else 'frozen'
            for seq,mode,j in cases:
                if j not in (4,7):continue
                a,b,c=(cases[seq,mode,j+k] for k in (0,1,2))
                table[batch,n,ctrl,noise,seq,mode][i].append([a,b,c,max(a,b,c),min(a,b,c),a+b+c])
    stats={}
    out=[]
    for k,rows in sorted(table.items()):
        batch,n,ctrl,noise,seq,m=k
        z=np.asarray([rows[i] for i in range(NMAP)],dtype=np.int64)
        stats[k]=z
        size=z.shape[0]*z.shape[1]
        out.append(dict(batch=batch,n=n,policy=ctrl,noise=noise,series=seq,mode=m,windows=size,
                        **dict(zip(('first','second','third','any','all_three','successes'),map(int,z.sum((0,1)))))))
    res=[]
    idx=np.random.default_rng(7310947).integers(0,NMAP,(2000,NMAP))
    for key in sorted({k[:-1] for k in table}):
        batch,n,ctrl,noise,seq=key
        for a,b in [('D16','C'),('C','B'),('D16','D')]+([('F16','C')] if batch=='extra' else []):
            dz=stats[key+(a,)]-stats[key+(b,)]
            for field,ix in [('first',0),('any',3),('all_three',4),('successes',5)]:
                scores=dz[:,:,ix].mean(axis=1)*100/(3 if ix==5 else 1)
                lo,hi=np.quantile(scores[idx].mean(axis=1),[.025,.975])
                res.append(dict(batch=batch,n=n,policy=ctrl,noise=noise,series=seq,pair=a+'-'+b,
                                metric=field,delta_pp=round(float(scores.mean()),4),lo_pp=round(float(lo),4),hi_pp=round(float(hi),4)))
    for name,rows in [('horizon.csv',out),('horizon_pairs.csv',res)]:
        if write:csvfile(name,rows)
        else:assert [{k:str(v) for k,v in r.items()} for r in rows]==list(readcsv(name))
    print('Matched windows, 1 / 2 / 3 trips and at least one success verified.')
if __name__=='__main__':
    if not __debug__:sys.exit('Use default Python assertions.')
    main('--write' in sys.argv)
