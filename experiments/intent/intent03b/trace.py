"""Illustrative real trajectory, selected after scoring. No policy sees a true wall list."""
from simulate import *
def make():
    grid=Grid(16)
    s,g,roads,_=unpack(list(readcsv('extra_worlds.csv'))[17])
    sel=[r for r in readcsv('extra_episodes.csv.gz') if r['case']=='17' and r['schedule']=='fast' and r['noise']=='0' and int(r['trip'])<=4 and r['arm'] in ('VPR','Gmix')]
    data={'start':s,'goal':g,'n':16,'case':17,'trip':4,'blocked':[grid.edges[e-1] for e in sorted(roads['Y'])]}
    for mode in ['VPR','Gmix']:
        t=0;live={};log=deque(maxlen=32)
        for j,r in enumerate([r for r in sel if r['arm']==mode],1):
            x=s;history=[]
            env=roads['XYXY'[j-1]]
            for k,a in enumerate(r['actions'],1):
                live={e:v for e,v in live.items() if v[0]>t or (mode=='Gmix' and v[1]==j)}
                prior=sorted(live)
                guards=[e for e in live if live[e][0]<=t]
                aa,y,e=grid.plan(x,g,set(live))
                assert DIRECTIONS[aa]==a
                fail=e in env
                t+=1
                cues=factors(log,e)
                ttl=life('VPR',cues) if fail else 0
                history.append(dict(step=k,src=x,dest=y,pos=x if fail else y,dir=a,edge=e,hit=fail,
                                    advice=ttl,VPR=list(cues[:3]),active=prior,protected=guards))
                live={k:v for k,v in live.items() if k!=e and (v[0]>t or (mode=='Gmix' and v[1]==j))}
                if fail:
                    if len(live)==4:del live[next(iter(live))]
                    live[e]=(t+ttl,j)
                else:x=y
                log.append(e+512*fail)
            if j==4:data[mode]=history
    return data
if __name__=='__main__':
    data=make()
    if '--write' in sys.argv:save('trace.json',data)
    z=json.loads((ROOT/'trace.json').read_text())
    assert json.loads(json.dumps(data))==z
    print('Case 17 OK',z['start'],z['goal'])
