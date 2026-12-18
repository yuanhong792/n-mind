"""Single process; replay identical contexts, without the simulation memoization cache.
Different choices do not change the next input. Timings exclude the environment.
"""
from engine import readcsv,unpack,Grid,CAP,stored,mask,record,save,ROOT
from time import perf_counter_ns
import sys,os,platform,gc
import numpy as np
from collections import defaultdict

labels=list(CAP)+['F16','Fn']
def modes(n):
    return {label:('F'+str(n) if label=='Fn' else label) for label in labels}
def contexts():
    worlds={(int(w['n']),int(w['case'])):w for w in readcsv('extra_worlds.csv')}
    grids={n:Grid(n) for n in (4,8,16)}
    result=defaultdict(list)
    for r in readcsv('extra_episodes.csv.gz'):
        n,i,j=map(int,(r['n'],r['case'],r['run']))
        if i>=64 or r['policy']!='plan' or r['series']!='XYX' or r['mode']!=labels[i%8]:continue
        if int(r['noise'])!=10*((i//8)%2):continue
        w=worlds[n,i]
        x,g,hid,flips=unpack(w)
        active=hid['XYX'[(j-1)//3]]
        tick=[]
        for a,bit in zip(r['actions'],flips[j-1]):
            _,y,e=next(step for step in grids[n].neigh[x] if step[0]=='DURL'.index(a))
            flag=(e in active) ^ (bit=='1' and r['noise']=='10')
            tick.append((x,g,e,flag))
            if e not in active:x=y
        assert len(tick)==int(r['steps'])
        result[n,i].append(tick)
    assert len(result)==192 and all(len(z)==9 for z in result.values())
    return result

def time_all():
    table=contexts()
    output={'timing':'perf_counter_ns; 3 repeats; 64 map pairs per size; same replay inputs; no planner memoization',
            'source':'balanced policy traces, extra XYX, runs 4 and 7; fixed attempted edge for writes',
            'platform':platform.platform(),'python':platform.python_version(),'numpy':np.__version__,
            'rows':[]}
    for n in (4,8,16):
        grid=Grid(n)
        plan=grid.plan
        names=modes(n)
        for k,name in names.items():
            z=stored(name)
            for x,g,e,flag in table[n,0][0]:
                plan(x,g,mask(name,z))
                record(name,z,e,flag)
        samples=defaultdict(list)
        gc.disable()
        try:
            for rep in range(3):
                for i in range(64):
                    offset=(i+rep*3)%len(labels)
                    for label in labels[offset:]+labels[:offset]:
                        mode=names[label]
                        z=stored(mode)
                        for j,tick in enumerate(table[n,i],1):
                            if j in (4,7):
                                for x,g,e,flag in tick:
                                    st=perf_counter_ns()
                                    b=mask(mode,z)
                                    p=perf_counter_ns()
                                    plan(x,g,b)
                                    q=perf_counter_ns()
                                    record(mode,z,e,flag)
                                    end=perf_counter_ns()
                                    samples[label].append((end-st,p-st+end-q))
                            elif j<7:
                                for x,g,e,flag in tick:record(mode,z,e,flag)
        finally:gc.enable()
        assert len({len(z) for z in samples.values()})==1
        for label in labels:
            arr=np.array(samples[label])/1000
            buf=stored(names[label])
            row=dict(n=n,mode=label,per_repeat=len(arr)//3,slot_bytes=buf.itemsize*len(buf),
                     array_bytes=sys.getsizeof(buf),median_us=round(float(np.median(arr[:,0])),3),
                     p95_us=round(float(np.quantile(arr[:,0],.95)),3),
                     memory_median_us=round(float(np.median(arr[:,1])),3))
            output['rows'].append(row)
        print(n,len(arr)//3,'contexts',flush=True)
    save('timing.json',output)
if __name__=='__main__':time_all()
