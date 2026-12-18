"""Post-hoc diagnostic using the fixed final weights. No training or tuning.
Score independent rollouts, including an in-distribution wrong-goal test,
a start-to-goal distance breakdown, and every single hidden edge closure.
"""
from run import OUT,SEEDS,ARMS,fp
from probe import Probe,obs,HELD,states,step,distance,progress
from collections import Counter,deque
from itertools import product
import numpy as np, json
EDGES=tuple((s,t) for s,t in product(states,repeat=2) if s<t and distance(s,t)==1)
assert len(EDGES)==24
def move(s,a,barrier):
    t=step(s,a)
    if barrier is not None and (barrier==(s,t) or barrier==(t,s)): return s
    return t
def shortest(s,g,barrier):
    queue=deque([(s,0)])
    seen={s}
    while queue:
        v,d=queue.popleft()
        if v==g: return d
        for a in range(4):
            t=move(v,a,barrier)
            if t not in seen:
                seen.add(t)
                queue.append((t,d+1))
    raise ValueError
def rollout(table,s,g,cue,edge=None):
    path=[s]
    for _ in range(6):
        s=move(s,table[s,cue],edge)
        path.append(s)
        if s==g: break
    return path
def hits(p,g,lim): return int(g in p[:lim+1])
def run():
    report=json.loads((OUT/'report.json').read_text())
    barriers=[(s,g,e,shortest(s,g,e)) for s,g in HELD for e in EDGES]
    results=[]
    for record in report['trials']:
        seed=record['seed']
        arm=record['arm']
        net=Probe(seed)
        with np.load(OUT/f'{seed}_{arm}.npz',allow_pickle=False) as w:
            for j,p in enumerate(net.params()): p[:]=w[f'arr_{j}']
        assert fp(net.params())==record['final']
        # A cache of forward calls on every allowed observation, no labels or solver.
        policy={(s,g):int(net.choose(obs(s),obs(g)).argmax()) for s,g in product(states,repeat=2)}
        by_dist={i:Counter() for i in range(1,7)}
        wrong=0.
        timing=Counter()
        failures=[]
        demos=[]
        for s,g in product(states,repeat=2):
            if s==g: continue
            d=distance(s,g)
            p=rollout(policy,s,g,g)
            by_dist[d]['cases']+=1
            by_dist[d]['optimal']+=hits(p,g,d)
            by_dist[d]['six']+=hits(p,g,6)
            if d!=3: continue
            alternatives=[t for start,t in HELD if start==s and t!=g]
            assert alternatives
            wrong+=sum(hits(rollout(policy,s,g,h),g,3) for h in alternatives)/len(alternatives)
            if not hits(p,g,3):
                first=next(i+1 for i,(x,y) in enumerate(zip(p,p[1:])) if distance(x,g)<=distance(y,g))
                timing[first]+=1
                failures.append(dict(start=s,goal=g,path=p,first_nonprogress=first))
            demos.append(dict(start=s,goal=g,path=p))
        assert by_dist[3]['optimal']==record['direct']['reach_within_three']
        assert by_dist[3]['six']==record['direct']['reach_within_six']
        assert timing[1]==64-record['direct']['progress_first']
        changes=Counter()
        for s,g,e,d in barriers:
            p=rollout(policy,s,g,g,e)
            changes['total']+=1
            changes['reach_six']+=hits(p,g,6)
            if d==3:
                changes['three_possible']+=1
                changes['reach_three']+=hits(p,g,3)
            else:
                changes['detour_needed']+=1
                changes['detour_done']+=hits(p,g,6)
        assert fp(net.params())==record['final']
        results.append(dict(seed=seed,arm=arm,wrong_goal_three_rate=round(wrong/64,9),
                          first_wrong_step=dict(timing),by_distance=by_dist,hidden_edge=changes,
                          original_failures=failures,rollouts=demos))
    print(json.dumps(dict(scope='post hoc only',updates=0,trials=results),separators=(',',':')))
if __name__=='__main__': run()
