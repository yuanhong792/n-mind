"""Second calculation using explicit sets of worlds and no bit-mask trees.
Reads results.json. Checks all worlds, all 32 schedules, all 4 policies,
both 12 and 24 feedback budgets. Reuses only the stable ordering convention.
"""
from itertools import permutations, product
from collections import defaultdict, Counter
from pathlib import Path
from statistics import mean
import json
from audit import order

D=json.loads(Path(__file__).with_name('results.json').read_text(encoding='utf-8'))
IDS=range(4)
TARGETS=list(product(IDS,repeat=2))
TR=[t for t in TARGETS if t[0]!=t[1]]
TE=[t for t in TARGETS if t[0]==t[1]]
BASE=list(permutations(IDS))
WORLDS=list(product(BASE,repeat=2))
truth={q:[(p[q[0]],r[q[1]]) for p,r in WORLDS] for q in TARGETS}

def direct(mode,seed):
    fixed={q:[TARGETS[k] for k in order(range(16),'candidates',seed,q)] for q in TR}
    rows=[(list(range(len(WORLDS))),{})]
    checkpoints=[]
    for r in range(2):
        for q in order(TR,'requests',seed,r):
            new=[]
            for ws,sent in rows:
                answers=Counter(truth[q][w] for w in ws)
                candidates=[g for g in fixed[q] if g not in sent.get(q,())]
                if mode=='adaptive_one_bit':
                    # Maximizing variance of a binary answer equals greedy balancing.
                    g=max(candidates,key=lambda z:answers[z]*(len(ws)-answers[z]))
                elif mode=='feasible_one_bit':
                    g=next((z for z in candidates if answers[z]),candidates[0])
                else:
                    g=candidates[0]
                updated={**sent,q:(*sent.get(q,()),g)}
                buckets=defaultdict(list)
                for w in ws:
                    got=truth[q][w]
                    result=(got[0]==g[0],got[1]==g[1]) if mode=='fixed_two_bits' else got==g
                    buckets[result].append(w)
                new.extend((group,updated) for group in buckets.values())
            rows=new
        assert sorted(w for ws,_ in rows for w in ws)==list(range(576))
        hits=sum(Counter(truth[q][w] for w in ws).most_common(1)[0][1] for q in TE for ws,_ in rows)
        checkpoints.append((hits/2304,sum(len(ws)==1 for ws,_ in rows)/576))
    return checkpoints

def main():
    if not __debug__: raise SystemExit('Enable assertions.')
    for mode,stats in D['composition']['policies'].items():
        vals=[direct(mode,seed) for seed in range(32)]
        for index,k in enumerate(('12','24')):
            a=[r[index][0] for r in vals]
            b=[r[index][1] for r in vals]
            expected={key:round(value,9) for key,value in dict(mean_accuracy=mean(a),
                      maximum=max(a),minimum=min(a),unique_fraction=mean(b)).items()}
            assert stats[k]==expected,(mode,k,stats[k],expected)
        print('PASS',mode,'12 / 24')
    # Without a semantic signal the hidden permutations are exchangeable.
    assert all(set(Counter(truth[q]).values())=={36} for q in TE)
    # Alternative path calculation via last exit from start, not stack erasure.
    for wrap in (False,True):
        name='torus' if wrap else 'wall'
        count=Counter()
        for s in TARGETS:
            for acts in product(((0,1),(0,-1),(1,0),(-1,0)),repeat=6):
                p=[s]
                for dx,dy in acts:
                    x,y=p[-1]
                    x,y=x+dx,y+dy
                    p.append((x%4,y%4) if wrap else (max(0,min(3,x)),max(0,min(3,y))))
                if p[-1]==s: continue
                def d(pos):
                    return sum(min((a-b)%4,(b-a)%4) if wrap else abs(a-b) for a,b in zip(pos,p[-1]))
                count['retained']+=1
                count['raw_progress']+=d(p[1])<d(s)
                count['skip_noop_progress']+=d(next(x for x in p if x!=s))<d(s)
                count['clean_progress']+=d(p[7-p[::-1].index(s)])<d(s)
        assert all(D[name]['counts'][key]==v for key,v in count.items())
        print('PASS',name,dict(count))
    print('PASS | No optimizer, no policy training.')
if __name__=='__main__': main()
