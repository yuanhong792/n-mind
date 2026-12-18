"""N-MIND | INTACT research: a finite-world, zero-training protocol audit.

Python 3.10+, stdlib only. Never reads a model, uses a network, or runs an optimizer.
The enumerator and the symbolic information bound are NOT agent implementations.
Run with python audit.py. The deterministic results.json lives next to this script.
"""
from itertools import product, permutations
from functools import lru_cache
from collections import Counter
from pathlib import Path
from statistics import mean
import json, sys, hashlib

V = tuple(range(4))
P = tuple(permutations(V))
B = tuple(product(V, repeat=2))
STEPS = ((1,0),(-1,0),(0,1),(0,-1))
def transition(p, a, wrap):
    def bound(v):
        return v % 4 if wrap else min(3, max(0, v))
    return tuple(bound(v+d) for v,d in zip(p,STEPS[a]))

def dist(s, g, wrap):
    diffs = [abs(v-w) for v,w in zip(s,g)]
    return sum(min(d,4-d) if wrap else d for d in diffs)

def erase(path):
    # A loop can be removed without shortest-path information in this static,
    # fully observable deterministic world. No random disturbance or hidden state.
    stack = []
    for p in path:
        if p in stack:
            stack = stack[:stack.index(p)+1]
        else:
            stack.append(p)
    return stack

def walks(wrap, horizon=6):
    """Uniform over all 16 starts and 4**6 action strings; compare same endpoints."""
    ans = Counter()
    lengths = Counter()
    by_distance = {d: Counter() for d in range(1,7)}
    table = {(s,a):transition(s,a,wrap) for s in B for a in V}
    for start in B:
        for seq in product(V, repeat=horizon):
            path = [start]
            for a in seq:
                path.append(table[path[-1],a])
            goal = path[-1]
            ans['all'] += 1
            if start == goal:
                ans['same_start_end'] += 1
                continue
            first_movement = next(p for p in path if p!=start)
            clean = erase(path)
            assert clean[0] == start and clean[-1] == goal
            assert len(set(clean)) == len(clean)
            assert all(any(table[s,a]==t for a in V) for s,t in zip(clean,clean[1:]))
            d = dist(start,goal,wrap)
            assert 0 < d <= len(clean)-1 <= horizon
            lengths[len(clean)-1] += 1
            for summary in [ans, by_distance[d]]:
                summary['retained'] += 1
                summary['raw_progress'] += dist(path[1],goal,wrap) < d
                summary['skip_noop_progress'] += dist(first_movement,goal,wrap) < d
                summary['clean_progress'] += dist(clean[1],goal,wrap) < d
                summary['raw_shortest'] += (d == horizon)
                summary['clean_shortest'] += (d == len(clean)-1)
                summary['raw_noop'] += (start == path[1])
                summary['first_destination_changed'] += (clean[1]!=path[1])
    assert ans['all'] == len(B)*4**horizon
    assert ans['retained'] + ans['same_start_end'] == ans['all']
    return dict(counts=dict(ans), rates={k:round(ans[k]/ans['retained'],9)
        for k in ['raw_progress','skip_noop_progress','clean_progress','raw_shortest','clean_shortest','raw_noop','first_destination_changed']},
        by_distance={str(d):dict(c) for d,c in by_distance.items() if c},clean_length_histogram=dict(lengths))

def mask_for(it):
    return sum((1<<i) for i,yes in enumerate(it) if yes)

def one_axis():
    # Known bijective prior, uniform over 24 worlds. Token and proposed class free.
    masks = tuple(mask_for(p[q]==c for p in P) for q in V for c in V)
    allmask = (1<<len(P))-1
    @lru_cache(None)
    def splits(m):
        return tuple(sorted({tuple(sorted((a,m^a))) for s in masks if (a:=m&s) and a!=m}))
    @lru_cache(None)
    def solve(m,k):
        # Independent optima. First objective maximizes correct answers to a
        # uniform AFTER-the-fact token (one decision per token); second counts
        # worlds in singleton leaves, i.e. unambiguous full-table identification.
        if k==0 or m.bit_count()==1:
            return (sum(max((m&s).bit_count() for s in masks[i:i+4]) for i in range(0,16,4)),
                    int(m.bit_count()==1))
        rows = [(solve(a,k-1),solve(b,k-1)) for a,b in splits(m)]
        return tuple(max(x[j]+y[j] for x,y in rows) for j in range(2))
    @lru_cache(None)
    def worst(m):
        if m.bit_count()==1: return 0
        return 1+min(max(worst(a),worst(b)) for a,b in splits(m))
    out=[]
    for k in range(7):
        correct,unique=solve(allmask,k)
        out.append(dict(queries=k,correct_out_of_96=correct,unique_out_of_24=unique,
                        best_test=correct/96,best_unique=unique/24))
    assert out[0]['best_test']==.25 and out[-1]['best_unique']==1
    assert next(d['queries'] for d in out if d['best_unique']==1)==worst(allmask)
    return dict(optimal_curve=out,minimum_worst_case_queries=worst(allmask))

# A schedule is independent of the true world. Fix ordering with an explicit,
# domain-separated SHA256 sort key to sidestep process-dependent hash() or PRNG.
def order(items, *context):
    def key(x):
        return hashlib.sha256(json.dumps([*context,x],separators=(',',':')).encode('ascii')).digest()
    return tuple(sorted(items,key=key))

def composed(n_schedules=32, rounds=8):
    """Two unknown independent permutations. No posterior fitting or training.
    Leaves partition all 576 possible worlds; no policy sees a true mapping.
    Fixed order of training requests, in every pass each request appears once.
    All schemes reject already-tested candidates for a given request, except
    that they can query redundant candidates when the answer is already fixed.
    """
    worlds = tuple(product(P,P))
    tr = tuple(q for q in B if q[0]!=q[1])
    te = tuple(q for q in B if q[0]==q[1])
    assert len(te)==4 and len(tr)==12 and set(tr).isdisjoint(te)
    assert all({q[i] for q in tr}==set(V) for i in [0,1])
    n=len(worlds)
    full=(1<<n)-1
    # Only the diagnostic enumerator knows the set of possible mappings.
    # It branches over all answers; none is singled out as the true mapping.
    axes = [[tuple(mask_for(pair[j][q]==a for pair in worlds) for a in V)
             for q in V] for j in [0,1]]
    yes={q: tuple(axes[0][q[0]][a] & axes[1][q[1]][b] for a,b in B) for q in B}
    assert all(sum(row)==full and all(v.bit_count()==36 for v in row) for row in yes.values())
    @lru_cache(None)
    def score(m):
        # Bayes top-1 correct count over all worlds in the leaf and 4 test requests.
        return sum(max((m&v).bit_count() for v in yes[q]) for q in te)
    def measure(leaves):
        s = sum(m.bit_count() for m,_ in leaves)
        combined=0
        for m,_ in leaves:
            assert not (combined&m)
            combined |= m
        assert s==n and combined==full
        unique = sum(m.bit_count()==1 for m,_ in leaves)
        accuracy = sum(score(m) for m,_ in leaves)/(4*n)
        return (accuracy,unique/n)
    def run(seed, mode):
        agendas = {q:order(tuple(range(16)), 'candidates',seed,q) for q in tr}
        leaves=[(full,{})]
        marks={0:measure(leaves)}
        for r in range(rounds):
            for i,q in enumerate(order(tr,'requests',seed,r)):
                nxt=[]
                for m,past in leaves:
                    prev=past.get(q,0)
                    options=tuple(a for a in agendas[q] if not (prev>>a)&1)
                    if mode=='feasible_one_bit':
                        # Only exclude known-impossible combinations. No entropy ranking.
                        a=next((a for a in options if m&yes[q][a]),options[0])
                    elif mode=='adaptive_one_bit':
                        # Greedy feedback balance, ties broken by same fixed agenda.
                        a=min(options,key=lambda a:abs(m.bit_count()-2*(m&yes[q][a]).bit_count()))
                    else:
                        a=options[0]
                    hist=past.copy()
                    hist[q]=prev|(1<<a)
                    y=m&yes[q][a]
                    if mode=='fixed_two_bits':
                        c=m&axes[0][q[0]][B[a][0]]
                        f=m&axes[1][q[1]][B[a][1]]
                        children=(y,c^y,f^y,m^(c|f))
                    else:
                        children=(y,m^y)
                    assert sum(t.bit_count() for t in children)==m.bit_count()
                    for t in children:
                        if t: nxt.append((t,hist))
                leaves=nxt
                k=r*12+i+1
                if k in (1,2,4,6,8,12,16,24,36,48,60,72,84,96):
                    marks[k]=measure(leaves)
                if len(leaves)==n:
                    assert measure(leaves)==(1.0,1.0)
                    for kk in (1,2,4,6,8,12,16,24,36,48,60,72,84,96):
                        if k<kk<=12*rounds: marks[kk]=(1.,1.)
                    return marks
        return marks
    out = {}
    trials = {}
    for mode in ['fixed_one_bit','feasible_one_bit','adaptive_one_bit','fixed_two_bits']:
        runs=[run(seed,mode) for seed in range(n_schedules)]
        stats={}
        for k in sorted(runs[0]):
            a=[r[k][0] for r in runs]
            u=[r[k][1] for r in runs]
            stats[k]=dict(mean_accuracy=round(mean(a),9),minimum=round(min(a),9),
                          maximum=round(max(a),9),unique_fraction=round(mean(u),9))
        assert stats[0]['mean_accuracy']==1/16
        assert all(b['mean_accuracy']>=a['mean_accuracy'] for a,b in zip(list(stats.values()),list(stats.values())[1:]))
        out[mode]=stats
        trials[mode]=[[v[0] for k,v in sorted(run.items())] for run in runs]
    advantage = {}
    for ix,k in enumerate(sorted(stats)):
        diffs = [x[ix]-y[ix] for x,y in zip(trials['adaptive_one_bit'],trials['feasible_one_bit'])]
        advantage[k] = dict(mean=round(mean(diffs),9),min=round(min(diffs),9),max=round(max(diffs),9),
                            wins=sum(d>0 for d in diffs),losses=sum(d<0 for d in diffs),ties=sum(d==0 for d in diffs))
    return dict(adaptive_minus_feasible=advantage,worlds=n,train_requests=tr,held_out_requests=te,schedules=n_schedules,policies=out)

def main():
    record = dict(scope='finite protocol audit, no trained network',model_loads=0,optimizer_steps=0,
                  seed_range=[0,31],walk_horizon=6,wall=walks(False),torus=walks(True),
                  token=one_axis(),composition=composed())
    data = json.dumps(record,indent=2,sort_keys=True,ensure_ascii=False)+'\n'
    target=Path(__file__).resolve().with_name('results.json')
    if '--check' in sys.argv:
        if target.read_bytes()!=data.encode(): raise SystemExit("Result mismatch.")
        print('PASS | All reproduced, byte for byte. No model updates.')
    else:
        target.write_bytes(data.encode())
        print('Wrote',target.name)
    print('Anchor budget for four tokens:',record['token']['minimum_worst_case_queries'])
    for case in ('wall','torus'):
        print(case,record[case]['rates'])
    for k in (0,4,8,12,24,48,96):
        print(k,*(f"{v[k]['mean_accuracy']:.3%}" for v in record['composition']['policies'].values()))

if __name__=='__main__':
    if not __debug__: raise SystemExit('Run without -O so self-checks are active.')
    main()
