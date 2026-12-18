from core import *
def make():
    for n in SHAPES:
        grid=Grid(n)
        for i in range(NMAP):
            seed=SEEDS[i//64]
            rng=random.Random(seed*100000+n*1000+i%64)
            s,g=rng.choice(grid.pairs)
            x=grid.sample(rng)
            y=grid.sample(rng)
            while y==x:y=grid.sample(rng)
            flip=tuple(''.join('1' if rng.random()<.1 else '0' for _ in range(grid.budget)) for _ in range(12))
            yield dict(n=n,case=i,seed=seed,start=s,goal=g,budget=grid.budget,
                       X=' '.join(map(str,sorted(x))),Y=' '.join(map(str,sorted(y))),
                       distX=grid.hops(s,g,x),distY=grid.hops(s,g,y),flip='|'.join(flip))
def keys(rows):
    return {tuple(str(w[t]) for t in ['n','start','goal','X','Y']) for w in rows}
if __name__=='__main__':
    ww=list(make())
    assert len(keys(ww))==384
    csvfile('worlds.csv',ww)
