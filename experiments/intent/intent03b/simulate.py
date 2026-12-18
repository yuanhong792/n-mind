"""Bounded explicit state, CPU only. No optimization or online parameter updates."""
from core import *
from concurrent.futures import ProcessPoolExecutor

def factors(raw,target):
    last={}
    changes=comparisons=k=b=repeat=0
    for v in raw:
        if not v: continue
        edge=v&MASK
        stop=bool(v&BLOCK)
        if edge==target:
            k+=1
            b+=stop
            repeat=min(2,repeat+1) if stop else 0
        else:
            if edge in last:
                comparisons+=1
                changes+=int(last[edge]!=stop)
            last[edge]=stop
    v=0 if comparisons<4 else (1 if 8*changes<=comparisons else (-1 if 3*changes>=comparisons else 0))
    return v,-int(b*2<k),repeat,comparisons,changes,k,b

def life(arm,signals):
    v,p,r=signals[:3]
    exp=3+('V' in arm)*v+('P' in arm)*p+('R' in arm)*r
    return 1<<max(1,min(5,exp))

class Memory:
    def __init__(self,arm,n):
        self.arm=arm
        self.full=arm.startswith('C')
        self.fixed=(n if arm=='Fn' else int(arm[1:])) if arm.startswith('F') else 0
        self.log=array('H',[0])*(int(arm[1:]) if self.full else (0 if self.fixed else 32))
        self.live=array('H',[0])*(0 if self.full else 4)
        assert self.live.itemsize==2
    def blocked(self):
        if self.full:
            recent={v&MASK:v&BLOCK for v in self.log if v}
            return frozenset(e for e in recent if recent[e])
        return frozenset(v&MASK for v in self.live if v)
    def observe(self,e,flag):
        ttl=0
        if not self.full:
            left=[v-512 for v in self.live if (v>>9)>1 and v&MASK!=e]
            if flag:
                ttl=self.fixed or life(self.arm,factors(self.log,e))
                left.append(e|(ttl<<9))
            if len(left)>4:left.pop(0)
            self.live[:]=array('H',[0]*(4-len(left))+left)
        if self.log:
            self.log[:-1]=self.log[1:]
            self.log[-1]=e|(BLOCK if flag else 0)
        return ttl

def run(mem,pick,s,g,hidden,errors):
    hits=active=stale=nrflip=0
    moves=[]
    leases=[]
    for bit in errors:
        avoid=mem.blocked()
        a,y,e=pick(s,g,avoid)
        real=e in hidden
        flag=real^(bit=='1')
        ttl=mem.observe(e,flag)
        if ttl:leases.append(str(ttl.bit_length()-1))
        nrflip+=bit=='1'
        hits+=real
        active+=len(avoid)
        stale+=len(avoid-hidden)
        moves.append(DIRECTIONS[a])
        if not real:s=y
        if s==g:break
    return (int(s==g),len(moves),hits,nrflip,active,stale,''.join(moves),''.join(leases))
FIELDS='n case policy schedule noise arm trip ok steps hits flips active stale actions exponents'.split()
@lru_cache(None)
def engine(n):
    grid=Grid(n)
    methods={'plan':grid.plan}
    if n==4:methods.update({str(seed):rank_policy(grid,r) for seed,r in frozen_rankings().items()})
    return grid,methods
def simulate(w):
    n,i=int(w['n']),int(w['case'])
    grid,methods=engine(n)
    s,g,hidden,noise=unpack(w)
    buf=io.StringIO()
    out=csv.writer(buf,lineterminator='\n')
    clean=['0'*grid.budget]*12
    for pol,func in methods.items():
        pick=lru_cache(maxsize=16384)(func)
        for schedule,pattern in SCHED.items():
            for pc,flips in ((0,clean),(10,noise)):
                for arm in ARMS:
                    mem=Memory(arm,n)
                    for j,symbol in enumerate(pattern):
                        result=run(mem,pick,s,g,hidden[symbol],flips[j])
                        out.writerow([n,i,pol,schedule,pc,arm,j+1,*result])
        pick.cache_clear()
    return buf.getvalue().encode()
def main():
    before=source_hashes()
    ww=list(readcsv('worlds.csv'))
    raw=hashlib.sha256()
    with ProcessPoolExecutor(max_workers=3) as pool, (ROOT/'episodes.csv.gz').open('wb') as f:
        with gzip.GzipFile(filename='',fileobj=f,mode='wb',compresslevel=5,mtime=0) as z:
            h=(','.join(FIELDS)+'\n').encode()
            z.write(h);raw.update(h)
            for j,b in enumerate(pool.map(simulate,ww)):
                z.write(b);raw.update(b)
                if (j+1)%128==0:print(j+1,'world pairs',flush=True)
    assert before==source_hashes()
    save('run.json',dict(sources=before,changes=0,updates=0,episodes_sha256_uncompressed=raw.hexdigest(),
                         protocol=sha((ROOT/'protocol.md').read_bytes()),worlds=sha((ROOT/'worlds.csv').read_bytes())))
if __name__=='__main__':
    if not __debug__:sys.exit('Enable assertions')
    main()
