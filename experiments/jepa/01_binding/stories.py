"""Restricted Chinese micro-world. Only the generator knows states.
The network receives fixed-width Chinese bigrams and sentence boundaries.
"""
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/'design.json').read_text(encoding='utf8'))
NAMES="小明 小红 小江 小周 小刚 小丽 小美 小雪 小雨 小何 小悠 小唐 小石 小马 小月 小文 小青 小聪 小王 小赵 小张 小杨 小叶 小吴".split()
CITIES="北京 上海 广州 南京 成都 重庆 武汉 长沙 合肥 济南 杭州 宁波 福州 厦门 青岛 西安 兰州 苏州 天津 南宁 贵阳 昆明 大连 沈阳".split()
WORDS=NAMES+CITIES+"住在 住着 去了 想去 现在 在哪".split()
V={word:i for i,word in enumerate(WORDS)}
assert len(NAMES)==len(CITIES)==24 and len(V)==len(WORDS) and all(len(w)==2 for w in WORDS)
CN=np.array(WORDS)
# Groups exist ONLY in the data generator, not in the model.
split_rng=np.random.default_rng(661)
PS=split_rng.permutation(24).reshape(4,6)
LS=split_rng.permutation(24).reshape(4,6)+24
PG=np.argsort(PS.ravel())//6
LG=np.argsort(LS.ravel()-24)//6
def held(p,l):
    return PG[p]==LG[l-24]

def ordered(r,groups):
    """Random order of 6 entries per selected group."""
    return np.take_along_axis(groups, r.random(groups.shape).argsort(1), axis=1)

def make(r,b,novel=False):
    # Three distinct people, nine distinct cities. Two people share a
    # partition to make reciprocal swaps stay within the same split.
    g=r.integers(4,size=b)
    h=(g+r.integers(1,4,b))%4
    p=np.c_[ordered(r,PS[g])[:,:2], ordered(r,PS[h])[:,0]]
    if novel:
        u,v=g,h
    else:
        u=(g+r.integers(1,4,b))%4
        # v is chosen uniformly from groups other than u and h.
        z=r.random((b,4))
        z[np.arange(b),h]=-1
        z[np.arange(b),u]=-1
        v=z.argmax(1)
    first=ordered(r,LS[u]).reshape(b,3,2)
    last=ordered(r,LS[v])[:,:3]
    loc=np.concatenate((first,last[:,:,None]),axis=2)
    assert (held(p[:,None,:],loc)==novel).all()
    rev=r.integers(2,size=(b,3),dtype=bool)
    move=r.integers(2,size=(b,2,3),dtype=bool)
    order=r.random((b,3,3)).argsort(2)
    return p,loc,rev,move,order

def facts(p,l,rev):
    return np.stack([np.where(rev,l,p),np.where(rev,V['住着'],V['住在']),np.where(rev,p,l)],-1)
def updates(p,l,move):
    return np.stack([p,np.where(move,V['去了'],V['想去']),l],-1)
def arrange(x,order):
    return np.take_along_axis(x,order[:,:,None],axis=1)
def query(person):
    return np.stack([person,np.full_like(person,V['现在']),np.full_like(person,V['在哪'])],-1)
def goal(person,loc):
    return np.stack([person,np.full_like(person,V['住在']),loc],-1)
def show(x,q):
    return '。'.join(''.join(CN[row]) for row in x)+'。'+''.join(CN[q])+'？'
def parse(prompt):
    """Only segmentation. No extraction of roles, recency or answers."""
    lines=prompt.strip().removesuffix('？').split('。')
    if len(lines)<2 or not all(len(s)==6 for s in lines):
        raise ValueError("请用六字一句，句间用句号。最后一问为‘小明现在在哪？’这样的六个字。")
    z=np.array([[V[s[i:i+2]] for i in (0,2,4)] for s in lines])
    return z[:-1],z[-1]

def train_batches():
    r=np.random.default_rng(CFG['data_seed'])
    b=CFG['batch']
    rows=np.arange(b)
    for step in range(1,CFG['steps']+1):
        p,l,rev,m,o=make(r,b)
        j=r.integers(3,size=b)
        x=arrange(facts(p,l[:,0],rev),o[:,0])
        state=l[:,0]
        if step%2==0:
            x=np.concatenate([x,arrange(updates(p,l[:,1],m[:,0]),o[:,1])],1)
            state=np.where(m[:,0],l[:,1],state)
        person=p[rows,j]
        target=goal(person,state[rows,j])
        perm=np.arange(b)
        for group in range(4):
            ix=np.flatnonzero(PG[person]==group)
            perm[ix]=r.permutation(ix)
        # Keep person identity constant and break correspondence to the place.
        wrong=target.copy()
        wrong[:,2]=wrong[perm,2]
        assert not held(person,wrong[:,2]).any()
        yield x,query(person),target,wrong

def tests():
    r=np.random.default_rng(CFG['test_seed'])
    b=CFG['test_stories_per_split']
    for split in ['known','held']:
        p,l,rev,m,o=make(r,b,split=='held')
        def case(key,x,j,answer):
            return split+'_'+key,(x,query(p[:,j]),answer)
        base=arrange(facts(p,l[:,0],rev),o[:,0])
        yield case('base',base,0,l[:,0,0])
        yield case('other',base,1,l[:,0,1])
        yield case('order',base[:,::-1],0,l[:,0,0])
        sw=arrange(facts(p,l[:,0,[1,0,2]],rev),o[:,0])
        yield case('swap',sw,0,l[:,0,1])
        for did_move in (True,False):
            flags=m[:,0].copy()
            flags[:,0]=did_move
            more=arrange(updates(p,l[:,1],flags),o[:,1])
            yield case('go' if did_move else 'wish',np.concatenate([base,more],1),0,l[:,int(did_move),0])
        # Novel length: the queried person moves in wave one, then either
        # moves again or merely expresses an intention in the second wave.
        flags=m[:,0].copy()
        flags[:,0]=True
        x=np.concatenate([base,arrange(updates(p,l[:,1],flags),o[:,1]),
                          arrange(updates(p,l[:,2],m[:,1]),o[:,2])],1)
        yield case('long',x,0,np.where(m[:,1,0],l[:,2,0],l[:,1,0]))
