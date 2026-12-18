from simulate import Memory,life,factors,BLOCK,ARMS
def run():
    # The micro-tests act on abstract records, no world state enters the rule.
    def cues(sequence):
        return factors([e+BLOCK*int(v) for e,v in sequence],1)
    examples={'no_history':[],'other_stable':[(2,0)]*5,'other_switches':[(2,i%2) for i in range(5)],
             'new_contradiction':[(1,0)],'repeat_1':[(1,1)],'repeat_2':[(1,1),(1,1)]}
    for (name,seq),expected in zip(examples.items(),[8,16,4,4,16,32]):
        signal=cues(seq)
        assert life('VPR',signal)==expected
        print(name,signal[:3],expected)
    for f,n in [('F4',4),('F8',8),('F16',16),('F32',32),('Fn',16)]:
        mem=Memory(f,16)
        mem.observe(480,True)
        for j in range(n):
            assert mem.blocked()=={480}
            mem.observe(1,False)
        assert not mem.blocked()
    for arm in ARMS:
        mem=Memory(arm,4)
        mem.observe(1,True);mem.observe(1,False)
        assert not mem.blocked()
        for e in range(1,6):mem.observe(e,True)
        if not arm.startswith('C'):assert 1 not in mem.blocked()
    print('Lifetime, expiry, clearance, eviction checks passed')
if __name__=='__main__':run()
