"""Offline, read-only cross-check of the published data."""
from pathlib import Path
from hashlib import sha256
import os,sys,subprocess,json,re,csv,gzip
ROOT=Path(__file__).resolve().parent
def integrity():
    for line in (ROOT/'SHA256SUMS').read_text(encoding='utf8').splitlines():
        wanted,p=line.split('  ',1)
        assert sha256((ROOT/p).read_bytes()).hexdigest()==wanted,p
def check():
    integrity()
    for test in ['unit','validate','summarize','diagnostic','extension','trace']:
        subprocess.run([sys.executable,'-B',test+'.py'],cwd=ROOT,check=True)
    html=(ROOT/'N-MIND_INTENT-03B.html').read_text(encoding='utf8')
    assert json.loads(re.search('id="records" type="application/json">(.+?)</script>',html)[1])==json.loads((ROOT/'trace.json').read_text())
    with gzip.open(ROOT/'extra_episodes.csv.gz','rt',encoding='utf8') as f:
        assert sum(int(row['steps']) for row in csv.DictReader(f))==1599517
    with (ROOT/'summary.csv').open(encoding='utf8') as f:
        summary={(r['policy'],r['n'],r['schedule'],r['noise'],r['arm']):r for r in csv.DictReader(f)}
    with (ROOT/'contrasts.csv').open(encoding='utf8') as f:
        for r in csv.DictReader(f):
            if r['metric']!='focus':continue
            key=tuple(r[k] for k in ['policy','n','schedule','noise'])
            a,b=[summary[key+(r[k],)] for k in ('left','right')]
            assert int(a['focus_hits'])-int(b['focus_hits'])==int(r['wins'])-int(r['losses'])
    integrity()
    print('INTENT-03B checks passed. 838656 episodes. Zero neural updates.')
if __name__=='__main__':
    if not __debug__:sys.exit('Enable assertions')
    check()
