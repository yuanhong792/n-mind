"""Recompute all deterministic checks. No files are changed. Timing is observational."""
from pathlib import Path
import sys,json,hashlib,subprocess
ROOT=Path(__file__).resolve().parent

def checksum():
    for line in (ROOT/'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        h,p=line.split('  ',1)
        assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p

def run():
    if not __debug__:sys.exit('Use Python without -O.')
    checksum()
    for cmd in (['verify.py'],['verify.py','--extra'],['analyze.py'],['horizon.py']):
        subprocess.run([sys.executable,'-B',*cmd],cwd=ROOT,check=True)
    timings=json.loads((ROOT/'timing.json').read_bytes())
    assert len(timings['rows'])==24
    for row in timings['rows']:
        assert row['median_us']>0 and row['p95_us']>=row['median_us']
        assert row['slot_bytes']=={'A':0,'C':32,'D16':32}.get(row['mode'],8)
    checksum()
    print('All deterministic checks passed. Timings are stored measurements. No weight updates.')
if __name__=='__main__':run()
