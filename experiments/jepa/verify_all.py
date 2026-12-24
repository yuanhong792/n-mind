"""Offline verification of the two published JEPA studies. Does not train."""
from pathlib import Path
import argparse
import csv
import hashlib
import gzip
import json
import os
import subprocess
import sys
import shutil
import tempfile

ROOT = Path(__file__).resolve().parent
V1, V2 = ROOT / '01_binding', ROOT / '02_state'
def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))

def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))

def aggregate():
    src = V2/'results'
    first = read_json(V1/'results/summary.json')['scores']['jepa']
    scores = read_json(src/'summary.json')['summary']
    data = {}
    for arm, series in scores.items():
        data[arm] = {}
        for k in ('reverse6','reverse9','two','end3','perfect','twins','zero'):
            samples = series[k]
            data[arm][k] = [sum(samples['counts']), len(samples['counts'])*samples['n']]
    assert data['v1_original']['reverse6'] == [first['order_6_pair']['correct'],first['order_6_pair']['n']]
    def total(file, arm, metric, size, people=None):
        rows = [r for r in read_rows(src/file) if (not arm or r['arm']==arm) and
                (people is None or int(r['people'])==people)]
        assert sorted(int(r['seed']) for r in rows)==[11,23,37,53,71]
        return [sum(int(r[metric]) for r in rows),sum(int(r[size]) if isinstance(size,str) else size for r in rows)]
    return {
        'date':'2026-12-24',
        'count_format':['correct','evaluations_on_shared_tasks_across_seeds'],
        'seeds':[11,23,37,53,71],
        'v1_jepa':{k:[v['correct'],v['n']] for k,v in first.items()},
        'v2':data,
        'extra':{
            'all_correct_after_128':{arm:{str(h):total('load.csv',arm,'all128','stories',h)
                for h in (3,6,12,18,24)} for arm in ('state_original','state_repeat')},
            'original_wish256':total('wish.csv','state_original','w256','n'),
            'indirect_both':total('indirect.csv','indirect','both','n'),
            'indirect_all_six':total('indirect.csv','indirect','all_six','n'),
            'no_read_both':total('indirect.csv','no_read','both','n'),
            'cut_at_visit_only_both':total('extra.csv',None,'cut_pairs',1200),
            'mixed_perfect':total('extra.csv',None,'perfect',512)
        }
    }

def verify_archive():
    lines=(ROOT/'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    for row in lines:
        digest,rel=row.split('  ',1)
        actual=hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()
        if digest!=actual:
            raise ValueError('Checksum mismatch: '+rel)
    if read_json(ROOT/'results.json')!=aggregate():
        raise ValueError('Counts disagree with results.json')
    for old in (V2/'reference').glob('jepa_*.npz'):
        assert old.read_bytes()==(V1/'results/weights'/old.name).read_bytes()
    print(f'Checked {len(lines)} files, overall counts and shared first-stage snapshots.',flush=True)

def run(folder,*args):
    print('Running',folder.name,*args,flush=True)
    subprocess.run(args,cwd=folder,check=True,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1'))

def main():
    if not __debug__:
        raise RuntimeError('Use the default interpreter without -O.')
    opt=argparse.ArgumentParser()
    opt.add_argument('--quick',action='store_true',help='Check integrity and aggregate counts only')
    opt.add_argument('--js', action='store_true',help='Also test the two offline pages with Node.js')
    args=opt.parse_args()
    verify_archive()
    if not args.quick:
        run(V1,sys.executable,'-B','run.py','--verify')
        # Regenerate extra diagnostics in an isolated temporary copy.
        with tempfile.TemporaryDirectory() as tmp:
            result=Path(tmp)/'results'
            shutil.copytree(V1/'results/weights',result/'weights')
            shutil.copyfile(V1/'results/counts.csv',result/'counts.csv')
            run(V1,sys.executable,'-B','diagnostics.py',str(result))
            assert read_json(result/'summary.json')==read_json(V1/'results/summary.json')
            with gzip.open(V1/'results/examples.csv.gz','rt',encoding='utf8') as f:
                assert f.read()==(result/'examples.csv').read_text(encoding='utf-8-sig')
        for script in ['probes.py','stress.py','indirect.py','indirect_extra.py']:
            run(V2,sys.executable,'-B',script,'--verify')
    if args.js:
        run(V1,'node','verify_js.cjs')
        run(V2,'node','verify_page.cjs')
    print('JEPA archive checks passed. No training steps performed.')

if __name__=='__main__':
    main()
