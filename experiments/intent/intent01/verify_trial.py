"""Recheck the previous trial using its 768 per-step metrics, without fitting."""
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

BASE = Path(__file__).resolve().parent
LEDGER_HASH = '1f39560c0d851acacbc6b6dd0aeb9e5840df636396eaace919bed0a0f2a34a5f'


def ledger_bytes():
    records = []
    with (BASE / 'trial' / 'steps.csv').open(encoding='utf-8', newline='') as f:
        for v in csv.DictReader(f):
            key = dict(id=int(v['id']), seed=int(v['seed']), arm=v['arm'], step=int(v['step']))
            records.append(dict(**key, event='reserve', elapsed_s=float(v['start_s']),
                                batch=v['batch'], before=v['before']))
            records.append(dict(**key, event='complete', elapsed_s=float(v['end_s']),
                                after=v['after'], loss=float(v['loss']), goal=float(v['goal']),
                                forward=float(v['forward']), local=float(v['local']) if v['local'] else None))
    assert len(records) == 1536
    return ''.join(json.dumps(record) + '\n' for record in records).encode('utf-8')


if __name__ == '__main__':
    if not __debug__:
        sys.exit('Enable assertions.')
    raw = ledger_bytes()
    assert hashlib.sha256(raw).hexdigest() == LEDGER_HASH
    with TemporaryDirectory() as folder:
        root = Path(folder)
        for name in ('run.py', 'prereg.md', 'probe.py'):
            shutil.copyfile(BASE / name, root / name)
        shutil.copytree(BASE / 'trial', root / 'trial')
        (root / 'trial' / 'ledger.jsonl').write_bytes(raw)
        subprocess.run([sys.executable, '-B', 'run.py'], cwd=root, check=True)
