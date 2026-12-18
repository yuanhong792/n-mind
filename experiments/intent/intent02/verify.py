"""Read-only package validation. No parameters are fitted by this program."""
from pathlib import Path
import os, subprocess,sys
from task import BASE, sha, json
def main():
    if not __debug__: raise SystemExit('Use assertions.')
    if (BASE/'SHA256SUMS').exists():
        for item in (BASE/'SHA256SUMS').read_text().splitlines():
            h,p=item.split('  ',1)
            assert sha((BASE/p).read_bytes())==h,p
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
    for task,file in [('task','diagnostic'),('contrast','contrast'),('stochastic','stochastic'),('history_audit','label_audit')]:
        raw=subprocess.check_output([sys.executable,str(BASE/(task+'.py'))],cwd=BASE,env=env)
        assert json.loads(raw)==json.loads((BASE/(file+'.json')).read_bytes()),task
        print('PASS',task,flush=True)
    subprocess.run([sys.executable,str(BASE/'run.py')],cwd=BASE,env=env,check=True)
    if (BASE/'trial'/'cases.json').exists():
        diag=subprocess.check_output([sys.executable,str(BASE/'replay.py')],cwd=BASE,env=env)
        assert json.loads(diag)==json.loads((BASE/'trial'/'cases.json').read_bytes())
        print('PASS: independent neural action replay')
if __name__=='__main__':main()
