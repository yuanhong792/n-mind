"""Read-only validation of all three INTENT studies. No training or remote I/O."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def check_hashes(folder):
    for row in (folder / 'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        expected, name = row.split('  ', 1)
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == expected, name


def check(folder, script, *args, against=None):
    command = [sys.executable, '-B', script, *args]
    if against:
        result = json.loads(subprocess.check_output(command, cwd=folder))
        expected = json.loads((folder / against).read_bytes())
        if script == 'probe.py':
            for obj in (result, expected):
                obj.pop('numpy_version', None)
        assert result == expected, script
        print('PASS', against, flush=True)
    else:
        subprocess.run(command, cwd=folder, check=True)


if __name__ == '__main__':
    if not __debug__:
        sys.exit('Enable assertions.')
    one, two, extra = [ROOT / name for name in ('intent01', 'intent02', 'intent02b')]
    for folder in (one, two, extra):
        check_hashes(folder)
    check(one, 'audit.py', '--check')
    check(one, 'verify.py')
    check(one, 'probe.py', against='smoke.json')
    check(one, 'verify_trial.py')
    check(one, 'challenge.py', against='trial/challenge.json')
    check(one, 'memory_check.py', against='trial/memory.json')
    check(two, 'verify.py')
    check(two, 'replay.py')
    check(extra, 'verify.py')
    for folder in (one, two, extra):
        check_hashes(folder)
    print('PASS all three studies. No additional training.')
