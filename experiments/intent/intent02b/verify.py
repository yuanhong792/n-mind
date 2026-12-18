"""One-command, read-only reproduction from the extracted directory."""
from pathlib import Path
from hashlib import sha256
import sys
sys.dont_write_bytecode=True
if not __debug__: raise SystemExit('Use normal Python, with assertions enabled.')
root=Path(__file__).resolve().parent
def digest():
    for row in (root/'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        wanted,name=row.split('  ',1)
        assert sha256((root/name).read_bytes()).hexdigest()==wanted, name
digest()
import audit,event,recovery,check
for stage in (audit,event,recovery,check):
    for name,t in stage.run().items():
        assert (root/name).read_text(encoding='utf8')==t,name
    print(stage.__name__,'OK')
digest()
print('INTENT-02B | 352 histories | 32 twin pairs | 2304 rollouts | 0 training updates')
