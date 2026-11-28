from pathlib import Path
import hashlib
import sys
root=Path(__file__).resolve().parents[1]
manifest=Path(sys.argv[1]) if len(sys.argv)>1 else root/'SHA256SUMS.txt'
if not manifest.is_absolute(): manifest=root/manifest
errors=[]; n=0
for line in manifest.read_text().splitlines():
    if not line.strip(): continue
    expected, rel=line.split('  ',1); p=root/rel; n+=1
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=expected: errors.append(rel)
print(f'{n-len(errors)}/{n} files verified')
if errors:
    print('\n'.join(errors)); raise SystemExit(1)
