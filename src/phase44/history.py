"""Inventory and recompute archived summaries without writing to old runs."""
from pathlib import Path
import csv,ast,hashlib,torch
from scripts.p3_report import run
out=Path("runs/phase44/441")
run(Path('runs/p3_001'),out/'recheck310',False)
for p in (out/'recheck310').iterdir():
    assert p.read_bytes()==(Path('reports/p3_001')/p.name).read_bytes(),p
with (out/'inventory.tsv').open('w') as f:
    for folder in [next(Path('.').glob('BMF*/BMF*V2.1')),Path('src'),*Path('runs').glob('legacy_*'),*Path('runs').glob('p?_00?')]:
        for p in sorted(folder.rglob('*')):
            if not p.is_file() or '__pycache__' in str(p): continue
            raw=p.read_bytes()
            note=''
            if p.suffix=='.py':
                note=','.join(x.name for x in ast.parse(raw).body if hasattr(x,'name'))
            if p.suffix=='.csv':
                note=sum(1 for _ in csv.reader(raw.decode('utf-8-sig',errors='replace').splitlines()))
            if p.suffix=='.pt' and 'p3_001' in str(p):
                ck=torch.load(p,map_location='cpu',weights_only=True)
                note=(ck['seed'],ck.get('branch','l0'),ck.get('round',ck.get('epoch')))
            print(p,len(raw),hashlib.sha256(raw).hexdigest(),note,sep='\t',file=f)
print('P3 archived tables, labels, validation episodes and weights checked')
