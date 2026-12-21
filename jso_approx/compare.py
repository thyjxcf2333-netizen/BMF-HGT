"""Compare numbers and tensors, ignoring commit-specific checkpoint metadata."""
from pathlib import Path
import sys
import torch

root=Path(__file__).parent/'records'
other=Path(sys.argv[1])
assert root.resolve()!=other.resolve()
for suffix in ('csv','pt','png'):
    paths=list(root.rglob('*.'+suffix))
    assert paths
    for p in paths:
        q=other/p.relative_to(root)
        if suffix=='pt':
            a,b=[torch.load(f,weights_only=True,map_location='cpu')['model'] for f in (p,q)]
            assert a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a),p
        else:
            assert p.read_bytes()==q.read_bytes(),p
    print('identical',suffix,len(paths))
