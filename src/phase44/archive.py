"""Seal one immutable local stage archive. Keep large files out of Git."""
from pathlib import Path
import hashlib,tarfile,sys
from src.env.__main__ import git

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):
            h.update(block)
    return h.hexdigest()

def seal(stage):
    assert stage in [str(i) for i in range(441,449)]
    src=Path('runs/phase44')/stage
    dst=Path('runs/phase44_backups')
    dst.mkdir(exist_ok=True)
    bundle=dst/f'{stage}-v1.tar'
    with (src/'SHA256SUMS').open('x') as f:
        for p in sorted(src.rglob('*')):
            if p.is_file() and p.name!='SHA256SUMS':
                print(digest(p),p.relative_to(src),sep='  ',file=f)
    with tarfile.open(bundle,'x') as tf:
        tf.add(src,arcname=str(src))
    code=git('rev-parse','HEAD')
    line=f'| {stage} | `{code}` | [原始数据]({src}) | `{bundle}` | `{digest(bundle)}` |'
    print(line)
    with open('VERSION_HISTORY.md','a') as f:
        print(line,file=f)

if __name__=='__main__':
    seal(sys.argv[1])
