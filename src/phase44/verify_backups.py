"""Read each archive independently of the working run and verify all original payloads."""
from pathlib import Path
from hashlib import sha256
import re
import tarfile
from .archive import digest

def verify(path,stage):
    folder=Path('runs/phase44')/stage
    with tarfile.open(path,'r') as tar:
        manifest=tar.extractfile(str(folder/'SHA256SUMS')).read().decode()
        expected={line.split('  ',1)[1]:line.split('  ',1)[0] for line in manifest.splitlines()}
        assert manifest==(folder/'SHA256SUMS').read_text()
        found=set()
        for entry in tar.getmembers():
            if entry.isdir():
                continue
            assert entry.isfile()
            name=str(Path(entry.name).relative_to(folder))
            if name=='SHA256SUMS':
                continue
            assert name in expected and name not in found
            assert sha256(tar.extractfile(entry).read()).hexdigest()==expected[name]==digest(folder/name)
            found.add(name)
        assert found==set(expected)
        return len(found)

if __name__=='__main__':
    pairs=re.findall(r'`(runs/phase44_backups/(44[1-8])-v1.tar)` [|] `([a-f0-9]{64})`',
                     Path('VERSION_HISTORY.md').read_text())
    assert len(pairs)==8 and len({p[1] for p in pairs})==8
    for name,stage,hsh in pairs:
        path=Path(name)
        assert digest(path)==hsh
        print(stage,verify(path,stage),'payloads match the archive and original files')
