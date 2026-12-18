"""Verify the per-stage source manifests against the Git objects that contain each change."""
import subprocess
from .archive import digest
from .aggregate import REPORT
from .common import BASE,git,table,json,sha256

versions={442:'phase-442-complexity',443:'phase-443-longterm',444:'phase-444-hgt',
          445:'phase-445-ppo',446:'phase-446-ddqn',447:'phase-447-mcts',448:'fb69044'}

if __name__=='__main__':
    models=[]
    for stage,version in versions.items():
        commit=git('rev-parse',version+'^{commit}')
        assert commit
        out=BASE/str(stage)
        checked={}
        for path in sorted(out.glob('*_meta.json')):
            meta=json.loads(path.read_text())
            for filename,checksum in meta['files'].items():
                if filename not in checked:
                    blob=subprocess.check_output(['git','show',commit+':'+filename])
                    checked[filename]=sha256(blob).hexdigest()
                assert checked[filename]==checksum,(path,filename)
        print(stage,commit,len(checked),'source/config files verified')
        for path in sorted(out.rglob('*.pt')):
            models.append(dict(stage=stage,commit=commit,seed=44401,
                               filename=str(path.relative_to(BASE)),sha256=digest(path)))
    table(REPORT/'models.csv',models)
