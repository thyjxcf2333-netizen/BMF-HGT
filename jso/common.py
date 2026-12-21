import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
from .dag import P,C,L,ROOT,Instance,generate

OUT=Path(os.environ.get('JSO_OUTPUT',ROOT/'records'))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=2)+'\n')


def table(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def commit():
    return subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=ROOT).strip()


def config():
    return sha(json.dumps([P,C,L],sort_keys=True).encode())


def get_cases(n,group):
    path=OUT/'inputs'/f'{n}_{group}.jsonl'
    lock=json.loads((OUT/'inputs/manifest.json').read_text())
    if lock['config']!=config() or sha(path.read_bytes())!=lock['files'][path.name]:
        raise RuntimeError('changed configuration or instance')
    return [Instance.decode(row) for row in path.read_text().splitlines()]


def freeze():
    folder=OUT/'inputs'
    folder.mkdir(exist_ok=False,parents=True)
    files={}
    used=set()
    for idx,n in enumerate(L['tasks']):
        for group,k in [('train',C['pilot_training_episodes']),('validation',L['validation_count']),
                        ('test',C['pilot_test_instances'])]:
            start=C[group+'_instance_seed_start']+idx*L['seed_stride']
            seeds=set(range(start,start+k))
            assert not used&seeds
            used.update(seeds)
            path=folder/f'{n}_{group}.jsonl'
            path.write_text(''.join(generate(s,n,C['ue_count'],C['es_count']).encode()+'\n'
                                    for s in sorted(seeds)))
            files[path.name]=sha(path.read_bytes())
    dump(folder/'manifest.json',dict(files=files,config=config(),commit=commit()))
    print('Frozen',len(used),'distinct seeds, config',config())


if __name__=='__main__':
    freeze()
