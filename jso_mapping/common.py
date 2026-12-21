import csv
import os
from pathlib import Path
from zipfile import ZipFile
from jso_audit.shared import PIN, REF, PDF, TABLE, P, digest, read
from jso_audit.reference import parse, EDGE, K

OUT=Path(os.getenv('MAPPING_OUT',Path(__file__).parent/'results'))
OUT.mkdir(exist_ok=True,parents=True)


def save(name, rows):
    with (OUT/name).open('w',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def graphs():
    assert digest(REF)=='ae6e9ccc6ec0f55cf2b5853f1462e62e99c5c513721821557eec7b42ac575d7a'
    with ZipFile(REF) as z:
        for n in TABLE:
            for i in range(100):
                path=f'RLTaskOffloading-{PIN}/rltaskoffloading/offloading_data/offload_random{n}_test/random.{n}.{i}.gv'
                raw=z.read(path)
                yield n,i,raw,parse(raw,n)
