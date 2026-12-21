"""Read-only paths and serialization for the JSO parameter audit."""
import csv
import hashlib
import json
import os
from pathlib import Path

BASE=Path(__file__).resolve().parent.parent
OLD=BASE/'jso'
OUT=Path(os.environ.get('JSO_AUDIT_OUT',BASE/'jso_audit/results'))
REF=Path(os.environ.get('REF22_ZIP',BASE/'runs/jso_audit/ref22.zip'))
PDF=Path(os.environ.get('JSO_PDF',BASE/'runs/jso_input/JSO-PPO_handoff/paper/JSO-PPO.pdf'))
PIN='ca2685da1e053bedc47d7425e69a3767f0abc9e5'
P=json.loads((OLD/'configs/paper.json').read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


TABLE={int(row['tasks']):row for row in read(OLD/'reference/table4.csv')}


def save(name,rows):
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/name).open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader()
        out.writerows(rows)
