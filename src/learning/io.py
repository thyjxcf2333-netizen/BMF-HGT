from pathlib import Path
from hashlib import sha256
from datetime import datetime, timezone
import json
import platform
import torch

from src.data.dataset import manifest
from src.env.__main__ import ROOT, git


def save(path, item):
    tmp = path.with_suffix(".tmp")
    torch.save(item,tmp)
    tmp.replace(path)


def log(path, item):
    line = json.dumps(item,allow_nan=False)
    with path.open("a") as f:
        f.write(line+"\n")
    print(line,flush=True)


def prepare(out, data, cfg, device, seed, resume=False):
    info, index = manifest(data)
    out.mkdir(parents=True,exist_ok=resume)
    fingerprints = {str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest()
                    for p in sorted((ROOT/"src").rglob("*.py")) if p.name not in ("rl.py","evaluate.py")}
    meta = dict(config=cfg,seed=seed,split_sha=index["manifest_sha"],
                index_sha=sha256((data/"index.json").read_bytes()).hexdigest(),
                source=fingerprints)
    path = out/"run.json"
    if path.exists():
        old = json.loads(path.read_text())
        if any(old[k]!=v for k,v in meta.items()):
            raise ValueError("resume configuration, data or code differs")
    else:
        meta.update(commit=git("rev-parse","HEAD"),status=git("status","--porcelain"),
                    torch=torch.__version__,python=platform.python_version(),device=str(device),
                    hardware=torch.cuda.get_device_name(device) if device.type=="cuda" else platform.machine(),
                    started=datetime.now(timezone.utc).isoformat())
        path.write_text(json.dumps(meta,indent=2)+"\n")
    return info


def configure(device):
    torch.set_num_threads(1)
    if device.type=="cuda":
        torch.cuda.set_per_process_memory_fraction(.42,device)
        print("CUDA",torch.cuda.get_device_name(device),flush=True)
