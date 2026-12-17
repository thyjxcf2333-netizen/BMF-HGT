"""P3 L0 training. Validation selects the epoch by top-two prediction regret."""
import argparse
import json
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from torch.nn.utils.rnn import pad_sequence

from src.env.__main__ import ROOT
from src.data.dataset import load_split
from src.models import BMFHGT
from src.learning.batch import Batch, objective, regret
from src.learning.io import configure, prepare, log, save


def batches(data, size):
    for i in range(0,len(data),size):
        yield data[i:i+size]


def run_epoch(model, dataset, cfg, device, optimizer=None, predictions=None):
    model.train(optimizer is not None)
    total = torch.zeros(7,device=device)
    for rows in batches(dataset,cfg["batch"]):
        batch = Batch([s.graph for s in rows],device)
        costs = pad_sequence([s.costs for s in rows],batch_first=True).to(device)
        out = batch(model)
        loss,reg,ce = objective(out,costs,cfg)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),cfg["clip"],error_if_nonfinite=True)
            optimizer.step()
        with torch.no_grad():
            rule = -torch.arange(batch.width,device=device).float().expand_as(costs)
            r1 = regret(out.score,costs,batch.mask)
            r2 = regret(out.score,costs,batch.mask,2)
            base = regret(rule,costs,batch.mask,2)
            total += torch.stack([loss,reg,ce,r1.mean(),r2.mean(),base.mean(),
                                  (r2<=1e-6).float().mean()])*len(rows)
            if predictions is not None:
                for row,values in zip(rows,out.score.tolist()):
                    predictions.write(json.dumps(dict(seed=row.seed,step=row.step,
                        scores=values[:len(row.graph.actions)],actions=row.graph.actions,
                        costs=row.costs.tolist()),allow_nan=False)+"\n")
    return dict(zip(("loss","huber","ce","regret1","regret2","rule2","recall2"),
                    (total/len(dataset)).tolist()))


def train(cfg, seed, device, data, out, datasets, resume):
    prepare(out,data,cfg,device,seed,resume)
    c = cfg["supervised"]
    torch.manual_seed(seed)
    model = BMFHGT(**cfg["model"]).to(device)
    optim = torch.optim.AdamW(model.parameters(),lr=c["lr"],weight_decay=c["weight_decay"])
    first, best = 1,float("inf")
    if resume and (out/"last.pt").exists():
        ck = torch.load(out/"last.pt",map_location="cpu",weights_only=True)
        model.load_state_dict(ck["model"])
        optim.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["cpu_rng"])
        if device.type=="cuda":
            torch.cuda.set_rng_state(ck["gpu_rng"])
        first,best = ck["epoch"]+1,ck["best"]
    train_set,val_set = datasets
    for epoch in range(first,c["epochs"]+1):
        rows = list(train_set)
        Random(f"{seed}/epoch/{epoch}").shuffle(rows)
        t = perf_counter()
        metrics = run_epoch(model,rows,c,device,optim)
        t1 = perf_counter()
        with torch.no_grad(), (out/f"validation_{epoch}.jsonl").open("w") as f:
            valid = run_epoch(model,val_set,c,device,predictions=f)
        t2 = perf_counter()
        checkpoint = dict(model=model.state_dict(),epoch=epoch,seed=seed,config=cfg,
                          validation=valid)
        if valid["regret2"] < best:
            best = valid["regret2"]
            save(out/"best.pt",checkpoint)
        save(out/"last.pt",dict(**checkpoint,best=best,optimizer=optim.state_dict(),
             cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state() if device.type=="cuda" else None))
        log(out/"curve.jsonl",dict(seed=seed,epoch=epoch,train=metrics,validation=valid,
            training_seconds=t1-t,validation_seconds=t2-t1,train_states=len(rows),
            validation_states=len(val_set),best=best))
    (out/"SUCCESS").write_text("L0 completed\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,default=ROOT/"configs/p3.json")
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--device",default="cpu")
    p.add_argument("--seeds",type=int,nargs="+")
    p.add_argument("--resume",action="store_true")
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    device = torch.device(args.device)
    configure(device)
    data = args.root/"data"
    t = perf_counter()
    sets = [load_split(data,name) for name in ("train","validation")]
    print("loaded",list(map(len,sets)),"seconds",perf_counter()-t,flush=True)
    for seed in args.seeds or cfg["seeds"]:
        train(cfg,seed,device,data,args.root/f"l0_{seed}",sets,args.resume)


if __name__=="__main__":
    main()
