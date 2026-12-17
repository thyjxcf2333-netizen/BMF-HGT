import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("P3 requires PyTorch")
import torch
from src.env import Simulator, synthetic, rollout
from src.graph import build,shortlist
from src.models import BMFHGT
from src.learning.batch import Batch,objective,regret
from src.data.counterfactual import split_specs
from src.p2 import loss_terms


class TestBatch(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(32)
        self.gs = []
        self.targets = []
        for n,w in ((10,4),(20,6),(30,8)):
            obs = Simulator(synthetic(n,w,4)).observe()
            pool = shortlist(obs)
            self.gs.append(build(obs,pool))
            self.targets.append(torch.tensor([rollout(obs,a)[0] for a in pool]))
        self.net = BMFHGT(hidden=16,heads=2,layers=2,dropout=0.)

    def check_batch(self, device):
        self.net.to(device)
        y = self.net([g.to(device) for g in self.gs])
        loss = sum(v.scores.square().mean() for v in y)
        loss.backward()
        grads = {k:p.grad.clone() for k,p in self.net.named_parameters() if p.grad is not None}
        self.net.zero_grad()
        out = Batch(self.gs,device)(self.net)
        torch.testing.assert_close(out.score[out.mask],torch.cat([v.scores for v in y]))
        torch.testing.assert_close(out.policy[out.mask],torch.cat([v.logits for v in y]))
        torch.testing.assert_close(out.value,torch.stack([v.state_value for v in y]))
        (out.score.masked_fill(~out.mask,0).square().sum(1)/out.mask.sum(1)).sum().backward()
        for k,p in self.net.named_parameters():
            if k in grads:
                torch.testing.assert_close(p.grad,grads[k],atol=1e-5,rtol=1e-4)

    def test_batch_outputs_and_gradients(self):
        self.check_batch("cpu")

    @unittest.skipUnless(torch.cuda.is_available(),"requires CUDA")
    def test_cuda_batch_outputs_and_gradients(self):
        self.check_batch("cuda:0")

    def test_masked_loss(self):
        b = Batch(self.gs,"cpu")
        y = b(self.net)
        costs = torch.nn.utils.rnn.pad_sequence(self.targets,batch_first=True)
        loss = objective(y,costs,dict(unit=10,temperature=.5,rank_weight=.5))
        old = loss_terms(self.net(self.gs),[(x.mean()-x)/10 for x in self.targets],
                         dict(temperature=.5,ranking_weight=.5))
        torch.testing.assert_close(torch.stack(loss),old[:3])
        torch.testing.assert_close(regret(y.score,costs,y.mask).mean(),old[-1]*10)
        self.assertTrue((regret(y.score,costs,y.mask,2)<=regret(y.score,costs,y.mask)).all())

    def test_overlapping_splits_rejected(self):
        with self.assertRaises(ValueError):
            split_specs(dict(scales=[[10,4]],loads=[45],splits={
                "train":[1,4],"validation":[4,1],"test":[20,1]}))


class TestRL(unittest.TestCase):
    def test_double_q(self):
        from src.rl import double_target
        online = torch.tensor([[1.,4.,-torch.inf],[9.,2.,1.]])
        frozen = torch.tensor([[10.,2.,-torch.inf],[5.,7.,8.]])
        result = double_target(torch.tensor([-2.,-5.,-3.]),[0,2],online,frozen)
        torch.testing.assert_close(result,torch.tensor([0.,-5.,2.]))

    def test_undiscounted_gae(self):
        from src.rl import gae
        targets = gae([0,-1,-4],[1,-2,-3],1.)
        self.assertEqual([r for _,r in targets],[-5,-5,-4])

    def test_ppo_and_dyna(self):
        from src.rl import collect, ppo_update, q_update, transitions, restore_replay
        from copy import deepcopy
        from random import Random
        from pathlib import Path
        import json,tempfile
        specs = [dict(n=4,stations=2,seed=i) for i in range(3)]
        c = json.loads(Path("configs/p3.json").read_text())["rl"]
        c.update(batch=8,updates=1,dyna_extra=1)
        net = BMFHGT(hidden=16,heads=2,layers=1,propagation=1).eval()
        for head in [None,torch.nn.Linear(16,1)]:
            opt = torch.optim.AdamW(list(net.parameters())+(list(head.parameters()) if head else []))
            t,episodes,extra,_ = collect(specs,net,head,"cpu",8,200,.5,head is not None,Random(1),Random(2))
            self.assertEqual(sum(map(len,t)),24)
            if head is None:
                d = ppo_update(t,net,opt,c,"cpu",Random(2))
                self.assertTrue(d["entropy"]>=0)
            else:
                self.assertTrue(extra)
                replay = list(transitions(t))
                d = q_update(replay,extra,net,head,deepcopy(net),deepcopy(head),opt,c,"cpu",Random(3),"dyna",0)
                self.assertGreater(d["synthetic_samples"],0)
                with tempfile.TemporaryDirectory() as tmp:
                    (Path(tmp)/"train_1.json").write_text(json.dumps(episodes))
                    real,imag = [],[]
                    restore_replay(Path(tmp),1,real,imag,8,200)
                    for left,right in ((real,replay),(imag,extra)):
                        self.assertEqual(len(left),len(right))
                        for a,b in zip(left,right):
                            self.assertEqual(a[1:3],b[1:3])
                            torch.testing.assert_close(a[0].x,b[0].x)

    def test_resume_matches_uninterrupted_training(self):
        """Interrupt after round one and check RNG, trajectory, replay and weights."""
        from contextlib import redirect_stdout
        from hashlib import sha256
        from io import StringIO
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from src import rl

        cfg = json.loads(Path("configs/p3.json").read_text())
        cfg["model"].update(hidden=16,heads=2,layers=1,propagation=1)
        cfg["rl"].update(rounds=2,parallel=2,batch=8,updates=1,dyna_extra=1,
                         ppo_passes=1,target_interval=3)
        split = dict(scales=[[4,2]],loads=[100],pool=8,splits={
            "train":[1,4],"validation":[21,1],"test":[41,1]})
        raw = json.dumps(dict(config=split,specs=split_specs(split))).encode()
        index = json.dumps(dict(manifest_sha=sha256(raw).hexdigest()))

        def interrupt(*args):
            rl_log(*args)
            raise InterruptedError("test interruption")

        rl_log = rl.log
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            full, resumed = Path(tmp)/"full",Path(tmp)/"resumed"
            for root in (full,resumed):
                data = root/"data"
                data.mkdir(parents=True)
                (data/"manifest.json").write_bytes(raw)
                (data/"index.json").write_text(index)
            for branch in ("ppo_scratch","dyna"):
                args = (cfg,31,branch,torch.device("cpu"))
                rl.train(full,*args)
                with patch.object(rl,"log",interrupt), self.assertRaises(InterruptedError):
                    rl.train(resumed,*args)
                rl.train(resumed,*args,resume=True)
                a,b = (root/f"{branch}_31" for root in (full,resumed))
                self.assertEqual((a/"train_2.json").read_bytes(),(b/"train_2.json").read_bytes())
                x,y = (torch.load(d/"last.pt",weights_only=True,map_location="cpu") for d in (a,b))
                for key in ("model","optimizer","cpu_rng","total","model_total","updates"):
                    torch.testing.assert_close(x[key],y[key],rtol=0,atol=0)
                if branch=="dyna":
                    for key in ("head","target","target_head"):
                        torch.testing.assert_close(x[key],y[key],rtol=0,atol=0)
