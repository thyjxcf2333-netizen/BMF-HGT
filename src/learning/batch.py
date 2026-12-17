"""Vectorized variable-size P2 graphs, padded only along the candidate dimension."""
from typing import NamedTuple
from math import sqrt

import torch
from torch import nn
import torch.nn.functional as F

from src.models.bmf_hgt import Layout, segment_softmax


class Predictions(NamedTuple):
    score: torch.Tensor
    policy: torch.Tensor
    value: torch.Tensor
    mask: torch.Tensor
    q: torch.Tensor | None


class Batch:
    """CPU graph list -> disconnected graph, K parallel actions in each component."""
    def __init__(self, graphs, device):
        if not graphs or any(not g.mask.any() for g in graphs):
            raise ValueError("every state needs a feasible action")
        self.size = len(graphs)
        self.width = max(len(g.actions) for g in graphs)
        sizes = torch.tensor([len(g.x) for g in graphs])
        starts = sizes.cumsum(0)-sizes
        offsets = torch.repeat_interleave(starts,torch.tensor([len(g.rel) for g in graphs]))
        self.graph_id = torch.repeat_interleave(torch.arange(self.size),sizes).to(device)
        self.count = sizes.to(device)
        def cat(name, dim=0):
            return torch.cat([getattr(g,name) for g in graphs],dim)
        def pad(name):
            return nn.utils.rnn.pad_sequence([getattr(g,name) for g in graphs],batch_first=True)
        self.x = cat("x").to(device)
        self.types = cat("types").to(device)
        self.layout = Layout(self.types,(cat("edges",1)+offsets).to(device),
                             cat("rel").to(device),cat("attributes").to(device))
        self.ends = (pad("endpoints")+starts[:,None,None]).to(device)
        self.features = pad("features").to(device)
        self.mask = pad("mask").to(device)

    def __call__(self, model, q_head=None):
        ids,layout = self.graph_id,self.layout
        h = layout.nodes.project(self.x[None],model.input)+model.type_bias(self.types)
        for layer in model.encoder:
            h = layer(layout,h,model.edge_features)
        h = h[0]
        def pool(x):
            return x.new_zeros(self.size,model.hidden).index_add_(0,ids,x)/self.count[:,None]
        value = model.critic(pool(h)).flatten()
        i,j = self.ends.unbind(-1)
        pair = torch.cat((h[i],h[j],self.features),-1)
        q = model.query(pair)
        # K independent branches per graph. Node indices already include graph offsets.
        node_q = q.transpose(0,1).index_select(1,ids)
        if model.direction != "none" and model.feedback:
            markers = model.markers(q).transpose(0,1).reshape(self.width,-1,model.hidden)
            ends = self.ends.transpose(0,1).reshape(self.width,-1,1)
            delta = h.new_zeros(self.width,len(h),model.hidden).scatter_add_(
                1,ends.expand_as(markers),markers)
            for layer in model.feedback:
                delta = layer(layout,h,delta,node_q,model.direction,model.edge_features)
            conditioned = h+delta
        else:
            conditioned = h[None].expand(self.width,-1,-1)
        raw = (node_q*model.key(conditioned)).sum(-1,keepdim=True)/sqrt(model.hidden)
        weights = segment_softmax(raw,ids,self.size)
        context = h.new_zeros(self.width,self.size,model.hidden)
        context.index_add_(1,ids,weights*model.value(conditioned))
        z = model.readout(torch.cat([pair,context.transpose(0,1)],-1))
        def head(layer):
            return layer(z).squeeze(-1).masked_fill(~self.mask,-torch.inf)
        return Predictions(head(model.benefit),head(model.policy),value,self.mask,
                           head(q_head) if q_head is not None else None)


def objective(pred, costs, cfg):
    """State-weighted loss. Masked slots contribute neither gradients nor mass."""
    mask = pred.mask
    count = mask.sum(1)
    def center(x):
        x = x.masked_fill(~mask,0)
        return (x - (x.sum(1)/count)[:,None]).masked_fill(~mask,0)
    target = -center(costs)/cfg["unit"]
    s = center(pred.score)
    reg = F.smooth_l1_loss(s,target,reduction="none").sum(1)/count
    tau = cfg["temperature"]
    p = torch.softmax((target/tau).masked_fill(~mask,-torch.inf),1)
    logp = torch.log_softmax(pred.score/tau,1).masked_fill(~mask,0)
    ce = -(p*logp).sum(1)
    return (reg+cfg["rank_weight"]*ce).mean(), reg.mean(), ce.mean()


def regret(scores, costs, mask, k=1):
    """Cost in original units, including ties. Masks must be shared across methods."""
    costs = costs.masked_fill(~mask,torch.inf)
    idx = scores.masked_fill(~mask,-torch.inf).argsort(dim=1,descending=True,stable=True)[:,:k]
    return costs.gather(1,idx).amin(1)-costs.amin(1)
