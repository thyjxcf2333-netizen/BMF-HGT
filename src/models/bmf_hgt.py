"""Sparse heterogeneous attention with action-conditioned forward and reverse residuals."""
from dataclasses import dataclass
from math import sqrt

import torch
from torch import nn, Tensor

from src.graph import Graph
from src.graph.build import NODE_DIM, EDGE_DIM, ACTION_DIM, DIRECTIONS, RELATIONS


def segment_softmax(logits, dst, size):
    """Normalize [batch, edges, heads] separately for each destination and head."""
    index = dst[None, :, None].expand_as(logits)
    acc = logits.new_full((len(logits), size, logits.shape[-1]), -torch.inf)
    acc.scatter_reduce_(1, index, logits.detach(), reduce="amax", include_self=True)
    weights = (logits - acc.index_select(1, dst)).exp()
    totals = torch.zeros_like(acc).scatter_add_(1, index, weights)
    return weights / totals.index_select(1, dst)


class Groups:
    """Reuse sorted type indices across projections without materializing one matrix per edge."""
    def __init__(self, ids):
        self.order = ids.argsort()
        self.undo = self.order.argsort()
        kinds, counts = ids[self.order].unique_consecutive(return_counts=True)
        self.kinds = kinds.tolist()
        self.sizes = counts.tolist()

    def project(self, x, weights):
        # x: [B,N,H,D] or [B,N,D]. Each block uses one shared typed map.
        if not self.sizes:
            return x
        blocks = x.index_select(1, self.order).split(self.sizes, dim=1)
        if x.ndim == 4:
            ys = [torch.einsum("bnhd,hdf->bnhf", block, weights[k])
                  for block,k in zip(blocks,self.kinds)]
        else:
            ys = [block @ weights[k] for block,k in zip(blocks,self.kinds)]
        return torch.cat(ys,1).index_select(1, self.undo)


def matrix(*shape):
    bound = sqrt(6/(shape[-1]+shape[-2]))
    return nn.Parameter(torch.empty(shape).uniform_(-bound,bound))


class Layout:
    def __init__(self, types, edges, rel, attrs):
        self.nodes = Groups(types)
        self.src, self.dst = edges
        self.rel = rel
        self.relations = Groups(rel)
        self.attrs = attrs
        self.forward = (rel < DIRECTIONS).nonzero().flatten()
        self.reverse = (rel >= DIRECTIONS).nonzero().flatten()


class Attention(nn.Module):
    def __init__(self, hidden, heads):
        super().__init__()
        width = hidden//heads
        self.heads = heads
        self.qk = matrix(6, hidden, hidden*2)
        self.value = matrix(6, hidden, hidden)
        self.output = matrix(6, hidden, hidden)
        self.keys = matrix(RELATIONS, heads, width, width)
        self.messages = matrix(RELATIONS, heads, width, width)
        self.bias = nn.Embedding(RELATIONS, heads)
        nn.init.zeros_(self.bias.weight)
        self.mechanism = nn.Linear(EDGE_DIM, heads, bias=False)

    def forward(self, layout, context, values, *, separate=False, edge_features=True):
        # The action path uses context H+delta for Q,K and only delta for V.
        batch, size, hidden = context.shape
        heads = self.heads
        q,k = layout.nodes.project(context, self.qk).chunk(2,-1)
        v = layout.nodes.project(values, self.value)
        shape = (batch, -1, heads, hidden//heads)
        q = q.index_select(1, layout.dst).reshape(shape)
        k = layout.relations.project(k.index_select(1,layout.src).reshape(shape), self.keys)
        v = layout.relations.project(v.index_select(1,layout.src).reshape(shape), self.messages)
        logits = (q*k).sum(-1)/sqrt(hidden//heads) + self.bias(layout.rel)
        if edge_features:
            logits = logits + self.mechanism(layout.attrs)

        def aggregate(dst, scores, messages):
            alpha = segment_softmax(scores, dst, size)
            weighted = (messages*alpha.unsqueeze(-1)).reshape(batch,-1,hidden)
            result = values.new_zeros(batch,size,hidden).index_add_(1,dst,weighted)
            return layout.nodes.project(result, self.output)

        if separate:
            return tuple(aggregate(layout.dst[ids], logits.index_select(1,ids),
                                   v.index_select(1,ids))
                         for ids in (layout.forward,layout.reverse))
        return aggregate(layout.dst, logits, v)


class EncoderLayer(nn.Module):
    def __init__(self, hidden, heads, dropout):
        super().__init__()
        self.attention = Attention(hidden,heads)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(nn.Linear(hidden,hidden*2),nn.GELU(),
                                 nn.Dropout(dropout),nn.Linear(hidden*2,hidden))

    def forward(self, layout, h, edge_features):
        message = self.attention(layout,h,h,edge_features=edge_features)
        h = self.norm1(h+self.dropout(message))
        return self.norm2(h+self.dropout(self.ffn(h)))


class FeedbackLayer(nn.Module):
    def __init__(self, hidden, heads, dropout):
        super().__init__()
        self.attention = Attention(hidden,heads)
        self.gate = nn.Linear(4*hidden,hidden)
        self.dropout = nn.Dropout(dropout)

    def forward(self, layout, h, delta, query, direction, edge_features):
        fwd, rev = self.attention(layout,h+delta,delta,separate=True,edge_features=edge_features)
        if direction == "both":
            inputs = torch.cat([h.expand_as(delta), fwd, rev,
                                (query if query.ndim == 3 else query[:,None,:]).expand_as(delta)],-1)
            gate = self.gate(inputs).sigmoid()
            msg = gate*fwd + (1-gate)*rev
        else:
            msg = fwd if direction == "forward" else rev
        # No biases on the value path. Nodes beyond this hop stay exactly zero.
        return delta + self.dropout(msg)


@dataclass(frozen=True)
class Output:
    scores: Tensor         # uncentered benefit, larger is better
    logits: Tensor         # distinct policy head
    state_value: Tensor    # separate scalar for future RL training

    def topk(self, k=2):
        if k < 1:
            raise ValueError("k must be positive")
        valid = self.scores != -torch.inf
        if not torch.isfinite(self.scores[valid]).all():
            raise FloatingPointError("nonfinite action scores")
        indices = valid.nonzero().flatten()
        rank = self.scores[indices].argsort(descending=True, stable=True)
        return indices[rank[:k]]


class BMFHGT(nn.Module):
    def __init__(self, hidden=96, heads=4, layers=3, propagation=2, dropout=.1,
                 chunk_size=8, direction="both", edge_features=True):
        super().__init__()
        if min(hidden,heads,layers,chunk_size) < 1 or hidden % heads or propagation < 0:
            raise ValueError("invalid layer sizes or non-divisible heads")
        if direction not in ("both","forward","reverse","none"):
            raise ValueError("unknown feedback direction")
        self.hidden, self.chunk_size = hidden, chunk_size
        self.direction, self.edge_features = direction, edge_features
        self.input = matrix(6,NODE_DIM,hidden)
        self.type_bias = nn.Embedding(6,hidden)
        self.encoder = nn.ModuleList(EncoderLayer(hidden,heads,dropout) for _ in range(layers))
        self.query = nn.Sequential(nn.Linear(2*hidden+ACTION_DIM,hidden),nn.GELU(),
                                   nn.Linear(hidden,hidden))
        self.markers = nn.Linear(hidden,2*hidden)
        self.feedback = nn.ModuleList(FeedbackLayer(hidden,heads,dropout) for _ in range(propagation))
        self.key = nn.Linear(hidden,hidden)
        self.value = nn.Linear(hidden,hidden)
        self.readout = nn.Sequential(nn.Linear(3*hidden+ACTION_DIM,hidden), nn.GELU(),
                                     nn.Dropout(dropout))
        self.benefit = nn.Linear(hidden,1)
        self.policy = nn.Linear(hidden,1)
        self.critic = nn.Sequential(nn.Linear(hidden,hidden),nn.GELU(),nn.Linear(hidden,1))

    def encode(self, graphs):
        """One disjoint sparse pass even if each graph has many candidate actions."""
        offsets, size = [], 0
        for g in graphs:
            offsets.append(g.edges + size)
            size += len(g.x)
        types = torch.cat([g.types for g in graphs])
        layout = Layout(types,torch.cat(offsets,1),torch.cat([g.rel for g in graphs]),
                        torch.cat([g.attributes for g in graphs]))
        x = torch.cat([g.x for g in graphs])
        h = layout.nodes.project(x[None],self.input)+self.type_bias(types)
        for layer in self.encoder:
            h = layer(layout,h,self.edge_features)
        return h.squeeze(0).split([len(g.x) for g in graphs])

    def inject(self, query, endpoints, size):
        markers = self.markers(query).reshape(-1,2,self.hidden)
        idx = endpoints.unsqueeze(-1).expand_as(markers)
        return query.new_zeros(len(query),size,self.hidden).scatter_add_(1,idx,markers)

    def _branch(self, layout, h, endpoints, features):
        i,k = endpoints.T
        pair = torch.cat([h[i],h[k],features],-1)
        q = self.query(pair)
        if self.direction == "none" or not self.feedback:
            conditioned = h.unsqueeze(0).expand(len(q),-1,-1)
        else:
            delta = self.inject(q,endpoints,len(h))
            for layer in self.feedback:
                delta = layer(layout,h,delta,q,self.direction,self.edge_features)
            conditioned = h+delta
        weights = (q[:,None,:]*self.key(conditioned)).sum(-1)/sqrt(self.hidden)
        context = torch.bmm(weights.softmax(-1).unsqueeze(1),self.value(conditioned)).squeeze(1)
        return self.readout(torch.cat([pair,context],-1))

    def score(self, g, h):
        """Evaluate only legal actions in bounded chunks, preserving input positions."""
        layout = Layout(g.types,g.edges,g.rel,g.attributes)
        ids = g.mask.nonzero().flatten()
        scores = h.new_full((len(g.actions),),-torch.inf)
        logits = scores.clone()
        if ids.numel():
            z = torch.cat([self._branch(layout,h,g.endpoints[idx],g.features[idx])
                           for idx in ids.split(self.chunk_size)])
            scores = scores.index_copy(0,ids,self.benefit(z).flatten())
            logits = logits.index_copy(0,ids,self.policy(z).flatten())
        return Output(scores,logits,self.critic(h.mean(0)).squeeze(-1))

    def forward(self, graphs):
        single = isinstance(graphs,Graph)
        batch = (graphs,) if single else tuple(graphs)
        if not batch:
            raise ValueError("empty graph batch")
        outputs = [self.score(g,h) for g,h in zip(batch,self.encode(batch))]
        return outputs[0] if single else outputs
