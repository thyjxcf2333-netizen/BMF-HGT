"""Lightweight HGT, one categorical distribution over all legal pairs, one state value."""
import torch
from torch import nn
from torch.distributions import Categorical

from src.graph.build import NODE_DIM, ACTION_DIM
from src.learning.batch import Batch
from src.models.bmf_hgt import EncoderLayer, matrix
from .graph import Node


class JointHGT(nn.Module):
    def __init__(self, hidden, heads, layers):
        super().__init__()
        if hidden % heads:
            raise ValueError('heads must divide hidden')
        self.project = matrix(len(Node), NODE_DIM, hidden)
        self.bias = nn.Embedding(len(Node), hidden)
        self.encoder = nn.ModuleList(EncoderLayer(hidden, heads, 0.) for _ in range(layers))
        self.actor = nn.Sequential(nn.Linear(2*hidden+ACTION_DIM, hidden), nn.Tanh(),
                                   nn.Linear(hidden, 1))
        self.critic = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, graphs):
        batch = Batch(graphs, 'cpu')
        layout = batch.layout
        h = layout.nodes.project(batch.x[None], self.project) + self.bias(batch.types)
        for layer in self.encoder:
            h = layer(layout, h, edge_features=True)
        h = h[0]
        state = h.new_zeros(batch.size, h.size(1)).index_add_(0, batch.graph_id, h)
        value = self.critic(state / batch.count[:, None]).flatten()
        # Score only legal slots. Scatter into the original Cartesian product for sampling.
        task, cpu = batch.ends[batch.mask].unbind(-1)
        z = torch.cat((h[task], h[cpu], batch.features[batch.mask]), -1)
        logits = h.new_full(batch.mask.shape, -torch.inf)
        logits[batch.mask] = self.actor(z).flatten()
        return Categorical(logits=logits), value
