"""PyTorch federated aggregation strategies (reference implementations)."""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List

import torch

StateDict = Dict[str, torch.Tensor]


def clone_state(state: StateDict) -> StateDict:
    return OrderedDict((k, v.detach().cpu().clone()) for k, v in state.items())


def weighted_average(states: List[StateDict], weights: List[int]) -> StateDict:
    total = float(sum(weights))
    avg: StateDict = OrderedDict()
    for k in states[0].keys():
        acc = torch.zeros_like(states[0][k], dtype=torch.float32)
        for st, n_i in zip(states, weights):
            acc += (float(n_i) / total) * st[k].detach().cpu().float()
        avg[k] = acc.to(states[0][k].dtype)
    return avg


class FedAvgAggregator:
    name = "FedAvg"

    def aggregate(self, global_state: StateDict, client_states: List[StateDict], client_sizes: List[int]) -> StateDict:
        return weighted_average(client_states, client_sizes)


class FedProxAggregator:
    name = "FedProx"

    def __init__(self, mu: float = 0.08) -> None:
        self.mu = float(mu)

    def aggregate(self, global_state: StateDict, client_states: List[StateDict], client_sizes: List[int]) -> StateDict:
        return weighted_average(client_states, client_sizes)


class FedNAGAggregator:
    name = "FedNAG"

    def __init__(self, beta: float = 0.65, server_lr: float = 1.0) -> None:
        self.beta = float(beta)
        self.server_lr = float(server_lr)
        self.velocity: StateDict | None = None

    def aggregate(self, global_state: StateDict, client_states: List[StateDict], client_sizes: List[int]) -> StateDict:
        w_avg = weighted_average(client_states, client_sizes)
        if self.velocity is None:
            self.velocity = OrderedDict((k, torch.zeros_like(v, dtype=torch.float32)) for k, v in global_state.items())
        new_state: StateDict = OrderedDict()
        for k in global_state.keys():
            w_t = global_state[k].detach().cpu().float()
            g_t = w_t - w_avg[k].detach().cpu().float()
            v_next = self.beta * self.velocity[k] + g_t
            self.velocity[k] = v_next
            new_state[k] = (w_t - self.server_lr * (self.beta * v_next + g_t)).to(global_state[k].dtype)
        return new_state
