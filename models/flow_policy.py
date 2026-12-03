from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def mlp(input_dim: int, output_dim: int, hidden_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for in_features in (input_dim, hidden_dim, hidden_dim):
        layers.extend((nn.Linear(in_features, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU()))
    layers.append(nn.Linear(hidden_dim, output_dim))
    return nn.Sequential(*layers)


def action_noise(obs: torch.Tensor, action_dim: int, generator: torch.Generator | None = None):
    return torch.randn((obs.shape[0], action_dim), device=obs.device, dtype=obs.dtype, generator=generator)


class FlowPolicy(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int):
        super().__init__()
        self.action_dim = action_dim
        self.velocity = mlp(obs_dim + action_dim + 1, action_dim, hidden_dim)

    def forward(self, obs: torch.Tensor, x: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        return self.velocity(torch.cat((obs, x, tau), dim=-1))

    def integrate(self, obs: torch.Tensor, noise: torch.Tensor, num_steps: int) -> torch.Tensor:
        actions = noise
        for step in range(num_steps):
            tau = obs.new_full((obs.shape[0], 1), step / num_steps)
            actions = actions + self(obs, actions, tau) / num_steps
        return actions.clamp(-1, 1)

    @torch.no_grad()
    def sample(self, obs: torch.Tensor, num_steps: int, generator: torch.Generator | None = None):
        return self.integrate(obs, action_noise(obs, self.action_dim, generator), num_steps)


def conditional_flow_loss(
    flow: FlowPolicy,
    obs: torch.Tensor,
    actions: torch.Tensor,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    noise = action_noise(obs, flow.action_dim, generator)
    tau = torch.rand((actions.shape[0], 1), device=actions.device, dtype=actions.dtype, generator=generator)
    x_tau = torch.lerp(noise, actions, tau)
    velocity = flow(obs, x_tau, tau)
    endpoint = x_tau + (1 - tau) * velocity
    return F.mse_loss(velocity, actions - noise), endpoint, tau


def proximity_mask(endpoint: torch.Tensor, reference: torch.Tensor, delta: float | None) -> torch.Tensor:
    if delta is None:
        return torch.ones_like(endpoint, dtype=torch.bool)
    return (endpoint.detach() - reference).abs() <= delta
