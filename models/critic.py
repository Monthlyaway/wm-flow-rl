from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from models.flow_policy import mlp


class TwinCritic(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int):
        super().__init__()
        self.q1 = mlp(obs_dim + action_dim, 1, hidden_dim)
        self.q2 = mlp(obs_dim + action_dim, 1, hidden_dim)

    def forward(self, obs: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = torch.cat((obs, actions), dim=-1)
        return self.q1(inputs), self.q2(inputs)

    def minimum(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return torch.minimum(*self(obs, actions))


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, config, device, *, critic_horizon: int = 1):
        super().__init__()
        self.gamma = config.gamma
        self.target_tau = config.target_tau
        self.critic_horizon = critic_horizon
        self.critic_discount = self.gamma ** critic_horizon
        self.register_buffer(
            "reward_discounts",
            torch.tensor([self.gamma ** step for step in range(critic_horizon)], device=device).view(1, -1, 1),
            persistent=False,
        )
        self.critic = TwinCritic(obs_dim, action_dim * critic_horizon, config.hidden_dim).to(device)
        self.target_critic = deepcopy(self.critic).requires_grad_(False)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=config.lr)

    def critic_batch(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Convert complete within-episode chunks into n-step TD transitions."""
        if self.critic_horizon == 1:
            return batch
        terminals = batch["chunk_terminals"].bool()
        # Include the first terminal transition's reward, even if a goal relabel ends a chunk early.
        alive = F.pad(terminals[:, :-1].cumsum(dim=1) == 0, (0, 0, 1, 0), value=True)
        rewards = torch.where(alive, batch["chunk_rewards"], 0.0)
        chunk_next_obs = batch["chunk_next_obs"]
        endpoint = alive.sum(dim=1, keepdim=True) - 1
        return {
            "obs": batch["chunk_obs"],
            "actions": batch["chunk_actions"].flatten(start_dim=1),
            "rewards": (rewards * self.reward_discounts).sum(dim=1),
            "next_obs": chunk_next_obs.gather(1, endpoint.expand(-1, -1, chunk_next_obs.shape[-1])).squeeze(1),
            "terminals": terminals.any(dim=1),
        }

    def update_critic(self, batch: dict[str, torch.Tensor], next_actions: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            next_q = self.target_critic.minimum(batch["next_obs"], next_actions)
            bootstrap = 1 - batch["terminals"].to(next_q.dtype)
            target = batch["rewards"] + self.critic_discount * bootstrap * next_q

        q1, q2 = self.critic(batch["obs"], batch["actions"])
        critic_loss = (F.mse_loss(q1, target) + F.mse_loss(q2, target)) / 2
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        with torch.no_grad():
            for target_weight, weight in zip(self.target_critic.parameters(), self.critic.parameters(), strict=True):
                target_weight.lerp_(weight, self.target_tau)
        return critic_loss.detach()
