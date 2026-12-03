from __future__ import annotations

from itertools import chain

import torch
from torch.nn import functional as F

from models.critic import ActorCritic
from models.flow_policy import FlowPolicy, action_noise, conditional_flow_loss, mlp


class Agent(ActorCritic):
    """FQL with a behavioral flow teacher and a Q-optimized one-step actor."""

    def __init__(self, obs_dim: int, action_dim: int, config, device):
        horizon = getattr(config, "horizon", 1)
        super().__init__(obs_dim, action_dim, config, device, critic_horizon=horizon)
        self.action_dim = action_dim
        self.chunk_dim = action_dim * horizon
        self.flow_steps = config.flow_steps
        self.distillation_weight = config.fql_alpha
        self.flow = FlowPolicy(obs_dim, self.chunk_dim, config.hidden_dim).to(device)
        self.actor = mlp(obs_dim + self.chunk_dim, self.chunk_dim, config.hidden_dim).to(device)
        self.actor_optimizer = torch.optim.Adam(chain(self.flow.parameters(), self.actor.parameters()), lr=config.lr)

    @torch.no_grad()
    def _sample_chunk(self, obs: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        noise = action_noise(obs, self.chunk_dim, generator)
        return self.actor(torch.cat((obs, noise), dim=-1)).clamp(-1, 1)

    def act(self, obs: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        return self._sample_chunk(obs, generator)[:, :self.action_dim]

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        batch = self.critic_batch(batch)
        obs = batch["obs"]
        next_actions = self._sample_chunk(batch["next_obs"])
        cfm_loss, _, _ = conditional_flow_loss(self.flow, obs, batch["actions"])
        noise = action_noise(obs, self.chunk_dim)
        with torch.no_grad():
            teacher_actions = self.flow.integrate(obs, noise, self.flow_steps)

        actor_actions = self.actor(torch.cat((obs, noise), dim=-1))
        distillation_loss = F.mse_loss(actor_actions, teacher_actions)
        q1, q2 = self.critic(obs, actor_actions.clamp(-1, 1))
        q_loss = -(q1 + q2).mean() / 2
        loss = cfm_loss + self.distillation_weight * distillation_loss + q_loss
        self.actor_optimizer.zero_grad(set_to_none=True)
        loss.backward(inputs=tuple(chain(self.flow.parameters(), self.actor.parameters())))
        self.actor_optimizer.step()
        critic_loss = self.update_critic(batch, next_actions)

        return {
            "critic_loss": critic_loss,
            "actor_loss": loss.detach(),
            "cfm_loss": cfm_loss.detach(),
            "distillation_loss": distillation_loss.detach(),
            "q_loss": q_loss.detach(),
        }
