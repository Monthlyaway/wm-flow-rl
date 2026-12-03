from __future__ import annotations

import torch

from models.critic import ActorCritic
from models.flow_policy import FlowPolicy, conditional_flow_loss, proximity_mask


class Agent(ActorCritic):
    """Flow matching with the replay-proximity-filtered TD critic gradient."""

    def __init__(self, obs_dim: int, action_dim: int, config, device):
        horizon = getattr(config, "horizon", 1)
        super().__init__(obs_dim, action_dim, config, device, critic_horizon=horizon)
        self.action_dim = action_dim
        self.flow_steps = config.flow_steps
        self.prox_delta = config.prox_delta
        self.lambda_q = config.lambda_q
        self.flow = FlowPolicy(obs_dim, action_dim * horizon, config.hidden_dim).to(device)
        self.actor_optimizer = torch.optim.Adam(self.flow.parameters(), lr=config.lr)

    def _sample_chunk(self, obs: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        return self.flow.sample(obs, self.flow_steps, generator)

    def act(self, obs: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        return self._sample_chunk(obs, generator)[:, :self.action_dim]

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        batch = self.critic_batch(batch)
        obs = batch["obs"]
        replay_actions = batch["actions"]
        next_actions = self._sample_chunk(batch["next_obs"])
        cfm_loss, endpoint, _ = conditional_flow_loss(self.flow, obs, replay_actions)

        query_actions = endpoint.detach().requires_grad_(True)
        q = self.critic.minimum(obs, query_actions)
        (q_gradient,) = torch.autograd.grad(q.sum(), query_actions)
        mask = proximity_mask(query_actions, replay_actions, self.prox_delta)
        guided_loss = -(q_gradient * mask * endpoint).mean()
        loss = cfm_loss + self.lambda_q * guided_loss
        self.actor_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.actor_optimizer.step()
        critic_loss = self.update_critic(batch, next_actions)

        return {
            "critic_loss": critic_loss,
            "actor_loss": loss.detach(),
            "cfm_loss": cfm_loss.detach(),
            "guided_loss": guided_loss.detach(),
            "prox_keep_ratio": mask.float().mean(),
        }
