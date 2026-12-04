from __future__ import annotations

import math

import torch

from models.critic import ActorCritic
from models.flow_policy import FlowPolicy, action_noise


def clipped_endpoint(
    replay_actions: torch.Tensor,
    velocity_gap: torch.Tensor,
    tau: torch.Tensor,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    keep = velocity_gap.abs() < alpha
    # Eq. (5) zeros the Q gradient at the boundaries as well as outside them.
    gap = torch.where(keep, velocity_gap, velocity_gap.detach().clamp(-alpha, alpha))
    return replay_actions + (1 - tau) * gap, keep


class Agent(ActorCritic):
    """QF3 velocity clipping with the shared primitive or chunk critic."""

    def __init__(self, obs_dim: int, action_dim: int, config, device):
        horizon = getattr(config, "horizon", 1)
        super().__init__(obs_dim, action_dim, config, device, critic_horizon=horizon)
        self.action_dim = action_dim
        self.flow_steps = config.flow_steps
        self.alpha = getattr(config, "qf3_alpha", 1.0)
        self.lambda_cfm = getattr(config, "qf3_lambda_cfm", 0.5)
        if not math.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("QF3 velocity clipping threshold must be finite and positive.")
        if not math.isfinite(self.lambda_cfm) or self.lambda_cfm < 0:
            raise ValueError("QF3 CFM weight must be finite and nonnegative.")
        self.flow = FlowPolicy(obs_dim, action_dim * horizon, config.hidden_dim).to(device)
        self.actor_optimizer = torch.optim.Adam(self.flow.parameters(), lr=config.lr)

    def _sample_chunk(self, obs: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        return self.flow.sample(obs, self.flow_steps, generator)

    def act(self, obs: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        return self._sample_chunk(obs, generator)[:, :self.action_dim]

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        batch = self.critic_batch(batch)
        obs = batch["obs"]
        replay_actions = batch["actions"].detach()
        next_actions = self._sample_chunk(batch["next_obs"])
        noise = action_noise(obs, self.flow.action_dim)
        tau = torch.rand_like(replay_actions[:, :1])
        x_tau = torch.lerp(noise, replay_actions, tau)
        gap = self.flow(obs, x_tau, tau) - (replay_actions - noise)

        query, keep = clipped_endpoint(replay_actions, gap, tau, self.alpha)
        q_loss = -self.critic.minimum(obs, query).mean()
        cfm_loss = gap.square().mean()
        loss = q_loss + self.lambda_cfm * cfm_loss
        self.actor_optimizer.zero_grad(set_to_none=True)
        loss.backward(inputs=tuple(self.flow.parameters()))
        self.actor_optimizer.step()
        critic_loss = self.update_critic(batch, next_actions)

        return {
            "critic_loss": critic_loss,
            "actor_loss": loss.detach(),
            "cfm_loss": cfm_loss.detach(),
            "q_loss": q_loss.detach(),
            "velocity_keep_ratio": keep.float().mean(),
        }
