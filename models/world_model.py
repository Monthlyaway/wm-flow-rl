import math

import torch
from torch import nn
from torch.nn import functional as F


class EnsembleLinear(nn.Module):
    def __init__(self, ensemble_size, input_dim, output_dim):
        super().__init__()
        scale = 1 / math.sqrt(input_dim)
        self.weight = nn.Parameter(torch.empty(ensemble_size, input_dim, output_dim))
        self.bias = nn.Parameter(torch.empty(ensemble_size, 1, output_dim))
        nn.init.uniform_(self.weight, -scale, scale)
        nn.init.uniform_(self.bias, -scale, scale)

    def forward(self, inputs, freeze_parameters):
        weight = self.weight.detach() if freeze_parameters else self.weight
        bias = self.bias.detach() if freeze_parameters else self.bias
        return torch.bmm(inputs, weight) + bias


class _ResidualWorldModel(nn.Module):
    def __init__(self, obs_dim, action_features, hidden_dim, goal_dim, ensemble_size, *, residual=False):
        super().__init__()
        if not 0 <= goal_dim < obs_dim:
            raise ValueError("goal_dim must be nonnegative and smaller than obs_dim")
        self.ensemble_size = ensemble_size
        self.hidden_dim = hidden_dim
        self.state_dim = obs_dim - goal_dim
        self.goal_dim = goal_dim
        input_dim = obs_dim + action_features
        self.input_projection = EnsembleLinear(ensemble_size, input_dim, hidden_dim) if residual else None
        self.hidden_layers = nn.ModuleList(
            [
                EnsembleLinear(ensemble_size, hidden_dim if residual else input_dim, hidden_dim),
                EnsembleLinear(ensemble_size, hidden_dim, hidden_dim),
                EnsembleLinear(ensemble_size, hidden_dim, hidden_dim),
            ]
        )
        self.output = EnsembleLinear(ensemble_size, hidden_dim, self.state_dim + 1)
        nn.init.uniform_(self.output.weight, -0.01, 0.01)
        nn.init.zeros_(self.output.bias)

    def initial_states(self, obs):
        return obs.unsqueeze(0).expand(self.ensemble_size, -1, -1)

    def _output(self, states, member_actions, freeze_parameters):
        hidden = torch.cat((states, member_actions), dim=-1)
        residual = self.input_projection is not None
        if residual:
            projected = self.input_projection(hidden, freeze_parameters)
            hidden = F.silu(F.layer_norm(projected, (self.hidden_dim,)))
        for layer in self.hidden_layers:
            activation = F.silu(F.layer_norm(layer(hidden, freeze_parameters), (self.hidden_dim,)))
            hidden = hidden + activation if residual else activation
        return self.output(hidden, freeze_parameters)

    def _next_states(self, states, delta):
        next_states = states[..., :self.state_dim] + delta
        if self.goal_dim:
            next_states = torch.cat((next_states, states[..., self.state_dim:]), dim=-1)
        return next_states

    def _predict(self, states, member_actions, freeze_parameters):
        output = self._output(states, member_actions, freeze_parameters)
        return self._next_states(states, output[..., :-1]), output[..., -1:]

    def state_error(self, predicted, actual):
        return (predicted[..., :self.state_dim] - actual[..., :self.state_dim]).square()

    def _bootstrap_loss(self, predicted_states, predicted_rewards, next_obs, rewards):
        state_error = self.state_error(predicted_states, next_obs)
        return self._bootstrap_errors(state_error, predicted_rewards, rewards)

    def _bootstrap_errors(self, state_error, predicted_rewards, rewards):
        state_error = state_error.mean(dim=-1)
        reward_error = (predicted_rewards - rewards).square().squeeze(-1)
        # Independent bootstrap masks keep the members trained on different replay subsets.
        member_mask = (torch.rand_like(state_error) < 0.8).to(state_error.dtype)
        examples = member_mask.sum(dim=1).clamp_min(1)
        state_mse = ((member_mask * state_error).sum(dim=1) / examples).mean()
        reward_mse = ((member_mask * reward_error).sum(dim=1) / examples).mean()
        return state_mse, reward_mse


class WorldModel(_ResidualWorldModel):
    """Independent primitive residual dynamics and reward MLPs."""

    def __init__(self, obs_dim, action_dim, hidden_dim, goal_dim=0, ensemble_size=3):
        super().__init__(obs_dim, action_dim, hidden_dim, goal_dim, ensemble_size)

    def step(self, states, actions, *, freeze_parameters=False):
        """Advance E-by-B member states under common B-by-A actions."""
        member_actions = actions.unsqueeze(0).expand(self.ensemble_size, -1, -1)
        return self._predict(states, member_actions, freeze_parameters)

    def loss(self, obs, actions, next_obs, rewards):
        predicted_states, predicted_rewards = self.step(self.initial_states(obs), actions)
        return self._bootstrap_loss(predicted_states, predicted_rewards, next_obs, rewards)

    def predict_chunk(self, obs, actions):
        """Return every model state's prediction at every chunk step."""
        states = self.initial_states(obs)
        predictions = []
        for action in actions.unbind(dim=1):
            states, _ = self.step(states, action)
            predictions.append(states)
        return torch.stack(predictions, dim=2)


class DirectChunkWorldModel(_ResidualWorldModel):
    """Three independent models of the state delta and discounted return of a full chunk."""

    def __init__(self, obs_dim, action_dim, hidden_dim, goal_dim, horizon, *, obs_norm=False, arch="mlp"):
        if horizon <= 0:
            raise ValueError("Chunk horizon must be positive.")
        if arch not in ("mlp", "resln"):
            raise ValueError(f"Unknown direct chunk world-model architecture: {arch!r}.")
        residual = arch == "resln"
        wm_width = 512 if residual else hidden_dim
        super().__init__(obs_dim, action_dim * horizon, wm_width, goal_dim, ensemble_size=3, residual=residual)
        self.horizon = horizon
        self.action_dim = action_dim
        if obs_norm and goal_dim not in (0, self.state_dim):
            raise ValueError("World-model normalization requires full observation goals or no goals.")
        self.register_buffer("obs_mean", torch.zeros(self.state_dim) if obs_norm else None)
        self.register_buffer("obs_std", torch.ones(self.state_dim) if obs_norm else None)

    @torch.no_grad()
    def set_obs_stats(self, obs_mean, obs_std):
        """Install the offline training split's state-coordinate statistics."""
        if self.obs_std is None:
            raise ValueError("World-model observation normalization is disabled.")
        mean = torch.as_tensor(obs_mean, device=self.obs_mean.device, dtype=self.obs_mean.dtype)
        std = torch.as_tensor(obs_std, device=self.obs_std.device, dtype=self.obs_std.dtype)
        if mean.shape != self.obs_mean.shape or std.shape != self.obs_std.shape:
            raise ValueError(f"Expected one mean and standard deviation per state coordinate ({self.state_dim}).")
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std < 0).any():
            raise ValueError("World-model observation statistics must be finite, with nonnegative standard deviations.")
        self.obs_mean.copy_(mean)
        self.obs_std.copy_(std.clamp_min(1e-3))

    def _chunk_output(self, obs, actions, freeze_parameters):
        if obs.ndim != 2 or obs.shape[-1] != self.state_dim + self.goal_dim:
            raise ValueError(f"Expected [B,S] observations, got shape {tuple(obs.shape)}.")
        expected = (obs.shape[0], self.horizon, self.action_dim)
        if actions.ndim not in (3, 4) or actions.shape[-3:] != expected:
            raise ValueError(f"Expected action chunks ending in {expected}, got shape {tuple(actions.shape)}.")
        if actions.ndim == 4 and actions.shape[0] != self.ensemble_size:
            raise ValueError(f"Expected {self.ensemble_size} ensemble members, got {actions.shape[0]}.")
        member_actions = actions.flatten(start_dim=-2)
        if actions.ndim == 3:
            member_actions = member_actions.unsqueeze(0).expand(self.ensemble_size, -1, -1)
        if self.obs_std is not None:
            # Future goals are copies of observations from the same training split.
            components = obs.reshape(obs.shape[0], 1 + bool(self.goal_dim), self.state_dim)
            obs = ((components - self.obs_mean) / self.obs_std).flatten(1)
        return self._output(self.initial_states(obs), member_actions, freeze_parameters)

    def step(self, obs, actions, *, freeze_parameters=False):
        """Predict raw [E,B,S] endpoint states and [E,B,1] chunk returns."""
        output = self._chunk_output(obs, actions, freeze_parameters)
        delta = output[..., :-1]
        if self.obs_std is not None:
            delta = delta * self.obs_std
        states = self._next_states(self.initial_states(obs), delta)
        return states, output[..., -1:]

    def loss(self, obs, actions, next_obs, discounted_returns):
        if discounted_returns.ndim == 1:
            discounted_returns = discounted_returns.unsqueeze(-1)
        if next_obs.shape != obs.shape or discounted_returns.shape != (obs.shape[0], 1):
            raise ValueError("Chunk targets require [B,S] endpoint states and one discounted return per row.")
        if self.obs_std is not None:
            output = self._chunk_output(obs, actions, freeze_parameters=False)
            target_delta = (next_obs[..., :self.state_dim] - obs[..., :self.state_dim]) / self.obs_std
            state_error = (output[..., :-1] - target_delta).square()
            return self._bootstrap_errors(state_error, output[..., -1:], discounted_returns)
        predicted_states, predicted_returns = self.step(obs, actions)
        return self._bootstrap_loss(predicted_states, predicted_returns, next_obs, discounted_returns)
