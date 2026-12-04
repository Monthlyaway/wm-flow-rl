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
    def __init__(self, obs_dim, action_features, hidden_dim, goal_dim, ensemble_size):
        super().__init__()
        if not 0 <= goal_dim < obs_dim:
            raise ValueError("goal_dim must be nonnegative and smaller than obs_dim")
        self.ensemble_size = ensemble_size
        self.hidden_dim = hidden_dim
        self.state_dim = obs_dim - goal_dim
        self.goal_dim = goal_dim
        self.hidden_layers = nn.ModuleList(
            [
                EnsembleLinear(ensemble_size, obs_dim + action_features, hidden_dim),
                EnsembleLinear(ensemble_size, hidden_dim, hidden_dim),
                EnsembleLinear(ensemble_size, hidden_dim, hidden_dim),
            ]
        )
        self.output = EnsembleLinear(ensemble_size, hidden_dim, self.state_dim + 1)
        nn.init.uniform_(self.output.weight, -0.01, 0.01)
        nn.init.zeros_(self.output.bias)

    def initial_states(self, obs):
        return obs.unsqueeze(0).expand(self.ensemble_size, -1, -1)

    def _predict(self, states, member_actions, freeze_parameters):
        hidden = torch.cat((states, member_actions), dim=-1)
        for layer in self.hidden_layers:
            hidden = F.silu(F.layer_norm(layer(hidden, freeze_parameters), (self.hidden_dim,)))
        output = self.output(hidden, freeze_parameters)
        next_states = states[..., :self.state_dim] + output[..., :-1]
        if self.goal_dim:
            next_states = torch.cat((next_states, states[..., self.state_dim:]), dim=-1)
        return next_states, output[..., -1:]

    def state_error(self, predicted, actual):
        return (predicted[..., :self.state_dim] - actual[..., :self.state_dim]).square()

    def _bootstrap_loss(self, predicted_states, predicted_rewards, next_obs, rewards):
        state_error = self.state_error(predicted_states, next_obs).mean(dim=-1)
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

    def __init__(self, obs_dim, action_dim, hidden_dim, goal_dim, horizon):
        if horizon <= 0:
            raise ValueError("Chunk horizon must be positive.")
        super().__init__(obs_dim, action_dim * horizon, hidden_dim, goal_dim, ensemble_size=3)
        self.horizon = horizon
        self.action_dim = action_dim

    def step(self, obs, actions, *, freeze_parameters=False):
        """Predict [E,B,S] endpoint states and [E,B,1] chunk returns in one pass."""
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
        return self._predict(self.initial_states(obs), member_actions, freeze_parameters)

    def loss(self, obs, actions, next_obs, discounted_returns):
        if discounted_returns.ndim == 1:
            discounted_returns = discounted_returns.unsqueeze(-1)
        if next_obs.shape != obs.shape or discounted_returns.shape != (obs.shape[0], 1):
            raise ValueError("Chunk targets require [B,S] endpoint states and one discounted return per row.")
        predicted_states, predicted_returns = self.step(obs, actions)
        return self._bootstrap_loss(predicted_states, predicted_returns, next_obs, discounted_returns)
