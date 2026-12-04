import torch
from torch.nn import functional as F

from models.critic import ActorCritic
from models.flow_policy import FlowPolicy, conditional_flow_loss, proximity_mask
from models.world_model import WorldModel


def filter_gradient(gradient, endpoint, reference, tau, prox_delta, cap, tau_min):
    keep = proximity_mask(endpoint, reference, prox_delta)
    gradient = gradient * keep
    triggered = torch.zeros_like(tau[:, 0], dtype=torch.bool)
    if cap is not None:
        norms = torch.linalg.vector_norm(gradient.flatten(start_dim=1), dim=1)
        threshold = cap * norms.median()
        triggered = norms > threshold
        scale = torch.where(
            triggered, threshold / norms.clamp_min(torch.finfo(norms.dtype).tiny), 1.0
        )
        gradient = gradient * scale[:, None, None]
    return gradient * (tau >= tau_min).unsqueeze(-1), keep, triggered


def parameter_gradient_norm(loss, parameters, *, retain_graph=False):
    gradients = torch.autograd.grad(loss, parameters, retain_graph=retain_graph)
    return torch.linalg.vector_norm(torch.cat([gradient.flatten() for gradient in gradients]))


class Agent(ActorCritic):
    def __init__(self, obs_dim, action_dim, config, device):
        super().__init__(obs_dim, action_dim, config, device, critic_horizon=config.horizon)
        self.horizon = config.horizon
        self.action_dim = action_dim
        self.flow_steps = config.flow_steps
        self.prox_delta = config.prox_delta
        self.cap = config.cap
        self.tau_min = config.tau_min
        self.lambda_wm = config.lambda_wm
        self.wm_warmup = getattr(config, "wm_warmup", 0)
        self.updates = 0
        self.flow = FlowPolicy(obs_dim, self.horizon * action_dim, config.hidden_dim).to(device)
        goal_dim = getattr(config, "goal_dim", 0)
        self.world_model = WorldModel(obs_dim, action_dim, config.hidden_dim, goal_dim).to(device)
        self.actor_optimizer = torch.optim.Adam(self.flow.parameters(), lr=config.lr)
        wm_lr = getattr(config, "wm_lr", None)
        self.model_optimizer = torch.optim.Adam(
            self.world_model.parameters(), lr=config.lr if wm_lr is None else wm_lr
        )
        diag_seed = getattr(config, "seed", 0) + 2107
        self.diagnostic_generator = torch.Generator(device=device).manual_seed(diag_seed)

    def sample_chunk(self, obs, generator=None):
        return self.flow.sample(obs, self.flow_steps, generator=generator)

    def act(self, obs, generator=None):
        return self.sample_chunk(obs, generator)[:, :self.action_dim]

    def _return_gradient(self, obs, endpoint, generator=None):
        actions = endpoint.detach().requires_grad_(True)
        states = self.world_model.initial_states(obs)
        total_return = 0.0
        discount = 1.0
        for action in actions.unbind(dim=1):
            states, reward = self.world_model.step(states, action, freeze_parameters=True)
            total_return = total_return + discount * reward
            discount *= self.gamma

        terminal_states = states.flatten(end_dim=1)
        # Differentiate tail Q through the predicted state, holding the next chunk fixed.
        terminal_actions = self.sample_chunk(terminal_states.detach(), generator=generator)
        tail_q = self.target_critic.minimum(terminal_states, terminal_actions)
        member_returns = total_return + discount * tail_q.reshape_as(total_return)
        return torch.autograd.grad(member_returns.mean(dim=0).sum(), actions)[0]

    def _flow_terms(self, obs, chunk_actions, generator=None):
        cfm_loss, endpoint, tau = conditional_flow_loss(
            self.flow, obs, chunk_actions.flatten(start_dim=1), generator=generator
        )
        return cfm_loss, endpoint.reshape_as(chunk_actions), tau

    def update(self, batch):
        chunk_obs = batch["chunk_obs"]
        chunk_actions = batch["chunk_actions"]
        critic_batch = self.critic_batch(batch)
        next_actions = self.sample_chunk(critic_batch["next_obs"])

        state_mse, reward_mse = self.world_model.loss(
            batch["obs"], batch["actions"], batch["next_obs"], batch["rewards"]
        )
        model_loss = state_mse + reward_mse
        self.model_optimizer.zero_grad(set_to_none=True)
        model_loss.backward()
        self.model_optimizer.step()

        cfm_loss, endpoint, tau = self._flow_terms(chunk_obs, chunk_actions)
        guidance = cfm_loss.new_zeros(())
        if self.updates >= self.wm_warmup:
            raw_gradient = self._return_gradient(chunk_obs, endpoint)
            filtered_gradient, _, _ = filter_gradient(
                raw_gradient, endpoint.detach(), chunk_actions, tau,
                self.prox_delta, self.cap, self.tau_min,
            )
            guidance = (filtered_gradient * endpoint).mean()
        actor_loss = cfm_loss - self.lambda_wm * guidance
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()
        critic_loss = self.update_critic(critic_batch, next_actions)
        self.updates += 1

        return {
            "actor_loss": actor_loss.detach(),
            "cfm_loss": cfm_loss.detach(),
            "wm_guidance": guidance.detach(),
            "critic_loss": critic_loss,
            "wm_state_loss": state_mse.detach(),
            "wm_reward_loss": reward_mse.detach(),
        }

    @torch.enable_grad()
    def diagnostics(self, batch):
        chunk_obs = batch["chunk_obs"]
        chunk_actions = batch["chunk_actions"]
        with torch.no_grad():
            predicted = self.world_model.predict_chunk(chunk_obs, chunk_actions).mean(dim=0)
            step_mse = self.world_model.state_error(predicted, batch["chunk_next_obs"]).mean(dim=(0, 2))

        cfm_loss, endpoint, tau = self._flow_terms(chunk_obs, chunk_actions, self.diagnostic_generator)
        raw_gradient = self._return_gradient(chunk_obs, endpoint, self.diagnostic_generator)
        filtered_gradient, keep, triggered = filter_gradient(
            raw_gradient, endpoint.detach(), chunk_actions, tau, self.prox_delta, self.cap, self.tau_min
        )
        actor_parameters = tuple(self.flow.parameters())
        cfm_norm = parameter_gradient_norm(cfm_loss, actor_parameters, retain_graph=True)
        wm_loss = -(filtered_gradient * endpoint).mean()
        wm_norm = parameter_gradient_norm(wm_loss, actor_parameters)
        ratio = None if cfm_norm.item() == 0 else wm_norm / cfm_norm
        effective_weight = abs(self.lambda_wm) if self.updates >= self.wm_warmup else 0.0

        norms = torch.linalg.vector_norm(raw_gradient.flatten(start_dim=1), dim=1)
        q_actions = endpoint[:32].flatten(start_dim=1).detach().requires_grad_(True)
        q_values = self.critic.minimum(chunk_obs[:32], q_actions)
        q_gradient = torch.autograd.grad(q_values.sum(), q_actions)[0]
        agreement = F.cosine_similarity(
            raw_gradient[:32].flatten(start_dim=1), q_gradient, dim=-1
        ).mean()

        return {
            "wm_mse_1step": step_mse[0],
            "wm_mse_Hstep": step_mse[-1],
            "grad_norm_p50": norms.median(),
            "grad_norm_p95": norms.quantile(0.95),
            "grad_norm_max": norms.max(),
            "prox_keep_ratio": keep.float().mean(),
            "cap_trigger_ratio": triggered.float().mean(),
            "late_tau_ratio": (tau >= self.tau_min).float().mean(),
            "grad_sim_agreement": agreement,
            "actor_grad_norm_wm": wm_norm,
            "actor_grad_norm_cfm": cfm_norm,
            "actor_grad_ratio": ratio,
            "actor_grad_ratio_effective": None if ratio is None else ratio * effective_weight,
        }
