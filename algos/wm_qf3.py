import math
from typing import NamedTuple

import torch
from torch.nn import functional as F

from algos.qf3_clipped import clipped_endpoint
from models.critic import ActorCritic
from models.flow_policy import FlowPolicy, action_noise, conditional_flow_loss, proximity_mask
from models.world_model import DirectChunkWorldModel, WorldModel


def directional_agreement(member_gradients):
    """Mean cosine over all distinct ensemble-member pairs for each chunk."""
    normalized = F.normalize(member_gradients.flatten(start_dim=2), dim=-1, eps=1e-8)
    members = normalized.shape[0]
    # Expand the squared sum and remove the diagonal self-products.
    off_diagonal = normalized.sum(dim=0).square().sum(dim=-1) - normalized.square().sum(dim=(0, 2))
    return (off_diagonal / (members * (members - 1))).clamp(-1, 1)


def directional_weights(agreement, eta):
    if eta is None:
        return torch.ones_like(agreement)
    return ((agreement - eta) / (1 - eta)).clamp(0, 1)


def blend_chunk_gradients(wm, qf3, weights):
    """Match action-gradient RMS before applying each chunk's consensus weight."""
    wm, qf3 = wm.detach(), qf3.detach()
    weights = weights.detach()[:, None, None]
    wm_rms = wm.square().mean().sqrt()
    qf3_rms = qf3.square().mean().sqrt()
    epsilon = 1e-8
    match = (qf3_rms + epsilon) / (wm_rms + epsilon)
    wm_component = weights * (wm * match)
    hybrid = wm_component + (1 - weights) * qf3
    return hybrid, wm_component, wm_rms, qf3_rms


class HybridGradient(NamedTuple):
    blended: torch.Tensor
    wm_component: torch.Tensor
    qf3: torch.Tensor
    members: torch.Tensor
    agreement: torch.Tensor
    weights: torch.Tensor
    metrics: dict[str, torch.Tensor]


def rms_scale(gradient, velocity_keep, target):
    """Measure actor-eligible action coordinates and cap their batch RMS."""
    eligible = gradient.masked_fill(~velocity_keep.reshape_as(gradient), 0)
    rms = eligible.square().mean().sqrt()
    return rms, target / rms.clamp_min(target)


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
        self.chunk_wm = getattr(config, "chunk_wm", False)
        self.hybrid_qf3_fallback = getattr(config, "hybrid_qf3_fallback", False)
        self.dir_gate_eta = getattr(config, "dir_gate_eta", None)
        if self.hybrid_qf3_fallback and self.dir_gate_eta is None:
            self.dir_gate_eta = 0.65
        self.wm_grad_rms_target = None
        if getattr(config, "wm_grad_norm", "none") == "rms":
            target = getattr(config, "wm_grad_rms_target", None)
            if not self.chunk_wm or target is None or not math.isfinite(target) or target <= 0:
                raise ValueError("WM gradient RMS requires Direct-Chunk WM and a finite positive target.")
            self.wm_grad_rms_target = target
        if self.hybrid_qf3_fallback and (
            not self.chunk_wm or self.lambda_wm != 1.0 or self.prox_delta is not None
            or self.cap is not None or self.tau_min != 0 or self.wm_grad_rms_target is not None
        ):
            raise ValueError("Hybrid QF3 requires Direct-Chunk WM, unit value guidance, and no legacy filtering.")
        if self.chunk_wm:
            eta = self.dir_gate_eta
            if eta is not None and (not math.isfinite(eta) or not -1 <= eta < 1):
                raise ValueError("Directional agreement threshold must be finite and in [-1, 1).")
            self.direct_alpha = getattr(config, "qf3_alpha", 1.0)
            self.direct_cfm_weight = getattr(config, "qf3_lambda_cfm", 0.5)
            if not math.isfinite(self.direct_alpha) or self.direct_alpha <= 0:
                raise ValueError("Direct WM velocity clipping threshold must be finite and positive.")
            if not math.isfinite(self.direct_cfm_weight) or self.direct_cfm_weight <= 0:
                raise ValueError("Direct WM CFM weight must be finite and positive.")
            self.world_model = DirectChunkWorldModel(
                obs_dim, action_dim, config.hidden_dim, goal_dim, self.horizon,
                obs_norm=getattr(config, "wm_obs_norm", False),
                arch=getattr(config, "wm_arch", "mlp"),
            ).to(device)
        else:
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

    @torch.no_grad()
    def sample_member_chunks(self, member_states, generator=None):
        """Sample a detached full tail chunk per predicted state with shared member noise."""
        members, batch_size, _ = member_states.shape
        noise = action_noise(member_states[0], self.flow.action_dim, generator)
        shared_noise = noise.unsqueeze(0).expand(members, -1, -1).flatten(end_dim=1)
        chunks = self.flow.integrate(member_states.flatten(end_dim=1), shared_noise, self.flow_steps)
        return chunks.reshape(members, batch_size, self.flow.action_dim)

    def direct_member_returns(self, obs, actions, generator=None):
        """Score each direct model member's chunk return with a target-critic bootstrap."""
        states, rewards = self.world_model.step(obs, actions, freeze_parameters=True)
        tail_chunks = self.sample_member_chunks(states.detach(), generator)
        tail_values = self.target_critic.minimum(states, tail_chunks)
        return rewards + self.critic_discount * tail_values

    def member_return_gradients(self, obs, base, generator=None):
        """Differentiate each direct model member's return through its own action chunk."""
        members = self.world_model.ensemble_size
        actions = base.detach().unsqueeze(0).expand(members, -1, -1, -1).clone().requires_grad_(True)
        returns = self.direct_member_returns(obs, actions, generator)
        return torch.autograd.grad(returns.sum(), actions)[0]

    def _return_gradient(self, obs, endpoint, generator=None):
        if self.chunk_wm:
            return self.member_return_gradients(obs, endpoint, generator).mean(dim=0)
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
        if self.chunk_wm:
            cfm_loss, query, tau, _ = self._direct_flow_terms(obs, chunk_actions, generator)
            return cfm_loss, query, tau
        cfm_loss, endpoint, tau = conditional_flow_loss(
            self.flow, obs, chunk_actions.flatten(start_dim=1), generator=generator
        )
        return cfm_loss, endpoint.reshape_as(chunk_actions), tau

    def _direct_flow_terms(self, obs, chunk_actions, generator=None):
        replay_actions = chunk_actions.detach().flatten(start_dim=1)
        noise = action_noise(obs, self.flow.action_dim, generator)
        tau = torch.rand((obs.shape[0], 1), dtype=obs.dtype, device=obs.device, generator=generator)
        x_tau = torch.lerp(noise, replay_actions, tau)
        gap = self.flow(obs, x_tau, tau) - (replay_actions - noise)
        query, keep = clipped_endpoint(replay_actions, gap, tau, self.direct_alpha)
        return gap.square().mean(), query.reshape_as(chunk_actions), tau, keep

    def _direct_guidance(self, obs, query, tau, velocity_keep, generator=None):
        member_gradients = self.member_return_gradients(obs, query, generator)
        agreement = directional_agreement(member_gradients)
        weights = directional_weights(agreement, self.dir_gate_eta)
        averaged = member_gradients.mean(dim=0)
        cap_triggered = None
        if self.cap is not None or self.tau_min > 0:
            averaged, _, cap_triggered = filter_gradient(
                averaged, query.detach(), query.detach(), tau, None, self.cap, self.tau_min
            )
        weighted = averaged * weights[:, None, None]
        normalization = {}
        if self.wm_grad_rms_target is not None:
            rms, scale = rms_scale(weighted, velocity_keep, self.wm_grad_rms_target)
            weighted = weighted * scale
            normalization = {
                "wm_action_grad_rms": rms,
                "wm_action_grad_rms_scale": scale,
                "wm_action_grad_rms_applied": rms * scale,
            }
        # Match QF3's batch mean of per-sample inner products over the action chunk.
        guidance = (weighted.detach() * query).sum(dim=(1, 2)).mean()
        return guidance, member_gradients, agreement, weights, cap_triggered, normalization

    def _critic_chunk_gradient(self, obs, query):
        # QF3 uses the online minimum critic at the velocity-clipped action chunk.
        actions = query.detach().flatten(start_dim=1).requires_grad_(True)
        values = self.critic.minimum(obs, actions)
        return torch.autograd.grad(values.sum(), actions)[0].reshape_as(query)

    def _hybrid_gradient(self, obs, query, generator=None):
        members = self.member_return_gradients(obs, query, generator)
        qf3 = self._critic_chunk_gradient(obs, query)
        agreement = directional_agreement(members)
        weights = directional_weights(agreement, self.dir_gate_eta)
        if self.updates < self.wm_warmup:
            weights = torch.zeros_like(weights)
        blended, wm_component, wm_rms, qf3_rms = blend_chunk_gradients(members.mean(dim=0), qf3, weights)
        metrics = {
            "hybrid_wm_rms_raw": wm_rms,
            "hybrid_qf3_rms_raw": qf3_rms,
            "hybrid_weight_mean": weights.mean(),
        }
        return HybridGradient(blended, wm_component, qf3, members, agreement, weights, metrics)

    def update(self, batch):
        if self.chunk_wm:
            return self._update_direct(batch)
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

    def _update_direct(self, batch):
        chunk_obs = batch["chunk_obs"]
        chunk_actions = batch["chunk_actions"]
        critic_batch = self.critic_batch(batch)
        next_actions = self.sample_chunk(critic_batch["next_obs"])
        state_mse, reward_mse = self.world_model.loss(
            chunk_obs, chunk_actions, batch["chunk_next_obs"][:, -1], critic_batch["rewards"]
        )
        self.model_optimizer.zero_grad(set_to_none=True)
        (state_mse + reward_mse).backward()
        self.model_optimizer.step()

        cfm_loss, query, tau, velocity_keep = self._direct_flow_terms(chunk_obs, chunk_actions)
        guidance = cfm_loss.new_zeros(())
        normalization = {}
        if self.hybrid_qf3_fallback:
            if self.updates >= self.wm_warmup:
                hybrid = self._hybrid_gradient(chunk_obs, query)
                gradient = hybrid.blended
                normalization = hybrid.metrics
            else:
                gradient = self._critic_chunk_gradient(chunk_obs, query)
                normalization = {"hybrid_qf3_rms_raw": gradient.square().mean().sqrt(),
                                 "hybrid_weight_mean": cfm_loss.new_zeros(())}
            # The clipped query supplies the residual mask and (1 - tau) Jacobian once.
            guidance = (gradient * query).sum(dim=(1, 2)).mean()
        elif self.lambda_wm != 0 and self.updates >= self.wm_warmup:
            guidance, _, _, _, _, normalization = self._direct_guidance(chunk_obs, query, tau, velocity_keep)
        actor_loss = self.direct_cfm_weight * cfm_loss - self.lambda_wm * guidance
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
            "velocity_keep_ratio": velocity_keep.float().mean(),
            **normalization,
        }

    @torch.enable_grad()
    def diagnostics(self, batch):
        if self.chunk_wm:
            return self._diagnostics_direct(batch)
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

    def _diagnostics_direct(self, batch):
        chunk_obs = batch["chunk_obs"]
        chunk_actions = batch["chunk_actions"]
        state_metrics = {}
        with torch.no_grad():
            states, rewards = self.world_model.step(chunk_obs, chunk_actions)
            error = self.world_model.state_error(states.mean(dim=0), batch["chunk_next_obs"][:, -1])
            step_mse = error.mean()
            if self.world_model.obs_std is not None:
                state_metrics["wm_normalized_mse_Hstep"] = (error / self.world_model.obs_std.square()).mean()
            target_returns = self.critic_batch(batch)["rewards"]
            reward_mse = (rewards.mean(dim=0) - target_returns).square().mean()

        rng = self.diagnostic_generator
        cfm_loss, query, tau, velocity_keep = self._direct_flow_terms(chunk_obs, chunk_actions, rng)
        hybrid = None
        if self.hybrid_qf3_fallback:
            hybrid = self._hybrid_gradient(chunk_obs, query, rng)
            member_gradients, dir_cos, weights = hybrid.members, hybrid.agreement, hybrid.weights
            cap_triggered = None
            normalization = hybrid.metrics
            guidance = (hybrid.wm_component * query).sum(dim=(1, 2)).mean()
        else:
            guidance, member_gradients, dir_cos, weights, cap_triggered, normalization = self._direct_guidance(
                chunk_obs, query, tau, velocity_keep, rng
            )
        actor_parameters = tuple(self.flow.parameters())
        cfm_norm = parameter_gradient_norm(cfm_loss, actor_parameters, retain_graph=True)
        if hybrid is not None:
            blended_loss = -(hybrid.blended * query).sum(dim=(1, 2)).mean()
            hybrid_norm = parameter_gradient_norm(blended_loss, actor_parameters, retain_graph=True)
            normalization["hybrid_actor_grad_ratio_effective"] = (
                None if cfm_norm.item() == 0 else hybrid_norm / (self.direct_cfm_weight * cfm_norm)
            )
        wm_norm = parameter_gradient_norm(-guidance, actor_parameters)
        ratio = None if cfm_norm.item() == 0 else wm_norm / cfm_norm
        effective_weight = abs(self.lambda_wm) / self.direct_cfm_weight if self.updates >= self.wm_warmup else 0.0

        averaged = member_gradients.mean(dim=0).flatten(start_dim=1)
        norms = torch.linalg.vector_norm(averaged, dim=1)
        if hybrid is None:
            q_gradients = self._critic_chunk_gradient(chunk_obs[:32], query[:32]).flatten(start_dim=1)
        else:
            q_gradients = hybrid.qf3[:32].flatten(start_dim=1)
        critic_cos = F.cosine_similarity(averaged[:32], q_gradients, dim=1).mean()
        return {
            "wm_mse_1step": None,
            "wm_mse_Hstep": step_mse,
            **state_metrics,
            "wm_reward_mse_Hstep": reward_mse,
            "grad_norm_p50": norms.median(),
            "grad_norm_p95": norms.quantile(0.95),
            "grad_norm_max": norms.max(),
            "prox_keep_ratio": None,
            "cap_trigger_ratio": None if cap_triggered is None else cap_triggered.float().mean(),
            "late_tau_ratio": None if self.tau_min == 0 else (tau >= self.tau_min).float().mean(),
            "grad_sim_agreement": critic_cos,
            "ens_grad_cos_p50": dir_cos.median(),
            "dir_gate_keep_ratio": (weights > 0).float().mean(),
            "dir_gate_mean_weight": weights.mean(),
            "velocity_keep_ratio": velocity_keep.float().mean(),
            "actor_grad_norm_wm": wm_norm,
            "actor_grad_norm_cfm": cfm_norm,
            "actor_grad_ratio": ratio,
            "actor_grad_ratio_effective": None if ratio is None else ratio * effective_weight,
            **normalization,
        }
