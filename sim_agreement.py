"""Compare world-model and random directions on paired, CPU simulator rollouts."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from envs import make_eval_env
from goal_features import encode_observation
from train import Policy, build_agent, git_hash, write_json


STATES = 32
EPSILON = 0.05
MIN_DENOMINATOR = 1e-8
FIRST_SEED = 4_000_000_000  # Training draws reset seeds below 2**31.
MAX_PREFIX_STEPS = 96
REFERENCE_SEED_OFFSET = 3 * 2**32


def integration_state(env):
    import mujoco

    model, data = env.unwrapped.model, env.unwrapped.data
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model, spec), dtype=np.float64)
    mujoco.mj_getState(model, data, state, spec)
    return state


def reset_to_goal(env, seed, goal):
    options = {"task_id": goal} if goal is not None else None
    observation, _ = env.reset(seed=seed, options=options)
    return observation


def replay_prefix(env, seed, goal, actions):
    observation = reset_to_goal(env, seed, goal)
    for action in actions:
        observation, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            return None
    return observation.copy(), integration_state(env)


def policy_prefix(env, seed, goal, steps, policy):
    """Collect a bounded policy prefix ending at a state that can still be stepped."""
    observation = reset_to_goal(env, seed, goal)
    action_space = env.action_space
    actions = np.empty((steps, *action_space.shape), dtype=np.float32)
    start = (observation.copy(), integration_state(env))
    for step in range(steps):
        action = np.asarray(policy(observation), dtype=np.float32)
        if action.shape != action_space.shape or not np.isfinite(action).all():
            raise ValueError(f"Invalid reference action for reset seed {seed}: {action!r}")
        actions[step] = np.clip(action, action_space.low, action_space.high)
        observation, _, terminated, truncated, _ = env.step(actions[step])
        if terminated or truncated:
            return actions[:step], start
        start = (observation.copy(), integration_state(env))
    return actions, start


def simulate(env, actions, gamma):
    rewards = []
    for action in actions:
        observation, reward, terminated, truncated, _ = env.step(action)
        rewards.append(float(reward))
        if terminated or truncated:
            break
    value = sum(gamma**step * reward for step, reward in enumerate(rewards))
    finished = terminated or truncated
    return value, observation, finished, rewards


@torch.no_grad()
def model_rollout(agent, observation, actions):
    if getattr(agent, "chunk_wm", False):
        states, returns = agent.world_model.step(observation, actions)
        return float(returns.mean()), states.flatten(end_dim=1)
    states = agent.world_model.initial_states(observation)
    returns = observation.new_zeros(states.shape[:2] + (1,))
    for step, action in enumerate(actions.unbind(dim=1)):
        states, reward = agent.world_model.step(states, action)
        returns += agent.gamma**step * reward
    return float(returns.mean()), states.flatten(end_dim=1)


@torch.no_grad()
def tail_value(agent, states, terminal_actions):
    return float(agent.target_critic.minimum(states, terminal_actions).mean())


def perturb(base, direction, low, high):
    proposed = base + EPSILON * direction
    action = np.clip(proposed, low, high)
    return action, float(np.linalg.norm(action - base)), int(np.count_nonzero(action != proposed))


def contrast(branches, sim_key, model_key):
    gradient, random = branches["gradient"], branches["random"]
    numerator = gradient[sim_key] - random[sim_key]
    denominator = gradient[model_key] - random[model_key]
    return {
        "sim_delta": numerator,
        "model_delta": denominator,
        "ratio": numerator / denominator if abs(denominator) >= MIN_DENOMINATOR else None,
    }


def raw_direction(agent, observation, base_actions, tail_seed):
    generator = torch.Generator().manual_seed(tail_seed)
    if not getattr(agent, "chunk_wm", False):
        gradient = agent._return_gradient(observation, base_actions, generator)
        return gradient[0].numpy(), {}

    from algos.wm_qf3 import directional_agreement, directional_weights

    members = agent.member_return_gradients(observation, base_actions, generator=generator).detach()
    if not bool(torch.isfinite(members).all()):
        raise FloatingPointError(f"Nonfinite direct world-model member gradient with tail seed {tail_seed}")
    agreement = directional_agreement(members)
    weights = directional_weights(agreement, agent.dir_gate_eta)
    if not bool(torch.isfinite(agreement).all() and torch.isfinite(weights).all()):
        raise FloatingPointError(f"Nonfinite directional trust score with tail seed {tail_seed}")
    member_norms = torch.linalg.vector_norm(members[:, 0].flatten(start_dim=1), dim=1)
    return members.mean(dim=0)[0].numpy(), {
        "member_gradient_norms": member_norms.tolist(),
        "directional_agreement": float(agreement[0]),
        "directional_gate_weight": float(weights[0]),
    }


def probe_state(env, agent, seed, goal, reference_policy_factory=None):
    low, high = env.action_space.low, env.action_space.high
    rng = np.random.default_rng(seed)
    prefix_steps = int(rng.integers(MAX_PREFIX_STEPS + 1))
    prefix_metadata = {}
    if reference_policy_factory is None:
        prefix = rng.uniform(low, high, (prefix_steps, agent.action_dim)).astype(np.float32)
        initial = replay_prefix(env, seed, goal, prefix)
        if initial is None:
            return {"status": "terminated_in_prefix", "reset_seed": seed, "goal_id": goal, "prefix_steps": prefix_steps}
    else:
        policy_seed = seed + REFERENCE_SEED_OFFSET
        policy = reference_policy_factory(policy_seed)
        prefix, initial = policy_prefix(env, seed, goal, prefix_steps, policy)
        prefix_metadata = {
            "requested_prefix_steps": prefix_steps,
            "reference_policy_seed": policy_seed,
            "prefix_shortened_at_episode_end": len(prefix) < prefix_steps,
            "prefix_actions_sha256": hashlib.sha256(prefix.tobytes()).hexdigest(),
        }

    goal_features = getattr(agent, "goal_features", "full")
    observation = encode_observation(torch.from_numpy(initial[0]).unsqueeze(0), goal_features)
    reference = rng.uniform(low, high, (agent.horizon, agent.action_dim)).astype(np.float32)
    flow_seed = seed + 2**32
    tail_seed = seed + 2 * 2**32
    with torch.no_grad():
        reference_tensor = torch.from_numpy(reference).unsqueeze(0)
        _, endpoint, tau = agent._flow_terms(observation, reference_tensor, torch.Generator().manual_seed(flow_seed))
        endpoint_np = endpoint[0].numpy()
        base = np.clip(endpoint_np, low, high)
        base_tensor = torch.from_numpy(base).unsqueeze(0)
        _, terminal_states = model_rollout(agent, observation, base_tensor)
        tail_generator = torch.Generator().manual_seed(tail_seed)
        if getattr(agent, "chunk_wm", False):
            terminal_actions = agent.sample_member_chunks(terminal_states.unsqueeze(1), generator=tail_generator)
            terminal_actions = terminal_actions.flatten(end_dim=1)
        else:
            terminal_actions = agent.sample_chunk(terminal_states, generator=tail_generator)

    gradient, trust = raw_direction(agent, observation, base_tensor, tail_seed)
    gradient_norm = float(np.linalg.norm(gradient))
    row = {
        "reset_seed": seed,
        "goal_id": goal,
        "prefix_steps": len(prefix),
        **prefix_metadata,
        **trust,
        "flow_time": float(tau.item()),
        "raw_gradient_norm": gradient_norm,
        "base_clipped_coordinates": int(np.count_nonzero(base != endpoint_np)),
    }
    if not np.isfinite(gradient_norm):
        raise FloatingPointError(f"Nonfinite WM gradient for reset seed {seed}")
    if gradient_norm <= np.finfo(np.float32).tiny:
        return {**row, "status": "zero_gradient"}

    random = rng.standard_normal(gradient.shape).astype(np.float32)
    random /= np.linalg.norm(random)
    guided_action, guided_norm, guided_clipped = perturb(base, gradient / gradient_norm, low, high)
    random_action, random_norm, random_clipped = perturb(base, random, low, high)
    branches = {}
    for name, actions, step_norm, clipped in (
        ("base", base, 0.0, 0),
        ("gradient", guided_action, guided_norm, guided_clipped),
        ("random", random_action, random_norm, random_clipped),
    ):
        replayed = replay_prefix(env, seed, goal, prefix)
        if replayed is None or not all(np.array_equal(x, y) for x, y in zip(initial, replayed, strict=True)):
            raise RuntimeError(f"Paired simulator start differs for branch {name}, reset seed {seed}")
        realized, final_obs, finished, rewards = simulate(env, actions, agent.gamma)
        predicted, predicted_states = model_rollout(agent, observation, torch.from_numpy(actions).unsqueeze(0))
        terminal_obs = encode_observation(torch.from_numpy(final_obs), goal_features)
        terminal_obs = terminal_obs.expand(terminal_actions.shape[0], -1)
        discount = agent.gamma**agent.horizon
        model_tail = discount * tail_value(agent, predicted_states, terminal_actions)
        simulator_tail = 0.0 if finished else discount * tail_value(agent, terminal_obs, terminal_actions)
        branches[name] = {
            "actions": actions.tolist(),
            "realized_perturbation_norm": step_norm,
            "clipped_coordinates": clipped,
            "observed_rewards": rewards,
            "episode_finished": bool(finished),
            "sim_reward_return": realized,
            "wm_reward_return": predicted,
            "sim_hybrid_return": realized + simulator_tail,
            "wm_hybrid_return": predicted + model_tail,
        }
    row.update(status="measured", reference_actions=reference.tolist(), branches=branches)
    row["reward_contrast"] = contrast(branches, "sim_reward_return", "wm_reward_return")
    row["hybrid_contrast"] = contrast(branches, "sim_hybrid_return", "wm_hybrid_return")
    return row


def summarize(rows, key):
    values = [row[key] for row in rows if row["status"] == "measured"]
    ratios = [value["ratio"] for value in values if value["ratio"] is not None]
    return {
        "paired_states": len(values),
        "denominator_supported_states": len(ratios),
        "nonzero_realized_delta_states": sum(value["sim_delta"] != 0 for value in values),
        "positive_realized_delta_states": sum(value["sim_delta"] > 0 for value in values),
        "negative_realized_delta_states": sum(value["sim_delta"] < 0 for value in values),
        "median_sim_to_model_delta_ratio": float(np.median(ratios)) if ratios else None,
        "mean_sim_to_model_delta_ratio": float(np.mean(ratios)) if ratios else None,
    }


def summarize_directional_support(rows, eta):
    agreement = [row["directional_agreement"] for row in rows]
    weights = [row["directional_gate_weight"] for row in rows]
    summary = {
        "eta": eta,
        "agreement_median": float(np.median(agreement)),
        "mean_gate_weight": float(np.mean(weights)),
        "positive_weight_states": sum(weight > 0 for weight in weights),
        "zero_weight_states": sum(weight == 0 for weight in weights),
    }
    if eta is not None:
        for name, retained in (("positive_weight", True), ("zero_weight", False)):
            group = [row for row in rows if (row["directional_gate_weight"] > 0) == retained]
            summary[name] = {
                "states": len(group),
                "reward_contrast_summary": summarize(group, "reward_contrast"),
                "hybrid_contrast_summary": summarize(group, "hybrid_contrast"),
            }
    return summary


def probe(env, agent, reference_policy_factory=None):
    rows = []
    rejected = []
    goal_count = getattr(env, "goal_count", 0)
    for seed in range(FIRST_SEED, FIRST_SEED + STATES * 4):
        goal = len(rows) % goal_count + 1 if goal_count else None
        row = probe_state(env, agent, seed, goal, reference_policy_factory)
        if row["status"] == "terminated_in_prefix":
            rejected.append(row)
            continue
        rows.append(row)
        if len(rows) == STATES:
            break
    if len(rows) != STATES:
        raise RuntimeError(f"Only {len(rows)} valid simulator starts after {STATES * 4} reset seeds")
    prefix_method = "Uniform normalized actions over a seeded 0-96 step prefix, round-robin goals when applicable"
    if reference_policy_factory is not None:
        prefix_method = (
            "Reference-checkpoint policy over a seeded 0-96 step prefix, clipped to action bounds and shortened "
            "to the last nonterminal state if needed, with round-robin goals when applicable"
        )
    result = {
        "protocol": {
            "state_count": STATES,
            "first_reset_seed": FIRST_SEED,
            "prefix_policy": prefix_method,
            "source_state_verification": "Exact observation and MuJoCo integration state equality after the same seeded reset and action prefix",
            "nominal_action_chunk": "CFM endpoint for a seeded uniform action reference, clipped to the action bounds",
            "perturbation": "Unfiltered WM action gradient or matched Gaussian unit direction, then clip each perturbed chunk to action bounds",
            "epsilon": EPSILON,
            "discount": agent.gamma,
            "horizon": agent.horizon,
            "ratio": "(sim gradient branch - sim random branch) / (model gradient branch - model random branch)",
            "min_abs_denominator": MIN_DENOMINATOR,
            "reward_ratio": "Discounted environment rewards vs learned reward predictions over the chunk; sparse zero contrasts are counted",
            "hybrid_ratio": "Adds discounted chunk target Q at the resulting terminal state with identical per-ensemble tail action chunks drawn at the nominal model endpoint; zero simulator tail after an episode ends",
        },
        "reward_contrast_summary": summarize(rows, "reward_contrast"),
        "hybrid_contrast_summary": summarize(rows, "hybrid_contrast"),
        "rejected_prefixes": rejected,
        "samples": rows,
    }
    if getattr(agent, "chunk_wm", False):
        result["protocol"].update(
            nominal_action_chunk="Support-clipped CFM training query for a seeded uniform reference, bounded to the actuator range",
            model_return="Direct model of H-step discounted rewards plus a discounted critic tail",
            tail_action_sampling="Shared latent across ensemble members, with each member's actions fixed at the nominal endpoint",
            directional_gate="Gate weight stratifies support only; every perturbation uses the raw mean member gradient",
            directional_gate_eta=agent.dir_gate_eta,
        )
        result["directional_gate_support_summary"] = summarize_directional_support(rows, agent.dir_gate_eta)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference-checkpoint", type=Path,
                        help="CPU policy checkpoint used to generate shared simulator prefixes.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = argparse.Namespace(**checkpoint["config"])
    if config.algo != "wm_qf3":
        parser.error("Direct world-model agreement requires a WM-QF3 checkpoint.")
    device = torch.device("cpu")
    agent = build_agent(config, checkpoint["obs_dim"], checkpoint["action_dim"], device)
    agent.load_state_dict(checkpoint["agent"])
    agent.eval()
    reference_policy_factory = None
    reference_metadata = {}
    if args.reference_checkpoint is not None:
        reference_bytes = args.reference_checkpoint.read_bytes()
        reference = torch.load(io.BytesIO(reference_bytes), map_location=device, weights_only=True)
        reference_config = argparse.Namespace(**reference["config"])
        if (reference_config.task != config.task or reference["obs_dim"] != checkpoint["obs_dim"]
                or reference["action_dim"] != checkpoint["action_dim"]):
            parser.error("Reference and WM checkpoints must use the same task and observation/action dimensions.")
        reference_agent = build_agent(reference_config, reference["obs_dim"], reference["action_dim"], device)
        reference_agent.load_state_dict(reference["agent"])
        reference_agent.eval()

        def reference_policy_factory(seed):
            return Policy(reference_agent, device, seed)

        reference_metadata = {
            "reference_checkpoint": str(args.reference_checkpoint),
            "reference_checkpoint_sha256": hashlib.sha256(reference_bytes).hexdigest(),
            "reference_goal_features": getattr(reference_agent, "goal_features", "full"),
        }
    env = make_eval_env(config.task)
    try:
        result = probe(env, agent, reference_policy_factory)
        result.update(task=config.task, checkpoint=str(args.checkpoint), probe_git_hash=git_hash(),
                      checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                      goal_features=getattr(agent, "goal_features", "full"),
                      **reference_metadata)
        write_json(args.output, result)
        print(json.dumps({key: value for key, value in result.items() if key.endswith("summary")}, allow_nan=False))
    finally:
        env.close()


if __name__ == "__main__":
    main()
