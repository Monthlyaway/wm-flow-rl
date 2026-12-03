"""Compare world-model and random directions on paired, CPU simulator rollouts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from envs import make_eval_env
from train import build_agent, git_hash, write_json


STATES = 32
EPSILON = 0.05
MIN_DENOMINATOR = 1e-8
FIRST_SEED = 4_000_000_000  # Training draws reset seeds below 2**31.
MAX_PREFIX_STEPS = 96


def integration_state(env):
    import mujoco

    model, data = env.unwrapped.model, env.unwrapped.data
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model, spec), dtype=np.float64)
    mujoco.mj_getState(model, data, state, spec)
    return state


def replay_prefix(env, seed, goal, actions):
    observation, _ = env.reset(seed=seed, options={"task_id": goal} if goal is not None else None)
    for action in actions:
        observation, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            return None
    return observation.copy(), integration_state(env)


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


def probe_state(env, agent, seed, goal):
    low, high = env.action_space.low, env.action_space.high
    rng = np.random.default_rng(seed)
    prefix_steps = int(rng.integers(MAX_PREFIX_STEPS + 1))
    prefix = rng.uniform(low, high, (prefix_steps, agent.action_dim)).astype(np.float32)
    initial = replay_prefix(env, seed, goal, prefix)
    if initial is None:
        return {"status": "terminated_in_prefix", "reset_seed": seed, "goal_id": goal, "prefix_steps": prefix_steps}

    observation = torch.from_numpy(initial[0]).unsqueeze(0)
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
        terminal_actions = agent.sample_chunk(terminal_states, generator=torch.Generator().manual_seed(tail_seed))

    gradient = agent._return_gradient(observation, base_tensor, torch.Generator().manual_seed(tail_seed))[0].numpy()
    gradient_norm = float(np.linalg.norm(gradient))
    row = {
        "reset_seed": seed,
        "goal_id": goal,
        "prefix_steps": prefix_steps,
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
        terminal_obs = torch.from_numpy(final_obs).expand(terminal_actions.shape[0], -1)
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


def probe(env, agent):
    rows = []
    rejected = []
    goal_count = getattr(env, "goal_count", 0)
    for seed in range(FIRST_SEED, FIRST_SEED + STATES * 4):
        goal = len(rows) % goal_count + 1 if goal_count else None
        row = probe_state(env, agent, seed, goal)
        if row["status"] == "terminated_in_prefix":
            rejected.append(row)
            continue
        rows.append(row)
        if len(rows) == STATES:
            break
    if len(rows) != STATES:
        raise RuntimeError(f"Only {len(rows)} valid simulator starts after {STATES * 4} reset seeds")
    return {
        "protocol": {
            "state_count": STATES,
            "first_reset_seed": FIRST_SEED,
            "prefix_policy": "Uniform normalized actions over a seeded 0-96 step prefix, round-robin goals when applicable",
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = argparse.Namespace(**checkpoint["config"])
    if config.algo != "wm_qf3":
        parser.error("Direct world-model agreement requires a WM-QF3 checkpoint.")
    agent = build_agent(config, checkpoint["obs_dim"], checkpoint["action_dim"], torch.device("cpu"))
    agent.load_state_dict(checkpoint["agent"])
    agent.eval()
    env = make_eval_env(config.task)
    try:
        result = probe(env, agent)
        result.update(task=config.task, checkpoint=str(args.checkpoint), probe_git_hash=git_hash(),
                      checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest())
        write_json(args.output, result)
        print(json.dumps({key: value for key, value in result.items() if key.endswith("summary")}, allow_nan=False))
    finally:
        env.close()


if __name__ == "__main__":
    main()
