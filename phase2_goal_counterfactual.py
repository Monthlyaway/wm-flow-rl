"""Measure Cube CFM action sensitivity to goal fields outside the cube XYZ."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from envs import make_eval_env
from eval import EVAL_BATCH_SIZE, EVAL_SEEDS
from offline_data import TASK, make_offline_batches
from train import Policy, build_agent


# Cube's state observation uses six arm positions, six velocities, end-effector
# XYZ, yaw cosine/sine, gripper opening/contact, then normalized cube XYZ.
GOAL_XYZ = slice(19, 22)
EFFECTOR_XYZ = slice(12, 15)
CONTACT = 18
XYZ_SCALE = 10.0


def replay_goals(sampler, size, horizon, seed):
    _, goal_indices, _ = sampler._relabeled_indices(size, horizon, np.random.default_rng(seed))
    return sampler.observations[goal_indices]


def rollout_observations(agent, policy_seed, steps, stride):
    policy = Policy(agent, torch.device("cpu"), policy_seed)
    records = []
    with ExitStack() as stack:
        envs = []
        for _ in range(EVAL_BATCH_SIZE):
            env = make_eval_env(TASK)
            stack.callback(env.close)
            envs.append(env)
        for offset in range(0, len(EVAL_SEEDS), EVAL_BATCH_SIZE):
            seeds = EVAL_SEEDS[offset : offset + EVAL_BATCH_SIZE]
            observations = []
            for index, (env, seed) in enumerate(zip(envs, seeds, strict=True)):
                goal = (offset + index) % env.goal_count + 1
                obs, _ = env.reset(seed=seed, options={"task_id": goal})
                observations.append(obs)
            observations = np.stack(observations)
            alive = np.ones(len(seeds), dtype=bool)
            for step in range(steps + 1):
                if step % stride == 0 or step == steps:
                    records.extend(observations[alive].copy())
                if step == steps or not alive.any():
                    break
                actions = policy.batch_policy(observations)
                for index in np.flatnonzero(alive):
                    obs, _, terminated, truncated, _ = envs[index].step(actions[index])
                    observations[index] = obs
                    alive[index] = not (terminated or truncated)
    return np.stack(records)


def match_goal_nuisance(observations, goal_bank):
    state_dim = goal_bank.shape[1]
    original_goals = observations[:, state_dim:]
    bank_xyz = goal_bank[:, GOAL_XYZ]
    matches, distances = [], []
    for offset in range(0, len(original_goals), 64):
        requested = original_goals[offset : offset + 64, GOAL_XYZ]
        delta = requested[:, None] - bank_xyz[None]
        distance_squared = np.einsum("nki,nki->nk", delta, delta)
        neighbors = distance_squared.argmin(axis=1)
        matches.append(goal_bank[neighbors])
        distances.append(np.sqrt(distance_squared[np.arange(len(requested)), neighbors]) / XYZ_SCALE)
    replaced_goals = np.concatenate(matches)
    replaced_goals[:, GOAL_XYZ] = original_goals[:, GOAL_XYZ]
    paired = np.concatenate((observations[:, :state_dim], replaced_goals), axis=1)
    return paired, np.concatenate(distances)


@torch.inference_mode()
def first_actions(agent, observations, noise):
    states = torch.from_numpy(np.ascontiguousarray(observations))
    actions = []
    for states_minibatch, noise_minibatch in zip(states.split(256), noise.split(256), strict=True):
        chunk = agent.flow.integrate(states_minibatch, noise_minibatch, agent.flow_steps)
        actions.append(chunk[:, :agent.action_dim])
    return torch.cat(actions).numpy()


def describe(values):
    return {"mean": float(values.mean()), "p50": float(np.median(values)),
            "p95": float(np.quantile(values, 0.95))}


def compare(agent, observations, banks, seed, target_actions=None):
    rng = torch.Generator().manual_seed(seed)
    noise = torch.randn((len(observations), agent.flow.action_dim), generator=rng)
    original = first_actions(agent, observations, noise)
    cases = {}
    for name, bank in banks.items():
        changed_observations, distances = match_goal_nuisance(observations, bank)
        changed = first_actions(agent, changed_observations, noise)
        original_goal = observations[:, bank.shape[1]:]
        changed_goal = changed_observations[:, bank.shape[1]:]
        gripper_delta = changed[:, -1] - original[:, -1]
        case = {
            "first_action_l2_change": describe(np.linalg.norm(changed - original, axis=1)),
            "gripper_sign_flip_rate": float((np.signbit(changed[:, -1]) != np.signbit(original[:, -1])).mean()),
            "gripper_abs_change": describe(np.abs(gripper_delta)),
            "nearest_cube_xyz_distance_m": describe(distances),
            "goal_effector_xyz_gap_m": describe(
                np.linalg.norm(changed_goal[:, EFFECTOR_XYZ] - original_goal[:, EFFECTOR_XYZ], axis=1) / XYZ_SCALE
            ),
            "original_goal_effector_to_cube_m": describe(
                np.linalg.norm(original_goal[:, EFFECTOR_XYZ] - original_goal[:, GOAL_XYZ], axis=1) / XYZ_SCALE
            ),
            "changed_goal_effector_to_cube_m": describe(
                np.linalg.norm(changed_goal[:, EFFECTOR_XYZ] - changed_goal[:, GOAL_XYZ], axis=1) / XYZ_SCALE
            ),
            "original_goal_contact_rate": float((original_goal[:, CONTACT] > 0).mean()),
            "changed_goal_contact_rate": float((changed_goal[:, CONTACT] > 0).mean()),
        }
        if target_actions is not None:
            original_error = np.linalg.norm(original - target_actions, axis=1)
            changed_error = np.linalg.norm(changed - target_actions, axis=1)
            case.update(
                original_first_action_l2_error=describe(original_error),
                changed_first_action_l2_error=describe(changed_error),
                first_action_l2_error_delta=describe(changed_error - original_error),
                original_gripper_sign_error_rate=float(
                    (np.signbit(original[:, -1]) != np.signbit(target_actions[:, -1])).mean()
                ),
                changed_gripper_sign_error_rate=float(
                    (np.signbit(changed[:, -1]) != np.signbit(target_actions[:, -1])).mean()
                ),
            )
        cases[name] = case
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, default=Path(".raw/data"))
    parser.add_argument("--bank-size", type=int, default=8192)
    parser.add_argument("--holdout-count", type=int, default=1024)
    parser.add_argument("--rollout-steps", type=int, default=24)
    parser.add_argument("--rollout-stride", type=int, default=12)
    parser.add_argument("--seed", type=int, default=2149)
    args = parser.parse_args()
    if min(args.bank_size, args.holdout_count, args.rollout_stride) <= 0 or args.rollout_steps < 0:
        parser.error("Positive bank, holdout and stride sizes and nonnegative rollout steps required.")

    torch.set_num_threads(1)
    device = torch.device("cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    config = argparse.Namespace(**checkpoint["config"])
    if (config.task, config.algo, config.horizon, checkpoint["obs_dim"], checkpoint["action_dim"]) != (
        TASK, "cfm_bc", 4, 56, 5
    ):
        parser.error("Expected a Cube H=4 CFM-only checkpoint using 28-dimensional state and goal vectors.")
    agent = build_agent(config, checkpoint["obs_dim"], checkpoint["action_dim"], device)
    agent.load_state_dict(checkpoint["agent"])
    agent.eval()
    train, validation, unused_env = make_offline_batches(
        TASK, device, args.seed, args.dataset_dir, discount=config.gamma
    )
    unused_env.close()
    train_bank = replay_goals(train, args.bank_size, config.horizon, args.seed + 1)
    validation_bank = replay_goals(validation, args.bank_size, config.horizon, args.seed + 2)
    heldout = validation.sample(args.holdout_count, config.horizon)
    rollout = rollout_observations(agent, config.eval_policy_seed, args.rollout_steps, args.rollout_stride)
    original_eval_goals = np.unique(rollout[:, 28:], axis=0)
    result = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "protocol": {
            "seed": args.seed,
            "rollout_steps": args.rollout_steps,
            "rollout_stride": args.rollout_stride,
            "rollout_count": len(rollout),
            "rollout_seed_count": len(EVAL_SEEDS),
            "holdout_count": args.holdout_count,
            "replay_goal_bank_size_per_split": args.bank_size,
            "eval_goal_bank_size": len(original_eval_goals),
            "pairing": "Same current observation, cube XYZ, and Gaussian noise, with other goal coordinates borrowed from the nearest available cube XYZ. Validation replay action labels are unchanged.",
        },
        "rollout_eval_goals_swapped_to_replay_nuisance": compare(
            agent, rollout, {"train_goal_bank": train_bank, "validation_goal_bank": validation_bank}, args.seed + 3
        ),
        "heldout_validation_goals_swapped": compare(
            agent, heldout["chunk_obs"].numpy(), {"train_goal_bank": train_bank, "eval_goal_bank": original_eval_goals},
            args.seed + 4, target_actions=heldout["chunk_actions"][:, 0].numpy(),
        ),
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
