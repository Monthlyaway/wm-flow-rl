"""Frozen 50-episode benchmark and checkpoint evaluation."""

import argparse
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
import json
import sys
from time import perf_counter

import numpy as np

from envs import TASKS, make_eval_env


EVAL_SEEDS = tuple(range(10_000, 10_050))
EVAL_BATCH_SIZE = 10


@dataclass
class Episode:
    seed: int
    observation: np.ndarray
    total_return: float = 0.0
    success: bool | None = None
    steps: int = 0
    done: bool = False

    def advance(self, env, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != env.action_space.shape or not np.isfinite(action).all():
            raise ValueError(f"Invalid evaluation action for seed {self.seed}: {action!r}")
        action = np.clip(action, env.action_space.low, env.action_space.high)
        self.observation, reward, terminated, truncated, info = env.step(action)
        if not np.isfinite(reward):
            raise ValueError(f"Nonfinite evaluation reward for seed {self.seed}: {reward!r}")
        self.total_return += float(reward)
        self.steps += 1
        self.done = terminated or truncated
        if "success" in info:
            self.success = bool(self.success or info["success"])


def evaluate(env, policy, device="cpu", *, batch_policy=None, env_factory=None):
    """Evaluate single-action or batched inference on the same fixed episode set."""
    if batch_policy is not None and env_factory is None:
        raise ValueError("Batched evaluation requires an environment factory.")
    torch = sys.modules.get("torch")
    cuda = str(device).split(":")[0] == "cuda"
    cuda_devices = []
    if cuda:
        import torch

        cuda_index = torch.device(device).index
        cuda_devices = [torch.cuda.current_device() if cuda_index is None else cuda_index]
        torch.cuda.synchronize(device)

    episodes = []
    goal_count = getattr(env, "goal_count", 0)
    batch_size = EVAL_BATCH_SIZE if batch_policy is not None else 1
    rng_context = nullcontext() if torch is None else torch.random.fork_rng(devices=cuda_devices)
    start = perf_counter()
    with rng_context, ExitStack() as stack:
        envs = [env]
        for _ in range(batch_size - 1):
            replica = env_factory()
            stack.callback(replica.close)
            envs.append(replica)

        for offset in range(0, len(EVAL_SEEDS), batch_size):
            group_seeds = EVAL_SEEDS[offset : offset + batch_size]
            if torch is not None:
                torch.random.default_generator.manual_seed(group_seeds[0])
            if cuda:
                torch.cuda.default_generators[cuda_devices[0]].manual_seed(group_seeds[0])
            group = []
            for index, (replica, seed) in enumerate(zip(envs, group_seeds, strict=True)):
                task_id = (offset + index) % goal_count + 1 if goal_count else None
                options = {"task_id": task_id} if task_id is not None else None
                observation, _ = replica.reset(seed=seed, options=options)
                group.append(Episode(seed, observation))
            while not all(episode.done for episode in group):
                if batch_policy is None:
                    actions = [policy(group[0].observation)]
                else:
                    # Fixed slots keep later random draws independent of early terminations.
                    actions = batch_policy(np.stack([episode.observation for episode in group]))
                for episode, replica, action in zip(group, envs, actions, strict=True):
                    if not episode.done:
                        episode.advance(replica, action)
            episodes.extend(group)

    returns = [episode.total_return for episode in episodes]
    successes = [episode.success for episode in episodes if episode.success is not None]
    if successes and len(successes) != len(EVAL_SEEDS):
        raise RuntimeError("The benchmark supplied success information for only part of evaluation.")
    if cuda:
        torch.cuda.synchronize(device)
    return {
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "success_rate": float(np.mean(successes)) if successes else None,
        "eval_wall_time_s": perf_counter() - start,
        "peak_vram_gb": torch.cuda.max_memory_allocated(device) / 1e9 if cuda else None,
        "eval_episodes": len(EVAL_SEEDS),
        "eval_env_steps": sum(episode.steps for episode in episodes),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--checkpoint", help="Path to a checkpoint. Omit for a random-policy smoke test.")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    eval_env = make_eval_env(args.task)
    try:
        if args.checkpoint:
            from train import load_policy

            policy = load_policy(args.checkpoint, device=args.device)
        else:
            rng = np.random.default_rng(EVAL_SEEDS[0])

            def policy(_observation):
                return rng.uniform(-1.0, 1.0, size=eval_env.action_space.shape)

        metrics = evaluate(
            eval_env,
            policy,
            device=args.device,
            batch_policy=getattr(policy, "batch_policy", None),
            env_factory=lambda: make_eval_env(args.task),
        )
        print(json.dumps({"task": args.task, "checkpoint": args.checkpoint, **metrics}, allow_nan=False))
    finally:
        eval_env.close()


if __name__ == "__main__":
    main()
