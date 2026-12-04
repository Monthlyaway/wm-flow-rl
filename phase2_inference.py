"""Measure CFM inference settings with the frozen benchmark evaluator."""

import argparse
from dataclasses import dataclass
import hashlib
import io
from itertools import count
import json
from pathlib import Path
from time import perf_counter
import traceback

import gymnasium as gym
import numpy as np

from envs import make_eval_env
from eval import EVAL_BATCH_SIZE, EVAL_SEEDS, evaluate


ODE_STEPS = (1, 4, 10, 20)
EXECUTIONS = ("replan", "open-loop")


@dataclass
class Slot:
    seed: int
    step: int = 0
    chunk: np.ndarray | None = None


class ChunkExecution:
    def __init__(self, integrate, horizon, action_dim, ode_steps, execution, noise_seed):
        self.integrate = integrate
        self.horizon = horizon
        self.action_dim = action_dim
        self.ode_steps = ode_steps
        self.actions_per_plan = 1 if execution == "replan" else horizon
        self.noise_seed = noise_seed
        self.slots = [None] * EVAL_BATCH_SIZE
        self.planned_chunks = 0
        self.planning_batch_calls = 0
        self.integration_wall_time_s = 0.0

    def reset(self, index, seed):
        self.slots[index] = Slot(seed)

    def advance(self, index, ended):
        if ended:
            self.slots[index] = None
        else:
            self.slots[index].step += 1

    def __call__(self, observations):
        active = [index for index, slot in enumerate(self.slots) if slot is not None]
        to_plan = [index for index in active if self.slots[index].step % self.actions_per_plan == 0]
        if to_plan:
            chunk_dim = self.horizon * self.action_dim
            latents = []
            for index in to_plan:
                slot = self.slots[index]
                rng = np.random.default_rng([self.noise_seed, slot.seed, slot.step])
                latents.append(rng.standard_normal(chunk_dim, dtype=np.float32))
            started = perf_counter()
            flat = np.asarray(self.integrate(observations[to_plan], np.stack(latents), self.ode_steps))
            self.integration_wall_time_s += perf_counter() - started
            expected = (len(to_plan), chunk_dim)
            if flat.shape != expected or not np.isfinite(flat).all():
                raise ValueError(f"Invalid flow action chunks. Expected finite values with shape {expected}, got {flat.shape}.")
            for index, chunk in zip(to_plan, flat.reshape(-1, self.horizon, self.action_dim), strict=True):
                self.slots[index].chunk = chunk
            self.planned_chunks += len(to_plan)
            self.planning_batch_calls += 1

        actions = np.zeros((len(self.slots), self.action_dim), dtype=np.float32)
        for index in active:
            slot = self.slots[index]
            actions[index] = slot.chunk[slot.step % self.actions_per_plan]
        return actions


class EvaluationSlot(gym.Wrapper):
    """Notify the planner of episode boundaries without changing environment behavior."""

    def __init__(self, env, planner, index):
        super().__init__(env)
        self.goal_count = getattr(env, "goal_count", 0)
        self.planner = planner
        self.index = index

    def reset(self, *, seed=None, options=None):
        result = self.env.reset(seed=seed, options=options)
        self.planner.reset(self.index, seed)
        return result

    def step(self, action):
        result = self.env.step(action)
        self.planner.advance(self.index, result[2] or result[3])
        return result


def measure(env_factory, integrate, *, horizon, action_dim, ode_steps, execution, noise_seed, device="cpu"):
    planner = ChunkExecution(integrate, horizon, action_dim, ode_steps, execution, noise_seed)
    indices = count()

    def make_slot():
        return EvaluationSlot(env_factory(), planner, next(indices))

    env = make_slot()
    try:
        metrics = evaluate(env, None, device=device, batch_policy=planner, env_factory=make_slot)
    finally:
        env.close()
    return {
        "ode_steps": ode_steps,
        "execution": execution,
        **metrics,
        "planned_chunks": planner.planned_chunks,
        "planning_batch_calls": planner.planning_batch_calls,
        "integrator_velocity_evaluations": planner.planned_chunks * ode_steps,
        "integration_wall_time_s": planner.integration_wall_time_s,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--ode-steps", nargs="+", choices=ODE_STEPS, type=int, default=ODE_STEPS)
    parser.add_argument("--execution", nargs="+", choices=EXECUTIONS, default=EXECUTIONS)
    args = parser.parse_args()

    import torch

    from goal_features import encode_observation, validate_goal_features
    from models.flow_policy import FlowPolicy
    from train import git_hash, write_json

    torch.set_num_threads(1)
    device = torch.device(args.device)
    checkpoint_bytes = args.checkpoint.read_bytes()
    checkpoint = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    horizon = config["horizon"]
    if horizon != 4:
        parser.error(f"This probe requires an H=4 CFM checkpoint; got H={horizon}.")
    goal_features = config.get("goal_features", "full")
    validate_goal_features(goal_features, config["task"], checkpoint["obs_dim"])
    action_dim = checkpoint["action_dim"]
    flow = FlowPolicy(checkpoint["obs_dim"], horizon * action_dim, config["hidden_dim"])
    prefix = "flow."
    flow.load_state_dict({key[len(prefix):]: value for key, value in checkpoint["agent"].items()
                          if key.startswith(prefix)})
    flow.to(device).eval()
    noise_seed = config["eval_policy_seed"]

    @torch.inference_mode()
    def integrate(observations, latents, ode_steps):
        obs_tensor = torch.as_tensor(observations, dtype=torch.float32, device=device)
        noise_tensor = torch.as_tensor(latents, dtype=torch.float32, device=device)
        encoded = encode_observation(obs_tensor, goal_features)
        return flow.integrate(encoded, noise_tensor, ode_steps).cpu().numpy()

    def make_env():
        return make_eval_env(config["task"])

    result = {
        "status": "Running",
        "task": config["task"],
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": hashlib.sha256(checkpoint_bytes).hexdigest(),
        "probe_git_hash": git_hash(),
        "checkpoint_algorithm": config["algo"],
        "goal_features": goal_features,
        "inference_head": "behavioral CFM teacher" if config["algo"] == "fql" else "CFM policy",
        "horizon": horizon,
        "device": str(device),
        "fixed_eval_seeds": list(EVAL_SEEDS),
        "noise_seed": noise_seed,
        "noise_protocol": "Standard-normal NumPy float32 latent keyed by policy seed, episode seed, and environment step",
        "results": [],
    }
    for execution in args.execution:
        for ode_steps in args.ode_steps:
            try:
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                metrics = measure(make_env, integrate, horizon=horizon, action_dim=action_dim,
                                  ode_steps=ode_steps, execution=execution, noise_seed=noise_seed, device=device)
            except Exception:
                result.update(status="Error", failure={"execution": execution, "ode_steps": ode_steps,
                                                       "traceback": traceback.format_exc()})
                write_json(args.output, result)
                raise
            result["results"].append(metrics)
            write_json(args.output, result)
            print(json.dumps(metrics, allow_nan=False), flush=True)
    result["status"] = "OK"
    write_json(args.output, result)


if __name__ == "__main__":
    main()
