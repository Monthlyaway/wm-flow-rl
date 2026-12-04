import argparse
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from envs import make_benchmark, make_eval_env
from eval import evaluate
from fast_update import make_update
from goal_features import MODES, encode_batch, encode_observation, validate_goal_features
from replay import Replay


def git_hash():
    return subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], text=True,
        cwd=Path(__file__).resolve().parent,
    ).strip()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, path)


def emit(kind, **data):
    print(json.dumps({"type": kind, **data}, allow_nan=False), flush=True)


def build_agent(config, obs_dim, action_dim, device):
    goal_features = getattr(config, "goal_features", "full")
    validate_goal_features(goal_features, getattr(config, "task", None), obs_dim)
    module = importlib.import_module("algos." + config.algo)
    agent = module.Agent(obs_dim, action_dim, config, device)
    agent.goal_features = goal_features
    return agent


class Policy:
    def __init__(self, agent, device, seed):
        self.agent = agent
        self.device = device
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.goal_features = getattr(agent, "goal_features", "full")

    @torch.inference_mode()
    def batch_policy(self, obs):
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        features = encode_observation(obs_tensor, self.goal_features)
        return self.agent.act(features, generator=self.generator).cpu().numpy()

    def __call__(self, obs):
        return self.batch_policy(obs[None])[0]


def load_policy(checkpoint_path, device="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = argparse.Namespace(**checkpoint["config"])
    agent = build_agent(config, checkpoint["obs_dim"], checkpoint["action_dim"], device)
    agent.load_state_dict(checkpoint["agent"])
    agent.eval()
    return Policy(agent, device, config.eval_policy_seed)


def scalars(values):
    result = {key: float(val.detach().cpu()) if isinstance(val, torch.Tensor) else val
              for key, val in values.items()}
    for key, val in result.items():
        if isinstance(val, float) and not math.isfinite(val):
            raise FloatingPointError(f"non-finite {key}: {val}")
    return result


def train(config):
    started = time.monotonic()
    device = torch.device(config.device)
    torch.manual_seed(config.seed)
    torch.set_num_threads(config.cpu_threads)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    train_env, offline_data, eval_env = make_benchmark(config.task)
    try:
        if offline_data is not None:
            raise ValueError("This training entry uses the pure online protocol")
        run_loop(config, device, train_env, eval_env, started)
    finally:
        train_env.close()
        eval_env.close()


def run_loop(config, device, train_env, eval_env, started):
    obs_dim = train_env.observation_space.shape[0]
    action_dim = train_env.action_space.shape[0]
    config.goal_dim = int(getattr(train_env, "goal_dim", 0))
    agent = build_agent(config, obs_dim, action_dim, device)
    update_agent = make_update(agent, "graph" if config.fast_update else "eager")
    behavior = Policy(agent, device, config.seed + 100_000)
    rng = np.random.default_rng(config.seed)
    replay_rng = np.random.default_rng(config.seed + 200_000)
    diag_rng = np.random.default_rng(config.seed + 300_000)
    env_rng = np.random.default_rng(config.seed + 400_000)
    replay = Replay(config.replay_capacity, obs_dim, action_dim)
    heldout = Replay(config.replay_capacity // 5, obs_dim, action_dim)

    def reset_env():
        return train_env.reset(seed=int(env_rng.integers(2**31)))[0]

    obs = reset_env()
    episode_id, updates = 0, 0
    diag_due = False
    train_returns, train_success, evaluations, diagnostics = [], [], [], []
    episode_return = 0.0
    episode_success = False
    first_reward_step = None
    source_hash = git_hash()
    config_dict = {key: str(value) if isinstance(value, Path) else value
                   for key, value in vars(config).items()}
    emit("start", git_hash=source_hash, config=config_dict,
         obs_dim=obs_dim, action_dim=action_dim)

    def record_diagnostics(step):
        batch = heldout.sample(64, config.horizon, diag_rng, device)
        if batch is None:
            return False
        record = scalars(agent.diagnostics(encode_batch(batch, agent.goal_features)))
        record.update(step=step, updates=updates)
        diagnostics.append(record)
        emit("diagnostics", **record)
        return True

    for step in range(1, config.total_steps + 1):
        if step <= config.warmup or rng.random() < config.random_action_prob:
            action = rng.uniform(-1.0, 1.0, size=action_dim).astype(np.float32)
        else:
            action = behavior(obs)
        if not np.isfinite(action).all():
            raise FloatingPointError(f"non-finite action at environment step {step}: {action}")
        next_obs, reward, terminal, truncated, info = train_env.step(action)
        if not np.isfinite(next_obs).all() or not np.isfinite(reward):
            raise FloatingPointError(f"non-finite transition at environment step {step}: reward={reward}")
        if reward > 0 and first_reward_step is None:
            first_reward_step = step
        # Hold out whole episodes, identically across methods.
        destination = heldout if episode_id % 10 == 0 else replay
        destination.add(obs, next_obs, action, reward, terminal, truncated, episode_id)
        episode_return += float(reward)
        episode_success = episode_success or bool(info.get("success", False))
        obs = next_obs
        if terminal or truncated:
            train_returns.append(episode_return)
            train_success.append(episode_success)
            episode_id += 1
            episode_return = 0.0
            episode_success = False
            obs = reset_env()

        if step > config.warmup:
            batch = replay.sample(config.batch_size, config.horizon, replay_rng, device)
            if batch is not None:
                updates += 1
                losses = update_agent(encode_batch(batch, agent.goal_features))
                if config.algo == "wm_qf3":
                    diag_due |= updates % config.diagnostic_every == 0
                    if diag_due and record_diagnostics(step):
                        diag_due = False
                if updates == 1 or updates % config.progress_every == 0:
                    emit("train", step=step, updates=updates, episodes=episode_id,
                         completed_episode_successes=sum(train_success),
                         recent_train_return=float(np.mean(train_returns[-20:]))
                         if train_returns else None,
                         first_positive_reward_step=first_reward_step, **scalars(losses))
        if step % config.eval_every == 0 or step == config.total_steps:
            agent.eval()
            policy = Policy(agent, device, config.eval_policy_seed)
            record = evaluate(eval_env, policy, device=device,
                              batch_policy=policy.batch_policy,
                              env_factory=lambda: make_eval_env(config.task))
            agent.train()
            record.update(step=step, updates=updates)
            evaluations.append(record)
            emit("eval", **record)

    if config.algo == "wm_qf3" and config.diagnostics_at_end:
        if not record_diagnostics(config.total_steps):
            raise RuntimeError("Final held-out diagnostic could not sample a complete episode chunk")
    if config.checkpoint:
        config.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": config_dict, "agent": agent.state_dict(),
                    "obs_dim": obs_dim, "action_dim": action_dim}, config.checkpoint)
    peak = torch.cuda.max_memory_allocated(device) / 10**9 if device.type == "cuda" else 0
    result = {
        "status": "OK", "git_hash": source_hash,
        "config": config_dict, "evaluations": evaluations, "diagnostics": diagnostics,
        "final": evaluations[-1], "best_return": max(x["mean_return"] for x in evaluations),
        "wall_time_s": time.monotonic() - started, "peak_vram_gb": peak,
        "updates": updates, "completed_training_episodes": episode_id,
        "completed_episode_successes": sum(train_success),
        "first_positive_reward_step": first_reward_step,
    }
    write_json(config.result, result)
    emit("done", git_hash=source_hash, result=str(config.result), wall_time_s=result["wall_time_s"])


def argument_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--algo", choices=("fql", "qf3", "cfm_bc", "qf3_clipped", "wm_qf3"), required=True)
    parser.add_argument("--task", default="cube-single-play-v0")
    parser.add_argument("--goal-features", choices=MODES, default="full")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--total-steps", type=int, default=20_000)
    parser.add_argument("--warmup", type=int, default=2_000)
    parser.add_argument("--eval-every", type=int, default=10_000)
    parser.add_argument("--diagnostic-every", type=int, default=5_000)
    parser.add_argument("--diagnostics-at-end", action="store_true")
    parser.add_argument("--progress-every", type=int, default=1_000)
    parser.add_argument("--eval-policy-seed", type=int, default=600_000)
    parser.add_argument("--replay-capacity", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--target-tau", type=float, default=0.005)
    parser.add_argument("--flow-steps", type=int, default=10)
    parser.add_argument("--random-action-prob", type=float, default=0.1)
    parser.add_argument("--prox-delta", type=float)
    parser.add_argument("--lambda-q", type=float, default=1.0)
    parser.add_argument("--qf3-alpha", type=float, default=1.0)
    parser.add_argument("--qf3-lambda-cfm", type=float, default=0.5)
    parser.add_argument("--fql-alpha", type=float, default=10.0)
    parser.add_argument("--lambda-wm", type=float, default=1.0)
    parser.add_argument("--wm-warmup", type=int, default=0)
    parser.add_argument("--chunk-wm", action="store_true")
    parser.add_argument("--dir-gate-eta", type=float, help="Ensemble consensus threshold, default 0.65 for hybrid.")
    parser.add_argument("--hybrid-qf3-fallback", action="store_true")
    parser.add_argument("--wm-arch", choices=("mlp", "resln"), default="mlp")
    parser.add_argument("--wm-grad-norm", choices=("none", "rms"), default="none")
    parser.add_argument("--wm-grad-rms-target", type=float)
    parser.add_argument("--cap", type=float)
    parser.add_argument("--tau-min", type=float, default=0.0)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--fast-update", action="store_true", help="Use verified fixed-shape CUDA Graph updates.")
    return parser


def validate_args(parser, config, *, online):
    try:
        validate_goal_features(getattr(config, "goal_features", "full"), config.task)
    except ValueError as error:
        parser.error(str(error))
    positive = (config.total_steps, config.eval_every, config.diagnostic_every, config.progress_every,
                config.batch_size, config.horizon, config.replay_capacity, config.cpu_threads)
    if min(positive) <= 0 or config.warmup < 0 or config.wm_warmup < 0:
        parser.error("Positive schedules and nonnegative warmups are required")
    if online and config.total_steps <= config.warmup:
        parser.error("Online total-steps must exceed the random-action warmup")
    if not 0 <= config.random_action_prob <= 1 or not 0 <= config.tau_min <= 1:
        parser.error("Gate and exploration probabilities must be within [0, 1]")
    if config.algo == "wm_qf3" and config.horizon < 2:
        parser.error("WM-QF3 requires a multi-step action chunk")
    if config.chunk_wm and config.algo != "wm_qf3":
        parser.error("The direct chunk model is available only in WM-QF3")
    if config.wm_arch == "resln" and (online or not config.chunk_wm):
        parser.error("--wm-arch resln requires an offline direct chunk world model")
    if config.hybrid_qf3_fallback:
        if not config.chunk_wm or config.goal_features != "full":
            parser.error("--hybrid-qf3-fallback requires a direct chunk world model and full goal features")
        if (config.lambda_wm != 1.0 or config.prox_delta is not None or config.cap is not None
                or config.tau_min != 0 or config.wm_grad_norm != "none"):
            parser.error("Hybrid guidance uses unit value weight and its own RMS matching and consensus weights")
        if config.dir_gate_eta is None:
            config.dir_gate_eta = 0.65
    if config.dir_gate_eta is not None and (not config.chunk_wm or not -1 <= config.dir_gate_eta < 1):
        parser.error("The directional gate requires a direct chunk model and −1 <= eta < 1")
    if config.wm_grad_norm == "rms":
        target = config.wm_grad_rms_target
        if not config.chunk_wm or target is None or not math.isfinite(target) or target <= 0:
            parser.error("WM gradient RMS requires --chunk-wm and a finite positive --wm-grad-rms-target")
    elif config.wm_grad_rms_target is not None:
        parser.error("--wm-grad-rms-target requires --wm-grad-norm rms")
    if config.replay_capacity // 5 < config.horizon:
        parser.error("Replay and holdout capacity must accommodate a full action chunk")
    return config


if __name__ == "__main__":
    parser = argument_parser("Pure online flow-policy training")
    train(validate_args(parser, parser.parse_args(), online=True))
