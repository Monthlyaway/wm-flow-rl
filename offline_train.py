"""Train from a fixed OGBench dataset and evaluate without fine-tuning."""

import os
from pathlib import Path
import time

import numpy as np
import torch

from envs import make_eval_env
from eval import evaluate
from fast_update import make_update
from goal_features import encode_batch
from offline_data import make_offline_batches
from train import (
    Policy, argument_parser, build_agent, emit, git_hash, scalars, validate_args, write_json,
)


def train(config):
    started = time.monotonic()
    device = torch.device(config.device)
    torch.manual_seed(config.seed)
    torch.set_num_threads(config.cpu_threads)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    config.regime = "offline"
    source_hash = git_hash()
    emit("loading", task=config.task, git_hash=source_hash, dataset_dir=str(config.dataset_dir))
    training, validation, eval_env = make_offline_batches(
        config.task, device, config.seed, config.dataset_dir, discount=config.gamma,
        chunk_hit_fraction=config.chunk_hit_fraction,
    )
    try:
        train_from_dataset(config, device, training, validation, eval_env, source_hash, started)
    finally:
        eval_env.close()


def train_from_dataset(config, device, training, validation, eval_env, source_hash, started):
    obs_dim = eval_env.observation_space.shape[0]
    action_dim = eval_env.action_space.shape[0]
    config.goal_dim = eval_env.goal_dim
    agent = build_agent(config, obs_dim, action_dim, device)
    normalization = None
    if getattr(config, "wm_obs_norm", False):
        observations = training.observations
        mean = observations.mean(axis=0, dtype=np.float64)
        std = observations.std(axis=0, dtype=np.float64).clip(min=1e-3)
        agent.world_model.set_obs_stats(mean, std)
        normalization = {"source": "offline_train", "observations": len(observations),
                         "min_std": float(std.min()), "max_std": float(std.max())}
    update_agent = make_update(agent, "graph" if config.fast_update else "eager")
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(config).items()}
    dataset = {
        "training_transitions": training.transition_count,
        "training_trajectories": training.trajectory_count,
        "validation_transitions": validation.transition_count,
        "validation_trajectories": validation.trajectory_count,
        "goal_sampling": "geometric_future_same_trajectory",
        "relabel_reward": "1 on next-state success, 0 otherwise",
        "chunk_hit_fraction": training.chunk_hit_fraction,
    }
    if normalization is not None:
        dataset["wm_obs_norm"] = normalization
    emit("start", git_hash=source_hash, config=settings, dataset=dataset,
         obs_dim=obs_dim, action_dim=action_dim)

    training_started = time.monotonic()
    evaluations, diagnostics = [], []
    for update in range(1, config.total_steps + 1):
        batch = encode_batch(training.sample(config.batch_size, config.horizon), agent.goal_features)
        losses = update_agent(batch)
        if update == 1 or update % config.progress_every == 0:
            reward_rate = float(batch["rewards"].mean().cpu())
            chunk_rate = float(batch["chunk_rewards"].sum(dim=1).mean().cpu()) if config.horizon > 1 else None
            emit("train", step=update, updates=update, relabeled_reward_rate=reward_rate,
                 relabeled_chunk_reward_rate=chunk_rate, elapsed_training_s=time.monotonic() - training_started,
                 **scalars(losses))
        if config.algo == "wm_qf3" and (update % config.diagnostic_every == 0 or
                                        config.diagnostics_at_end and update == config.total_steps):
            validation_batch = encode_batch(validation.sample(64, config.horizon), agent.goal_features)
            record = scalars(agent.diagnostics(validation_batch))
            record.update(step=update, updates=update)
            diagnostics.append(record)
            emit("diagnostics", **record)
        if update % config.eval_every == 0 or update == config.total_steps:
            agent.eval()
            if getattr(config, "eval_mode", "policy") == "mac_rs":
                from eval_mac_rs import MACRSPolicy

                policy = MACRSPolicy(agent, device, config.eval_policy_seed, num_candidates=config.num_candidates)
            else:
                policy = Policy(agent, device, config.eval_policy_seed)
            record = evaluate(eval_env, policy, device=device, batch_policy=policy.batch_policy,
                              env_factory=lambda: make_eval_env(config.task))
            agent.train()
            record.update(step=update, updates=update)
            if config.checkpoint:
                config.checkpoint.parent.mkdir(parents=True, exist_ok=True)
                retain = getattr(config, "retain_checkpoints", False)
                path = (config.checkpoint.with_stem(f"{config.checkpoint.stem}-{update}")
                        if retain else config.checkpoint)
                temp_checkpoint = path.with_suffix(".pt.tmp")
                torch.save({"config": settings, "agent": agent.state_dict(), "obs_dim": obs_dim,
                            "action_dim": action_dim}, temp_checkpoint)
                temp_checkpoint.replace(path)
                if retain:
                    record["checkpoint"] = str(path)
                    if update == config.total_steps:
                        final = config.checkpoint.with_suffix(".pt.link")
                        final.unlink(missing_ok=True)
                        os.link(path, final)
                        final.replace(config.checkpoint)
            evaluations.append(record)
            emit("eval", **record)

    peak = torch.cuda.max_memory_allocated(device) / 10**9 if device.type == "cuda" else None
    dataset["success_bank_sizes"] = training.success_bank_sizes
    result = {
        "status": "OK", "git_hash": source_hash, "config": settings, "dataset": dataset,
        "evaluations": evaluations, "diagnostics": diagnostics, "final": evaluations[-1],
        "best_return": max(entry["mean_return"] for entry in evaluations),
        "wall_time_s": time.monotonic() - started, "peak_vram_gb": peak,
        "updates": config.total_steps,
    }
    write_json(config.result, result)
    emit("done", git_hash=source_hash, result=str(config.result), wall_time_s=result["wall_time_s"])


def offline_argument_parser():
    parser = argument_parser(__doc__)
    parser.set_defaults(total_steps=150_000, warmup=0, eval_every=25_000, progress_every=5_000)
    parser.add_argument("--dataset-dir", type=Path, default=Path(".raw/data"))
    parser.add_argument("--chunk-hit-fraction", type=float, default=0.0)
    parser.add_argument("--wm-obs-norm", action="store_true")
    parser.add_argument("--eval-mode", choices=("policy", "mac_rs"), default="policy")
    parser.add_argument("--num-candidates", type=int, default=16)
    parser.add_argument("--retain-checkpoints", action="store_true")
    return parser


def parse_offline_args(argv=None):
    parser = offline_argument_parser()
    config = validate_args(parser, parser.parse_args(argv), online=False)
    config.wm_obs_norm = config.wm_obs_norm or config.wm_arch == "resln"
    if config.wm_obs_norm and (not config.chunk_wm or config.goal_features != "full"):
        parser.error("--wm-obs-norm requires --chunk-wm and full goal features")
    if config.num_candidates <= 0:
        parser.error("--num-candidates must be positive")
    if config.retain_checkpoints and not config.checkpoint:
        parser.error("--retain-checkpoints requires --checkpoint")
    if config.eval_mode == "mac_rs" and (not config.chunk_wm or config.lambda_wm != 0.0):
        parser.error("MAC-RS requires a Direct-Chunk model and --lambda-wm 0 for CFM-only actor training")
    return config


if __name__ == "__main__":
    train(parse_offline_args())
