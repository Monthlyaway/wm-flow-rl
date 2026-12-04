"""Train from a fixed OGBench dataset and evaluate without fine-tuning."""

from pathlib import Path
import time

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
            policy = Policy(agent, device, config.eval_policy_seed)
            record = evaluate(eval_env, policy, device=device, batch_policy=policy.batch_policy,
                              env_factory=lambda: make_eval_env(config.task))
            agent.train()
            record.update(step=update, updates=update)
            evaluations.append(record)
            emit("eval", **record)
            if config.checkpoint:
                config.checkpoint.parent.mkdir(parents=True, exist_ok=True)
                temp_checkpoint = config.checkpoint.with_suffix(".pt.tmp")
                torch.save({"config": settings, "agent": agent.state_dict(), "obs_dim": obs_dim,
                            "action_dim": action_dim}, temp_checkpoint)
                temp_checkpoint.replace(config.checkpoint)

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


if __name__ == "__main__":
    parser = argument_parser(__doc__)
    parser.set_defaults(total_steps=150_000, warmup=0, eval_every=25_000, progress_every=5_000)
    parser.add_argument("--dataset-dir", type=Path, default=Path(".raw/data"))
    parser.add_argument("--chunk-hit-fraction", type=float, default=0.0)
    train(validate_args(parser, parser.parse_args(), online=False))
