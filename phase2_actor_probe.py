"""Measure actor objective gradient norms on historical WM checkpoints."""

import argparse
from hashlib import file_digest
from pathlib import Path
from statistics import median

import torch

from offline_data import make_offline_batches
from train import build_agent, git_hash, scalars, write_json


KEYS = ("actor_grad_norm_wm", "actor_grad_norm_cfm", "actor_grad_ratio", "actor_grad_ratio_effective")


def probe(checkpoint, dataset_dir, batches):
    device = torch.device("cpu")
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    config = argparse.Namespace(**saved["config"])
    if config.algo != "wm_qf3":
        raise ValueError(f"Expected a WM-QF3 checkpoint, got {config.algo}")
    agent = build_agent(config, saved["obs_dim"], saved["action_dim"], device)
    agent.load_state_dict(saved["agent"])
    agent.eval()
    agent.updates = config.total_steps
    _, validation, env = make_offline_batches(config.task, device, config.seed, dataset_dir, discount=config.gamma)
    try:
        results = [scalars(agent.diagnostics(validation.sample(64, config.horizon))) for _ in range(batches)]
    finally:
        env.close()
    with checkpoint.open("rb") as stream:
        checksum = file_digest(stream, "sha256").hexdigest()
    medians = {key: median(values) if (values := [x[key] for x in results if x[key] is not None]) else None
               for key in KEYS}
    return {"checkpoint": str(checkpoint), "sha256": checksum, "lambda_wm": config.lambda_wm,
            "update": agent.updates, "batch_size": 64, "batches": results, "medians": medians}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--dataset-dir", default=Path(".raw/data"), type=Path)
    parser.add_argument("--batches", default=16, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.batches <= 0:
        parser.error("Batch count must be positive")
    torch.set_num_threads(1)
    findings = [probe(path, args.dataset_dir, args.batches) for path in args.checkpoints]
    write_json(args.output, {"git_hash": git_hash(), "probes": findings})


if __name__ == "__main__":
    main()
