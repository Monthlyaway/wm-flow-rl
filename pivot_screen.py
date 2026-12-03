"""Run the offline gate or a matched action-chunk matrix on one GPU."""

import argparse
from dataclasses import dataclass, replace
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from screen import TASK1, VARIANTS, launch, read_events
from train import git_hash, write_json


@dataclass(frozen=True)
class Schedule:
    regime: str
    task: str
    entrypoint: str
    steps: int
    eval_every: int


OFFLINE = Schedule("offline", TASK1, "offline_train.py", 150_000, 25_000)
POINTMAZE = "pointmaze-medium-navigate-v0"
DENSE = Schedule("dense", "HalfCheetah-v5", "train.py", 200_000, 50_000)
SCHEDULES = {"gate": OFFLINE, "offline-matrix": OFFLINE, "dense-matrix": DENSE}
GATE_IDS = ("E01", "E02")
CHUNK_BASELINES = {
    f"{run_id}-chunk": replace(VARIANTS[run_id], run_id=f"{run_id}-chunk", horizon=4)
    for run_id in GATE_IDS
}
WM_VARIANTS = {key: variant for key, variant in VARIANTS.items() if variant.algo == "wm_qf3"}
MATRIX_VARIANTS = CHUNK_BASELINES | WM_VARIANTS


def configuration(schedule, variant, seed, args):
    settings = {
        "task": schedule.task,
        "algo": variant.algo,
        "seed": seed,
        "horizon": variant.horizon,
        "prox_delta": variant.prox_delta,
        "cap": variant.cap,
        "tau_min": variant.tau_min,
        "wm_warmup": 10_000 if variant.algo == "wm_qf3" else 0,
        "total_steps": schedule.steps,
        "eval_every": schedule.eval_every,
        "batch_size": args.batch_size,
        "hidden_dim": args.hidden_dim,
        "flow_steps": args.flow_steps,
        "fast_update": args.fast_update,
    }
    if args.diagnose:
        settings["lambda_wm"] = 0.1
    return settings


def training_command(schedule, config, result, checkpoint):
    command = [sys.executable, "-u", schedule.entrypoint]
    for key, value in config.items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                command.append(flag)
        elif value is not None:
            command.extend((flag, str(value)))
    command.extend(("--result", str(result), "--checkpoint", str(checkpoint)))
    if schedule.regime == "offline":
        command.extend(("--dataset-dir", ".raw/data"))
    return command


def failure_summary(status, message, source, config, events, errors, runtime):
    if status == "OK":
        status, message = "Error", "Training returned success without a result JSON"
    if status == "Error" and any("FloatingPointError" in line for line in errors):
        status = "NaN"
    if status == "Error" and any("OutOfMemoryError" in line for line in errors):
        status = "OOM"
    started = next((event.get("config", {}) for event in events if event.get("type") == "start"), {})
    evaluations = [event for event in events if event.get("type") == "eval"]
    return {
        "status": status,
        "error": "\n".join([message or status, *errors]),
        "git_hash": source,
        "config": dict(config, **started),
        "wall_time_s": runtime,
        "evaluations": evaluations,
        "final": None,
        "best_return": max((event["mean_return"] for event in evaluations), default=None),
        "diagnostics": [event for event in events if event.get("type") == "diagnostics"],
        "peak_vram_gb": max((event["peak_vram_gb"] for event in evaluations
                             if event.get("peak_vram_gb") is not None), default=None),
    }


def commit_result(result, summary, trace, events, name):
    tmp_trace = trace.with_suffix(".jsonl.tmp")
    with tmp_trace.open("w") as stream:
        for event in events:
            stream.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
    tmp_trace.replace(trace)
    write_json(result, summary)
    subprocess.run([sys.executable, "render_log.py"], check=True)
    files = ["EXPERIMENT_LOG.md", str(result), str(trace)]
    subprocess.run(["git", "add", "--", *files], check=True)
    subprocess.run([
        "git", "commit", "-m", f"exp: record {name} ({summary['status']})", "--only", "--", *files,
    ], check=True)


def run_one(schedule, variant, seed, args):
    suffix = "-lambda01" if args.diagnose else ""
    name = f"{variant.run_id}-s{seed}{suffix}"
    label = f"{schedule.regime} {schedule.task} {name}"
    result_base = Path("results") / schedule.regime / schedule.task / name
    result = result_base.with_suffix(".json")
    trace = result_base.with_suffix(".jsonl")
    raw_base = Path(".raw") / schedule.regime / schedule.task / name
    raw_result = raw_base.with_suffix(".train.json")
    stdout = raw_base.with_suffix(".log")
    already_committed = subprocess.run(
        ["git", "cat-file", "-e", f"HEAD:{result.as_posix()}"], capture_output=True,
    ).returncode == 0
    if already_committed:
        return json.loads(result.read_text())

    result.parent.mkdir(parents=True, exist_ok=True)
    stdout.parent.mkdir(parents=True, exist_ok=True)
    config = configuration(schedule, variant, seed, args)
    source = git_hash()
    command = training_command(schedule, config, raw_result, raw_base.with_suffix(".pt"))
    started = time.monotonic()
    if result.exists() or raw_result.exists():
        print(f"Recovering uncommitted result for {label}", flush=True)
        summary = json.loads((result if result.exists() else raw_result).read_text())
        status, message = summary["status"], None
    else:
        print(f"Starting {label} ({source})", flush=True)
        status, message = launch(command, stdout)
        summary = json.loads(raw_result.read_text()) if status == "OK" and raw_result.exists() else None
    elapsed = time.monotonic() - started

    events, errors = read_events(stdout) if stdout.exists() else ([], [])
    events = [event for event in events if isinstance(event, dict)]
    if summary is None:
        summary = failure_summary(status, message, source, config, events, errors, elapsed)
    summary.update(run_id=variant.run_id, regime=schedule.regime, stage=args.stage,
                   attempt=int(args.diagnose is not None), stdout=str(stdout))
    commit_result(result, summary, trace, events, label)
    print(f"Finished {label}: {summary['status']} {summary.get('final')}", flush=True)
    if summary["status"] == "GPU contention":
        raise RuntimeError("Paused after recording GPU contention")
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=SCHEDULES)
    parser.add_argument("--task", choices=(TASK1, POINTMAZE))
    parser.add_argument("--expand", nargs=2, metavar=("WM_ID_1", "WM_ID_2"), choices=tuple(WM_VARIANTS))
    parser.add_argument("--follow-up", nargs=2, metavar=("WM_ID_1", "WM_ID_2"), choices=tuple(WM_VARIANTS),
                        help="Screen the two chunk baselines and these variants on PointMaze seed zero.")
    parser.add_argument("--diagnose", choices=("E05", "E07"),
                        help="Run one Cube seed-zero diagnostic with WM guidance weight reduced to 0.1.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--flow-steps", type=int, default=10)
    parser.add_argument("--fast-update", action="store_true")
    args = parser.parse_args()
    if min(args.batch_size, args.hidden_dim, args.flow_steps) <= 0:
        parser.error("Training dimensions and flow steps must be positive.")
    if args.expand and (args.stage == "gate" or args.expand[0] == args.expand[1]):
        parser.error("Expansion requires a matrix and two distinct WM variant IDs.")
    if args.stage == "dense-matrix" and args.task is not None:
        parser.error("The dense stage uses HalfCheetah-v5.")
    if args.follow_up and (args.task != POINTMAZE or args.stage != "offline-matrix"
                           or args.expand or len(set(args.follow_up)) != 2):
        parser.error("A PointMaze seed-zero follow-up requires two distinct WM IDs.")
    if args.diagnose and (args.stage != "offline-matrix" or args.task == POINTMAZE or args.follow_up or args.expand):
        parser.error("The reduced-guidance diagnostic runs separately on Cube seed zero.")
    return args


def main():
    args = parse_args()
    os.chdir(Path(__file__).resolve().parent)
    schedule = SCHEDULES[args.stage]
    if args.task is not None:
        schedule = replace(schedule, task=args.task)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if args.stage == "offline-matrix":
        for run_id in GATE_IDS:
            path = Path("results") / OFFLINE.regime / OFFLINE.task / f"{run_id}-s0.json"
            result = json.loads(path.read_text()) if path.exists() else {}
            success = (result.get("final") or {}).get("success_rate")
            if result.get("status") != "OK" or success is None or success <= 0.05:
                raise SystemExit(f"Offline matrix requires final success >5% in {path}. Measured {success}.")
    if args.expand:
        selected = [*CHUNK_BASELINES, *args.expand]
        base = Path("results") / schedule.regime / schedule.task
        for name in selected:
            candidate = base / f"{name}-s0.json"
            if not candidate.exists() or json.loads(candidate.read_text())["status"] != "OK":
                raise SystemExit(f"Expansion requires a completed seed-0 result at {candidate}")
        variants = [MATRIX_VARIANTS[name] for name in selected]
        seeds = (1, 2)
    elif args.stage == "gate":
        variants = [VARIANTS[name] for name in GATE_IDS]
        seeds = (0,)
    elif args.follow_up:
        variants = [MATRIX_VARIANTS[name] for name in (*CHUNK_BASELINES, *args.follow_up)]
        seeds = (0,)
    elif args.diagnose:
        variants = [MATRIX_VARIANTS[args.diagnose]]
        seeds = (0,)
    else:
        variants = MATRIX_VARIANTS.values()
        seeds = (0,)
    with Path(".run.lock").open("w") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        for seed in seeds:
            for variant in variants:
                run_one(schedule, variant, seed, args)


if __name__ == "__main__":
    main()
