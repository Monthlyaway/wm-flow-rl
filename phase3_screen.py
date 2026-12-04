"""Run one hardware-bound Phase 3 group with the frozen offline protocol."""

import argparse
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import time

from phase2_screen import DIRECT_WM, TASK_CUBE, TASK_POINT
from pivot_screen import OFFLINE, failure_summary, training_command
from screen import launch, read_events
from train import git_hash, write_json


BASE = Path("results/phase3")
RAW = Path(".raw/phase3")
PRIMARY = "5090-edge-11"
SECONDARY = "4090-edge-04"
HOST_ALIASES = {"5090gpu-edge-11": PRIMARY, "4090gpu-edge-04": SECONDARY}
ANT = "antmaze-medium-navigate-v0"
DOUBLE = "cube-double-play-v0"
LARGE = "pointmaze-large-navigate-v0"
HARD_TASKS = {ANT: PRIMARY, DOUBLE: PRIMARY, LARGE: SECONDARY}
GROUP_HOST = dict(A1=PRIMARY, A2=PRIMARY, A3=PRIMARY, B1=SECONDARY,
                  B2=SECONDARY, B3=SECONDARY, B4=SECONDARY)
CHECKPOINTS = {
    "A1": "exp(5090): phase3-A1 official cube-single 3-seed proof",
    "A2": "exp(5090): phase3-A2 antmaze-medium and cube-double seed0",
    "A3": "exp(5090): phase3-A3 contact-rich 3-seed expansion",
    "B1": "exp(4090): phase3-B1 pointmaze-medium dir-gate ablation",
    "B2": "exp(4090): phase3-B2 pointmaze-large seed0 screen",
    "B3": "exp(4090): phase3-B3 H8 gradient-scale normalization test",
    "B4": "exp(4090): phase3-B4 pointmaze-large 3-seed expansion",
}
PREFLIGHT_SUBJECT = "feat: phase3 official-protocol runner and H8 rms scaling"
SEEDS = (0, 1, 2)


@dataclass(frozen=True)
class Run:
    name: str
    task: str
    algo: str
    seeds: tuple[int, ...]
    horizon: int = 4
    gate: bool = False
    rms: bool = False

    def settings(self, seed):
        config = dict(task=self.task, algo=self.algo, seed=seed, horizon=self.horizon,
                      total_steps=150_000, eval_every=25_000, batch_size=256, hidden_dim=256,
                      flow_steps=10, fast_update=True, goal_features="full", chunk_hit_fraction=0.0)
        if self.algo == "wm_qf3":
            config.update(DIRECT_WM, dir_gate_eta=0.5 if self.gate else None)
        if self.rms:
            calibration = json.loads((BASE / "rms-calibration.json").read_text())
            config.update(wm_grad_norm="rms", wm_grad_rms_target=calibration["action_gradient_rms_target"])
        return config


def hard_runs(prefix, task, seeds):
    return (
        Run(f"P3-{prefix}-FQL4", task, "fql", seeds),
        Run(f"P3-{prefix}-QF34", task, "qf3_clipped", seeds),
        Run(f"P3-{prefix}-WM4", task, "wm_qf3", seeds, gate=True),
    )


def group_runs(group, task):
    if group == "A3":
        return hard_runs("AM" if task == ANT else "CD", task, (1, 2))
    plan = {
        "A1": (
            Run("P3-C-QF34", TASK_CUBE, "qf3_clipped", (1, 2)),
            Run("P3-C-WM4-nogate", TASK_CUBE, "wm_qf3", SEEDS),
            Run("P3-C-WM4-gate", TASK_CUBE, "wm_qf3", SEEDS, gate=True),
        ),
        "A2": hard_runs("AM", ANT, (0,)) + hard_runs("CD", DOUBLE, (0,)),
        "B1": (Run("P3-PM-WM4-nogate", TASK_POINT, "wm_qf3", SEEDS),),
        "B2": hard_runs("PL", LARGE, (0,)),
        "B3": (
            Run("P3-PM-WM8-norm", TASK_POINT, "wm_qf3", (0,), horizon=8, gate=True, rms=True),
            Run("P3-C-WM8-norm", TASK_CUBE, "wm_qf3", (0,), horizon=8, gate=True, rms=True),
        ),
        "B4": hard_runs("PL", LARGE, (1, 2)),
    }
    return tuple(run for run in plan[group] if task is None or run.task == task)


def execution_machine():
    hostname = socket.gethostname().split(".", 1)[0]
    alias = HOST_ALIASES[hostname]
    query = "--query-gpu=name,uuid,driver_version"
    spec = subprocess.check_output(["nvidia-smi", "-i", "0", query, "--format=csv,noheader"], text=True)
    gpu, uuid, driver = (item.strip() for item in spec.split(","))
    return {"alias": alias, "hostname": hostname, "gpu": gpu, "gpu_uuid": uuid, "driver": driver}


def run_one(group, run, seed, machine, *, phase=3, base=BASE, raw_root=RAW, timeout_s=None):
    name = f"{run.name}-s{seed}"
    result = base / run.task / f"{name}.json"
    trace = result.with_suffix(".jsonl")
    raw = raw_root / group / name
    stdout, raw_result = raw.with_suffix(".log"), raw.with_suffix(".train.json")
    raw.parent.mkdir(parents=True, exist_ok=True)
    result.parent.mkdir(parents=True, exist_ok=True)
    if result.is_file() and trace.is_file():
        return json.loads(result.read_text())

    settings, revision = run.settings(seed), git_hash()
    timing_file = raw.with_suffix(".timing.json")
    if raw_result.is_file():
        summary = json.loads(raw_result.read_text())
        timing = json.loads(timing_file.read_text())
        timing.setdefault("finished_unix_s", raw_result.stat().st_mtime)
        events, _ = read_events(stdout)
    else:
        command = training_command(OFFLINE, settings, raw_result, raw.with_suffix(".pt"))
        write_json(raw.parent / "active.json", {"name": name, "pid": os.getpid(), "stdout": str(stdout)})
        print(f"Starting {group} {name} at {revision} on {machine['alias']}", flush=True)
        started = time.monotonic()
        timing = {"started_unix_s": time.time()}
        write_json(timing_file, timing)
        status, error = launch(command, stdout, timeout_s=timeout_s)
        timing["finished_unix_s"] = time.time()
        write_json(timing_file, timing)
        events, errors = read_events(stdout)
        if status == "OK" and raw_result.is_file():
            summary = json.loads(raw_result.read_text())
        else:
            summary = failure_summary(status, error, revision, settings, events, errors, time.monotonic() - started)

    summary.update(phase=phase, group=group, run_id=name, stdout=str(stdout), **timing,
                   host=machine["alias"], gpu_model=machine["gpu"], machine=machine)
    tmp = trace.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(event, allow_nan=False) + "\n" for event in events))
    tmp.replace(trace)
    write_json(result, summary)
    final = (summary.get("final") or {}).get("success_rate")
    print(f"Finished {group} {name} {summary['status']} final={final}", flush=True)
    if summary["status"] == "GPU contention":
        raise SystemExit("The host reported external GPU contention. Remaining runs stay pending.")
    return summary


def check_group(group, plan, machine, preflight):
    expected = GROUP_HOST[group]
    if machine["alias"] != expected:
        raise SystemExit(f"Group {group} is assigned to {expected}.")
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    subject = subprocess.check_output(["git", "log", "-1", "--format=%s"], text=True).strip()
    if rev != preflight or subject != PREFLIGHT_SUBJECT:
        raise SystemExit(f"Worker code must be pinned to the common preflight commit, got {rev}.")
    subprocess.run(["git", "diff", "--exit-code", "a233ea9", "--", "eval.py"], check=True)
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "*.py"], check=True)
    for task in {run.task for run, _ in plan} & HARD_TASKS.keys():
        readiness = BASE / "datasets" / f"{task}.json"
        ready = json.loads(readiness.read_text()) if readiness.is_file() else {}
        if ready.get("status") != "ready" or ready.get("machine") != expected:
            raise SystemExit(f"Group {group} requires a verified dataset on {expected} for {task}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=tuple(GROUP_HOST))
    parser.add_argument("--task", choices=tuple(HARD_TASKS))
    parser.add_argument("--preflight", help="Common full Git commit verified by the coordinator")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    optional_selection = args.group in ("A2", "A3")
    if optional_selection and args.task not in (ANT, DOUBLE) or not optional_selection and args.task is not None:
        parser.error("Select the AntMaze or Cube Double task for A2/A3 only.")
    plan = [(run, seed) for run in group_runs(args.group, args.task) for seed in run.seeds]
    if args.plan:
        print(json.dumps({f"{run.name}-s{seed}": run.settings(seed) for run, seed in plan}, indent=2))
        return
    if args.preflight is None:
        parser.error("A coordinator-verified --preflight commit is required.")
    machine = execution_machine()
    check_group(args.group, plan, machine, args.preflight)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with Path(".run.lock").open("w") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        activity = RAW / args.group / "active.json"
        try:
            for run, seed in plan:
                run_one(args.group, run, seed, machine)
        finally:
            activity.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
