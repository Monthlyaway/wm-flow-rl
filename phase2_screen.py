"""Run Phase 2 jobs sequentially with a frozen evaluator and replay budget."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from pivot_screen import OFFLINE, failure_summary, training_command
from screen import launch, read_events
from train import git_hash, write_json


TASK_CUBE = "cube-single-play-v0"
TASK_POINT = "pointmaze-medium-navigate-v0"
DIRECT_WM = {"chunk_wm": True, "wm_warmup": 10_000, "lambda_wm": 1.0,
             "qf3_alpha": 1.0, "qf3_lambda_cfm": 0.5}
CUBE_REPAIR = {"goal_features": "cube-xyz", "chunk_hit_fraction": 0.25}
POINT_SEEDS = (0, 1, 2)
RUNS = {
    "A-CFM4": ("A", TASK_CUBE, "cfm_bc", 4, (0,), {"lambda_q": 0.0, "lambda_wm": 0.0}),
    "A-QF3-1": ("A", TASK_CUBE, "qf3_clipped", 1, (0,), {}),
    "A-QF3-4": ("A", TASK_CUBE, "qf3_clipped", 4, (0,), {}),
    "A-CFM4-XYZ": ("A", TASK_CUBE, "cfm_bc", 4, (0,),
                  {"lambda_q": 0.0, "lambda_wm": 0.0, "goal_features": "cube-xyz"}),
    "A-CFM4-HIT25": ("A", TASK_CUBE, "cfm_bc", 4, (0,),
                    {"lambda_q": 0.0, "lambda_wm": 0.0, **CUBE_REPAIR}),
    "P2-C1": ("B", TASK_CUBE, "wm_qf3", 4, (0,), {**DIRECT_WM, **CUBE_REPAIR}),
    "P2-C2": ("B", TASK_CUBE, "wm_qf3", 4, (0,), {**DIRECT_WM, **CUBE_REPAIR, "dir_gate_eta": 0.5}),
    "P2-C3": ("B", TASK_CUBE, "wm_qf3", 8, (0,), {**DIRECT_WM, **CUBE_REPAIR, "dir_gate_eta": 0.5}),
    "P2-P-FQL4": ("C", TASK_POINT, "fql", 4, POINT_SEEDS, {}),
    "P2-P-QF34": ("C", TASK_POINT, "qf3_clipped", 4, POINT_SEEDS, {}),
    "P2-P-WM4": ("C", TASK_POINT, "wm_qf3", 4, POINT_SEEDS, {**DIRECT_WM, "dir_gate_eta": 0.5}),
    "P2-P-FQL8": ("C", TASK_POINT, "fql", 8, POINT_SEEDS, {}),
    "P2-P-QF38": ("C", TASK_POINT, "qf3_clipped", 8, POINT_SEEDS, {}),
    "P2-P-WM8": ("C", TASK_POINT, "wm_qf3", 8, POINT_SEEDS, {**DIRECT_WM, "dir_gate_eta": 0.5}),
    "P2-P-E08": ("C", TASK_POINT, "wm_qf3", 8, (1, 2),
                 {"wm_warmup": 10_000, "prox_delta": 0.3, "cap": 10.0, "tau_min": 0.5}),
}


def result_path(stage, run, seed):
    return Path("results", "phase2", stage, f"{run}-s{seed}.json")


def run_one(name, seed):
    stage, task, algo, horizon, _, extra = RUNS[name]
    result = result_path(stage, name, seed)
    trace = result.with_suffix(".jsonl")
    raw = Path(".raw", "phase2", stage, f"{name}-s{seed}")
    stdout, raw_result = raw.with_suffix(".log"), raw.with_suffix(".train.json")
    result.parent.mkdir(parents=True, exist_ok=True)
    raw.parent.mkdir(parents=True, exist_ok=True)
    settings = dict(task=task, algo=algo, seed=seed, horizon=horizon, total_steps=150_000,
                    eval_every=25_000, batch_size=256, hidden_dim=256, flow_steps=10, fast_update=True)
    settings.update(extra)
    revision = git_hash()
    committed = subprocess.run(["git", "cat-file", "-e", f"HEAD:{result}"], capture_output=True).returncode == 0
    if committed:
        summary = json.loads(result.read_text())
        return summary
    if raw_result.exists():
        summary = json.loads(raw_result.read_text())
        status, error, elapsed = "OK", None, summary["wall_time_s"]
    else:
        command = training_command(OFFLINE, settings, raw_result, raw.with_suffix(".pt"))
        print(f"Starting {stage} {name} seed {seed} ({revision})", flush=True)
        started = time.monotonic()
        status, error = launch(command, stdout)
        elapsed = time.monotonic() - started
        summary = json.loads(raw_result.read_text()) if status == "OK" and raw_result.exists() else None
    events, errors = read_events(stdout) if stdout.exists() else ([], [])
    events = [event for event in events if isinstance(event, dict)]
    if summary is None:
        summary = failure_summary(status, error, revision, settings, events, errors, elapsed)
    summary.update(phase=2, stage=stage, run_id=name, stdout=str(stdout))
    write_json(result, summary)
    temp_trace = trace.with_suffix(".jsonl.tmp")
    temp_trace.write_text("".join(json.dumps(x, allow_nan=False) + "\n" for x in events))
    temp_trace.replace(trace)
    subprocess.run([sys.executable, "render_phase2.py"], check=True)
    files = [str(result), str(trace), "EXPERIMENT_LOG.md"]
    subprocess.run(["git", "add", "--", *files], check=True)
    subprocess.run(["git", "commit", "-m", f"exp: record phase 2 {name} seed {seed} ({summary['status']})",
                    "--only", "--", *files], check=True)
    print(f"Finished {name} seed {seed} {summary['status']} {summary.get('final')}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=tuple(sorted({entry[0] for entry in RUNS.values()})))
    parser.add_argument("--run", choices=tuple(RUNS))
    args = parser.parse_args()
    if args.run and RUNS[args.run][0] != args.stage:
        parser.error("The requested run belongs to a different stage.")
    os.chdir(Path(__file__).resolve().parent)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if args.stage in ("B", "C"):
        source = result_path("A", "A-CFM4-HIT25", 0)
        gate = json.loads(source.read_text()) if source.exists() else {}
        status_path = Path("results/phase2/status.json")
        phase = json.loads(status_path.read_text()) if status_path.exists() else {}
        if (gate.get("status") != "OK" or (gate.get("final") or {}).get("success_rate", -1) < 0.4
                or not phase.get("cfm_gate_passed")):
            raise SystemExit("Stage B requires the committed Stage A Cube CFM gate at 40% or higher.")
        if args.stage == "C":
            probes = Path("results/phase2/probes")
            if not phase.get("stage_b_complete") or any(not (probes / f"{name}-s0.json").is_file()
                                                       for name in ("P2-C1", "P2-C2", "P2-C3")):
                raise SystemExit("Stage C requires the committed Stage B Cube runs and simulator probes.")
    selected = [(name, entry[4]) for name, entry in RUNS.items()
                if entry[0] == args.stage and (args.run is None or name == args.run)]
    seeds = sorted({seed for _, run_seeds in selected for seed in run_seeds})
    with Path(".run.lock").open("w") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        for seed in seeds:
            for name, run_seeds in selected:
                if seed not in run_seeds:
                    continue
                result = run_one(name, seed)
                if result["status"] != "OK":
                    raise SystemExit(f"{name} seed {seed} stopped with status {result['status']}")


if __name__ == "__main__":
    main()
