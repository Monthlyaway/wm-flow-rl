"""Run the registered analysis matrix serially on an otherwise idle GPU."""

import argparse
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from train import git_hash, write_json


@dataclass(frozen=True)
class Variant:
    run_id: str
    algo: str
    horizon: int
    prox_delta: float | None = None
    cap: float | None = None
    tau_min: float = 0.0


VARIANTS = {
    variant.run_id: variant for variant in (
        Variant("E01", "fql", 1),
        Variant("E02", "qf3", 1, 0.3),
        Variant("E03", "wm_qf3", 4),
        Variant("E04", "wm_qf3", 4, 0.3),
        Variant("E05", "wm_qf3", 4, 0.3, 10.0),
        Variant("E06", "wm_qf3", 4, 0.3, 3.0),
        Variant("E07", "wm_qf3", 4, 0.3, 10.0, 0.5),
        Variant("E08", "wm_qf3", 8, 0.3, 10.0, 0.5),
    )
}
TIE_ORDER = ("E05", "E07", "E03", "E04", "E06", "E08")
TASK1 = "cube-single-play-v0"
TASK2 = "pointmaze-medium-navigate-v0"
TIME_LIMIT_S = 25 * 60


def active_compute():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    )
    return {int(line.strip()) for line in output.splitlines() if line.strip()}


def ensure_idle():
    active = active_compute()
    if active:
        raise RuntimeError(f"GPU already has compute PIDs {sorted(active)}")


def stop_child(child):
    child.terminate()
    try:
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()


def launch(command, stdout, *, timeout_s=None):
    ensure_idle()
    timeout_s = TIME_LIMIT_S if timeout_s is None else timeout_s
    start = time.monotonic()
    with stdout.open("w") as logfile, subprocess.Popen(
        command, stdout=logfile, stderr=subprocess.STDOUT,
    ) as child:
        try:
            while True:
                remaining = timeout_s - (time.monotonic() - start)
                if remaining <= 0:
                    stop_child(child)
                    return "Timeout", f"Run exceeded {timeout_s} wall seconds"
                try:
                    return_code = child.wait(timeout=min(5, remaining))
                except subprocess.TimeoutExpired:
                    other = active_compute() - {child.pid}
                    if other:
                        stop_child(child)
                        return "GPU contention", f"External GPU compute PIDs appeared: {sorted(other)}"
                    continue
                if return_code == 0:
                    return "OK", None
                return "Error", f"Training process exited with code {return_code}"
        finally:
            if child.poll() is None:
                stop_child(child)


def read_events(stdout):
    events = []
    errors = []
    for line in stdout.read_text(errors="replace").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            errors.append(line)
        else:
            events.append(record)
    return events, errors


def run_one(task, variant, seed, config, attempt=0):
    name = f"{variant.run_id}-s{seed}"
    if attempt:
        name += f"-attempt{attempt}"
    filebase = Path("results") / task / name
    result = filebase.with_suffix(".json")
    archived = subprocess.run(
        ["git", "cat-file", "-e", f"HEAD:{result.as_posix()}"], capture_output=True,
    ).returncode == 0
    if archived:
        return json.loads(result.read_text())
    filebase.parent.mkdir(parents=True, exist_ok=True)
    rawdir = Path(".raw") / task
    rawdir.mkdir(parents=True, exist_ok=True)
    stdout = rawdir / f"{name}.log"
    source = git_hash()
    warmup = 5000 if attempt else 0
    lambda_wm = 0.1 if attempt == 2 else 1.0
    command = [
        sys.executable, "-u", "train.py", "--task", task, "--algo", variant.algo,
        "--horizon", str(variant.horizon), "--seed", str(seed), "--result", str(result),
        "--total-steps", str(config.steps), "--eval-every", str(config.eval_every),
        "--checkpoint", str(rawdir / f"{name}.pt"),
        "--wm-warmup", str(warmup), "--lambda-wm", str(lambda_wm),
    ]
    if variant.prox_delta is not None:
        command.extend(("--prox-delta", str(variant.prox_delta)))
    if variant.cap is not None:
        command.extend(("--cap", str(variant.cap)))
    command.extend(("--tau-min", str(variant.tau_min)))
    started = time.monotonic()
    if result.exists():
        print(f"Recovering uncommitted result for {task} {name}", flush=True)
        summary = json.loads(result.read_text())
    else:
        print(f"Starting {task} {name} ({source})", flush=True)
        status, message = launch(command, stdout)
        summary = json.loads(result.read_text()) if status == "OK" and result.exists() else None
    events, errors = read_events(stdout)
    if summary is None:
        if status == "OK":
            status, message = "Error", "Training returned success without a result JSON"
        error_lines = [message, *errors]
        if status == "Error" and any("FloatingPointError" in line for line in errors):
            status = "NaN"
        if status == "Error" and any("OutOfMemoryError" in line for line in errors):
            status = "OOM"
        reported_config = next((event["config"] for event in events if event["type"] == "start"), {})
        reported_config.update(task=task, algo=variant.algo, seed=seed, horizon=variant.horizon,
                               prox_delta=variant.prox_delta, cap=variant.cap, tau_min=variant.tau_min,
                               total_steps=config.steps, wm_warmup=warmup, lambda_wm=lambda_wm)
        evaluations = [event for event in events if event["type"] == "eval"]
        known_peaks = [event["peak_vram_gb"] for event in evaluations
                       if event.get("peak_vram_gb") is not None]
        summary = {
            "status": status, "error": "\n".join(error_lines), "git_hash": source,
            "config": reported_config, "wall_time_s": time.monotonic() - started,
            "evaluations": evaluations, "final": None,
            "best_return": max((event["mean_return"] for event in evaluations), default=None),
            "diagnostics": [event for event in events if event["type"] == "diagnostics"],
            "peak_vram_gb": max(known_peaks, default=None),
        }
    summary.update(run_id=variant.run_id, attempt=attempt, stdout=str(stdout))
    write_json(result, summary)

    trace = filebase.with_suffix(".jsonl")
    with trace.open("w") as stream:
        for event in events:
            stream.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
    subprocess.run([sys.executable, "render_log.py"], check=True)
    subprocess.run(["git", "add", "EXPERIMENT_LOG.md", str(result), str(trace)], check=True)
    subprocess.run(
        ["git", "commit", "-m", f"exp: record {task} {name} ({summary['status']})"], check=True,
    )
    print(f"Finished {task} {name}: {summary['status']} {summary.get('final')}", flush=True)
    return summary


def run_variant(task, variant, seed, config):
    result = run_one(task, variant, seed, config)
    if seed == 0 and variant.run_id in ("E05", "E07"):
        for attempt in (1, 2):
            if result["status"] != "NaN":
                break
            result = run_one(task, variant, seed, config, attempt=attempt)
    if result["status"] == "GPU contention":
        raise RuntimeError("Paused the sequence after recording GPU contention")
    return result


def choose_variants(origin):
    # Use only original controlled configurations for ranking, with a declared tie-break.
    scored = []
    for tie_rank, run_id in enumerate(TIE_ORDER):
        result = origin[run_id]
        if result["status"] == "OK" and result["attempt"] == 0:
            final = result["final"]
            score = final.get("success_rate")
            scored.append((final["mean_return"] if score is None else score,
                           result["best_return"], -tie_rank, run_id))
    return ["E01", "E02", *(entry[-1] for entry in sorted(scored, reverse=True)[:2])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--eval-every", type=int, default=10_000)
    parser.add_argument("--include-task2", action="store_true")
    args = parser.parse_args()
    if args.steps <= 2000 or args.eval_every <= 0:
        parser.error("--steps must exceed 2000 and --eval-every must be positive")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with Path(".run.lock").open("w") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        origin = {name: run_variant(TASK1, variant, 0, args) for name, variant in VARIANTS.items()}
        selected = choose_variants(origin)
        print(f"Selected for multi-seed follow-up: {selected}", flush=True)
        for seed in (1, 2):
            for name in selected:
                run_variant(TASK1, VARIANTS[name], seed, args)
        if args.include_task2:
            for seed in (0, 1, 2):
                for name in selected:
                    run_variant(TASK2, VARIANTS[name], seed, args)


if __name__ == "__main__":
    main()
