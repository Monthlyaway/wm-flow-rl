"""Run a Phase 5 group on its assigned GPU at the shared preflight revision."""

import argparse
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import subprocess

from envs import GIANT_TASK, PUZZLE_TASK, SCENE_TASK
from phase3_screen import ANT, LARGE, PRIMARY, SECONDARY, execution_machine, run_one


BASE = Path("results/phase5")
RAW = Path(".raw/phase5")
PHASE4 = "87836351754cadbb4894cf7c235b9598efab2e60"
PREFLIGHT_SUBJECT = "feat: add consensus-guided hybrid wm-qf3 and resln"
HOSTS = {"A1": PRIMARY, "A2": PRIMARY, "A3": PRIMARY, "B1": SECONDARY, "B2": SECONDARY,
         "B2-expand": SECONDARY, "B3": SECONDARY}
CUBE = "cube-single-play-v0"
POINT = "pointmaze-medium-navigate-v0"
PREFIXES = {SCENE_TASK: "SC", ANT: "AM", CUBE: "C", POINT: "PM", LARGE: "PL", PUZZLE_TASK: "PZ", GIANT_TASK: "PG"}
SEEDS = (0, 1, 2)
CONTROLS = (("FQL4", "fql"), ("QF34", "qf3_clipped"))
HYBRID = ("HYB4", "wm_qf3")


@dataclass(frozen=True)
class Run:
    task: str
    updates: int
    label: str
    algo: str

    @property
    def name(self):
        return f"P5-{PREFIXES[self.task]}-{self.label}"

    def settings(self, seed):
        retain = self.updates >= 300_000
        config = dict(task=self.task, algo=self.algo, seed=seed, horizon=4, total_steps=self.updates,
                      eval_every=100_000 if retain else 25_000, batch_size=256, hidden_dim=256,
                      flow_steps=10, fast_update=True, goal_features="full", chunk_hit_fraction=0.0,
                      retain_checkpoints=retain)
        if self.algo == HYBRID[1]:
            config.update(chunk_wm=True, wm_arch="resln", wm_obs_norm=True, hybrid_qf3_fallback=True,
                          dir_gate_eta=0.65, wm_warmup=10_000, qf3_alpha=1.0, qf3_lambda_cfm=0.5,
                          lambda_wm=1.0)
        return config


def arms(task, updates, methods, seeds):
    return [(Run(task, updates, label, algo), seed) for label, algo in methods for seed in seeds]


def group_runs(group):
    if group == "A1":
        return arms(SCENE_TASK, 300_000, CONTROLS, (1, 2)) + arms(SCENE_TASK, 300_000, (HYBRID,), SEEDS)
    if group == "A2":
        return arms(ANT, 500_000, (HYBRID,), SEEDS)
    if group == "A3":
        return arms(CUBE, 150_000, (HYBRID,), SEEDS)
    if group == "B1":
        return arms(POINT, 150_000, (HYBRID,), SEEDS) + arms(LARGE, 150_000, (HYBRID,), SEEDS)
    if group == "B2":
        return arms(PUZZLE_TASK, 300_000, (*CONTROLS, HYBRID), (0,))
    if group == "B2-expand":
        return arms(PUZZLE_TASK, 300_000, (*CONTROLS, HYBRID), (1, 2))
    if group == "B3":
        return arms(GIANT_TASK, 300_000, (*CONTROLS, HYBRID), (0,))
    raise ValueError(f"Unknown Phase 5 group: {group}")


def check_preflight(preflight):
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    subject = subprocess.check_output(["git", "log", "-1", "--format=%s"], text=True).strip()
    if revision != preflight or subject != PREFLIGHT_SUBJECT:
        raise SystemExit(f"The worker must use the Phase 5 preflight revision, got {revision}.")
    subprocess.run(["git", "diff", "--exit-code", PHASE4, "--", "eval.py"], check=True)
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "*.py"], check=True)


def check_data(tasks, host, preflight):
    for task in tasks & {SCENE_TASK, PUZZLE_TASK, GIANT_TASK}:
        path = RAW / "datasets" / f"{task}.json"
        result = json.loads(path.read_text())
        if result.get("status") != "ready" or result.get("machine") != host or result.get("preflight") != preflight:
            raise SystemExit(f"Group requires a verified dataset for {task} on {host} at {preflight}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=tuple(HOSTS))
    parser.add_argument("--preflight")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    plan = group_runs(args.group)
    if args.plan:
        print(json.dumps({f"{run.name}-s{seed}": run.settings(seed) for run, seed in plan}, indent=2))
        return
    if not args.preflight:
        parser.error("A preflight revision is required")
    machine = execution_machine()
    if machine["alias"] != HOSTS[args.group]:
        raise SystemExit(f"Group {args.group} belongs to {HOSTS[args.group]}.")
    check_preflight(args.preflight)
    check_data({run.task for run, _ in plan}, machine["alias"], args.preflight)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    group = "B2" if args.group == "B2-expand" else args.group
    with Path(".run.lock").open("w") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            for run, seed in plan:
                result = run_one(group, run, seed, machine, phase=5, base=BASE, raw_root=RAW, timeout_s=float("inf"))
                if result["status"] != "OK":
                    raise SystemExit(f"{run.name}-s{seed}: {result['status']}")
        finally:
            (RAW / group / "active.json").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
