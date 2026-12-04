"""Run one hardware-bound Phase 4 group with the frozen official benchmark."""

import argparse
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import subprocess

from phase2_screen import DIRECT_WM, TASK_CUBE, TASK_POINT
from phase3_screen import ANT, DOUBLE, LARGE, PRIMARY, SECONDARY, execution_machine, run_one


BASE = Path("results/phase4")
RAW = Path(".raw/phase4")
SCENE = "scene-play-v0"
PREFLIGHT_SUBJECT = "feat: phase4 wm obs-norm and mac-rs eval baseline"
HOSTS = dict(A1=PRIMARY, A2=PRIMARY, A3=PRIMARY, B1=SECONDARY, B2=SECONDARY, B3=SECONDARY)
SUBJECTS = {
    "A1": "exp(5090): phase4-A1 antmaze-medium 500k with wm-obs-norm",
    "A2": "exp(5090): phase4-A2 cube-double 500k with wm-obs-norm",
    "A3": "exp(5090): phase4-A3 hard task 500k 3-seed expansion",
    "B1": "exp(4090): phase4-B1 pointmaze-large gate-off 3-seed ablation",
    "B2": "exp(4090): phase4-B2 mac-rs16 zeroth-order baseline on cube and pointmaze",
    "B3": "exp(4090): phase4-B3 scene-play 300k with wm-obs-norm",
}
SEEDS = (0, 1, 2)


@dataclass(frozen=True)
class Run:
    name: str
    task: str
    algo: str
    seeds: tuple[int, ...]
    updates: int = 150_000
    gate: bool = False
    mac: bool = False

    def settings(self, seed):
        long = self.updates >= 300_000
        interval = self.updates if self.mac else 100_000 if long else 25_000
        config = dict(task=self.task, algo=self.algo, seed=seed, horizon=4,
                      total_steps=self.updates, eval_every=interval, batch_size=256, hidden_dim=256,
                      flow_steps=10, fast_update=True, goal_features="full", chunk_hit_fraction=0.0,
                      retain_checkpoints=long)
        if self.algo == "wm_qf3":
            config.update(DIRECT_WM, dir_gate_eta=0.5 if self.gate else None, wm_obs_norm=long)
        if self.mac:
            config.update(lambda_wm=0.0, eval_mode="mac_rs", num_candidates=16)
        return config


def hard_runs(prefix, task, updates, seeds, gate_selection=None):
    suffix = f"{updates // 1000}k"
    base = [Run(f"P4-{prefix}-FQL4-{suffix}", task, "fql", seeds, updates),
            Run(f"P4-{prefix}-QF34-{suffix}", task, "qf3_clipped", seeds, updates)]
    for gate in ((False, True) if gate_selection is None else (gate_selection,)):
        variant = "gate" if gate else "nogate"
        base.append(Run(f"P4-{prefix}-WM4-{variant}-{suffix}", task, "wm_qf3", seeds, updates, gate=gate))
    return tuple(base)


def group_runs(group, task=None, gate_selection=None):
    if group == "A3":
        return hard_runs("AM" if task == ANT else "CD", task, 500_000, (1, 2), gate_selection)
    return {
        "A1": hard_runs("AM", ANT, 500_000, (0,)),
        "A2": hard_runs("CD", DOUBLE, 500_000, (0,)),
        "B1": (Run("P4-PL-WM4-nogate", LARGE, "wm_qf3", SEEDS),),
        "B2": (Run("P4-C-MACRS16", TASK_CUBE, "wm_qf3", SEEDS, mac=True),
               Run("P4-PM-MACRS16", TASK_POINT, "wm_qf3", SEEDS, mac=True)),
        "B3": hard_runs("SC", SCENE, 300_000, (0,)),
    }[group]


def check_group(group, preflight, machine):
    if machine["alias"] != HOSTS[group]:
        raise SystemExit(f"Group {group} is assigned to {HOSTS[group]}.")
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    subject = subprocess.check_output(["git", "log", "-1", "--format=%s"], text=True).strip()
    if rev != preflight or subject != PREFLIGHT_SUBJECT:
        raise SystemExit(f"Group {group} requires the shared preflight checkout, got {rev}.")
    subprocess.run(["git", "diff", "--exit-code", "eccdde3", "--", "eval.py"], check=True)
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "*.py"], check=True)
    if group == "B3":
        readiness = BASE / "datasets" / f"{SCENE}.json"
        data = json.loads(readiness.read_text()) if readiness.is_file() else {}
        if data.get("status") != "ready" or data.get("machine") != SECONDARY:
            raise SystemExit("B3 requires verified Scene archives on 4090-edge-04.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=tuple(HOSTS))
    parser.add_argument("--task", choices=(ANT, DOUBLE))
    parser.add_argument("--gate-selection", choices=("on", "off"))
    parser.add_argument("--preflight")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    if (args.task is not None or args.gate_selection is not None) != (args.group == "A3") or (
            args.group == "A3" and (args.task is None or args.gate_selection is None)):
        parser.error("A3 requires --task and --gate-selection. Other groups use fixed inputs.")
    plan = [(run, seed) for run in group_runs(args.group, args.task, args.gate_selection == "on") for seed in run.seeds]
    if args.plan:
        print(json.dumps({f"{run.name}-s{seed}": run.settings(seed) for run, seed in plan}, indent=2))
        return
    if not args.preflight:
        parser.error("A coordinator-verified --preflight commit is required")
    machine = execution_machine()
    check_group(args.group, args.preflight, machine)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with Path(".run.lock").open("w") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        activity = RAW / args.group / "active.json"
        try:
            for run, seed in plan:
                timeout_s = 45 * 60 if run.updates >= 300_000 else 25 * 60
                run_one(args.group, run, seed, machine, phase=4, base=BASE, raw_root=RAW, timeout_s=timeout_s)
        finally:
            activity.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
