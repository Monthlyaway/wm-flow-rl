"""Collect the fixed Phase 2 PointMaze comparison from saved result JSON."""

import argparse
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path
from statistics import fmean
import tempfile


TASK = "pointmaze-medium-navigate-v0"
TOTAL_UPDATES = 150_000
CHECKPOINTS = tuple(range(25_000, TOTAL_UPDATES + 1, 25_000))
EPISODES = 50
POLICY_SEED = 600_000
SEEDS = (0, 1, 2)
OUTPUT = Path("results/phase2/analysis/pointmaze-summary.json")
FIXED_CONFIG = {"batch_size": 256, "hidden_dim": 256, "flow_steps": 10}
GOAL_DEFAULTS = {"goal_features": "full", "chunk_hit_fraction": 0.0, "cube_tabletop_goals": False}
SHARED_CONFIG = {
    "batch_size": None, "hidden_dim": None, "flow_steps": None, "gamma": None, "lr": None,
    "target_tau": None, **GOAL_DEFAULTS,
}


@dataclass(frozen=True)
class Variant:
    run_id: str
    algorithm: str
    horizon: int
    label: str
    direct: bool = False

    def source(self, seed):
        if self.run_id == "P2-P-E08" and seed == 0:
            return Path("results/offline", TASK, "E08-s0.json"), "phase1_historical", "E08"
        return Path("results/phase2/C", f"{self.run_id}-s{seed}.json"), "phase2_stage_c", self.run_id


VARIANTS = (
    Variant("P2-P-FQL4", "fql", 4, "FQL"),
    Variant("P2-P-FQL8", "fql", 8, "FQL"),
    Variant("P2-P-QF34", "qf3_clipped", 4, "Velocity-clipped QF3"),
    Variant("P2-P-QF38", "qf3_clipped", 8, "Velocity-clipped QF3"),
    Variant("P2-P-WM4", "wm_qf3", 4, "Direct WM-QF3", direct=True),
    Variant("P2-P-WM8", "wm_qf3", 8, "Direct WM-QF3", direct=True),
    Variant("P2-P-E08", "wm_qf3", 8, "Original autoregressive E08"),
)


def checkpoint(record):
    if not isinstance(record, dict):
        raise ValueError("Evaluation entry must be an object.")
    step = record.get("step")
    if type(step) is not int or step not in CHECKPOINTS or record.get("updates") != step:
        raise ValueError(f"Unexpected checkpoint step/updates {step!r}/{record.get('updates')!r}.")
    if record.get("eval_episodes") != EPISODES:
        raise ValueError(f"Checkpoint {step} has {record.get('eval_episodes')!r} episodes; expected {EPISODES}.")
    rate = record.get("success_rate")
    if type(rate) not in (int, float):
        raise ValueError(f"Checkpoint {step} is missing a numeric success rate.")
    try:
        count = Fraction(str(rate)) * EPISODES
    except ValueError as error:
        raise ValueError(f"Checkpoint {step} has an invalid success rate {rate!r}.") from error
    if count.denominator != 1 or not 0 <= count <= EPISODES:
        raise ValueError(f"Checkpoint {step} success rate {rate!r} does not encode an integer count out of {EPISODES}.")
    return {"step": step, "success_rate": rate, "success_count": int(count), "eval_episodes": EPISODES}


def read_run(root, variant, seed):
    path, origin, source_id = variant.source(seed)
    run = {"seed": seed, "source": path.as_posix(), "origin": origin, "source_run_id": source_id,
           "status": "Missing", "evaluations": []}
    try:
        saved = json.loads((root / path).read_text())
    except FileNotFoundError:
        return run
    except (ValueError, OSError) as error:
        run.update(status="Invalid", issues=[str(error)])
        return run
    if not isinstance(saved, dict):
        run.update(status="Invalid", issues=["Result JSON must contain an object."])
        return run

    source_status = saved.get("status")
    run.update(source_status=source_status, git_hash=saved.get("git_hash"))
    if saved.get("error"):
        run["source_error"] = saved["error"]
    config = saved.get("config")
    config = config if isinstance(config, dict) else {}
    expected = {"task": TASK, "algo": variant.algorithm, "horizon": variant.horizon, "seed": seed,
                "total_steps": TOTAL_UPDATES, "eval_every": CHECKPOINTS[0], "eval_policy_seed": POLICY_SEED,
                **FIXED_CONFIG, **GOAL_DEFAULTS}
    if variant.direct:
        expected["dir_gate_eta"] = 0.5
    if variant.run_id == "P2-P-E08":
        expected.update(prox_delta=0.3, cap=10.0, tau_min=0.5, wm_warmup=10_000)
    observed = {**GOAL_DEFAULTS, **config}
    issues = [f"config.{key} is {observed.get(key)!r}; expected {value!r}."
              for key, value in expected.items() if observed.get(key) != value]
    if config.get("chunk_wm", False) != variant.direct:
        issues.append(f"config.chunk_wm is {config.get('chunk_wm', False)!r}; expected {variant.direct!r}.")
    if saved.get("run_id") != source_id:
        issues.append(f"run_id is {saved.get('run_id')!r}; expected {source_id!r}.")
    if origin == "phase2_stage_c" and (saved.get("phase"), saved.get("stage")) != (2, "C"):
        issues.append("Expected phase 2 stage C provenance.")
    records = saved.get("evaluations", [])
    if not isinstance(records, list):
        issues.append("Evaluations must be a list.")
        records = []
    seen = set()
    for record in records:
        try:
            measured = checkpoint(record)
        except ValueError as error:
            issues.append(str(error))
            continue
        if measured["step"] in seen:
            issues.append(f"Duplicate checkpoint {measured['step']}.")
            continue
        seen.add(measured["step"])
        run["evaluations"].append(measured)

    if source_status == "OK":
        if saved.get("updates") != TOTAL_UPDATES:
            issues.append(f"updates is {saved.get('updates')!r}; expected {TOTAL_UPDATES}.")
        if tuple(row["step"] for row in run["evaluations"]) != CHECKPOINTS:
            issues.append(f"Expected exactly the six checkpoints {CHECKPOINTS} in order.")
        try:
            final = checkpoint(saved.get("final"))
        except ValueError as error:
            issues.append(f"Invalid final evaluation: {error}")
        else:
            if not run["evaluations"] or final != run["evaluations"][-1] or final["step"] != TOTAL_UPDATES:
                issues.append("Final evaluation differs from the recorded 150,000-update checkpoint.")
        if not issues:
            run.update(status="OK", final=final, early=run["evaluations"][0],
                       mean_checkpoint_success_rate=fmean(row["success_rate"] for row in run["evaluations"]),
                       comparison_config={key: config.get(key, default) for key, default in SHARED_CONFIG.items()})
    if run["status"] != "OK":
        status = source_status if isinstance(source_status, str) and source_status and source_status != "OK" else "Invalid"
        run.update(status=status, issues=issues)
    return run


def group_runs(root, variant):
    runs = [read_run(root, variant, seed) for seed in SEEDS]
    complete = [run for run in runs if run["status"] == "OK"]
    return {"horizon": variant.horizon, "algorithm": variant.algorithm, "label": variant.label,
            "runs": runs, "completed_seeds": [run["seed"] for run in complete],
            "mean_final_success_rate": fmean(run["final"]["success_rate"] for run in complete) if complete else None}


def compare_pair(groups, horizon, baseline_id):
    direct_id = f"P2-P-WM{horizon}"
    wm = {run["seed"]: run for run in groups[direct_id]["runs"]}
    baseline = {run["seed"]: run for run in groups[baseline_id]["runs"]}
    pairs, excluded = [], []
    for seed in SEEDS:
        direct_run, baseline_run = wm[seed], baseline[seed]
        if direct_run["status"] != "OK" or baseline_run["status"] != "OK":
            excluded.append({"seed": seed, "direct_status": direct_run["status"],
                             "baseline_status": baseline_run["status"]})
            continue
        different = [key for key in SHARED_CONFIG
                     if direct_run["comparison_config"][key] != baseline_run["comparison_config"][key]]
        if different:
            excluded.append({"seed": seed, "config_mismatch": different})
            continue
        counts = {point: {"direct": direct_run[point]["success_count"],
                          "baseline": baseline_run[point]["success_count"]} for point in ("early", "final")}
        differences = {point: count["direct"] - count["baseline"] for point, count in counts.items()}
        pairs.append({"seed": seed, "baseline_origin": baseline_run["origin"],
                      "success_counts": counts, "success_count_difference": differences,
                      "success_percentage_point_difference": {point: 100 * delta / EPISODES
                                                               for point, delta in differences.items()}})
    return {"horizon": horizon, "direct": direct_id, "baseline": baseline_id,
            "complete": len(pairs) == len(SEEDS), "pairs": pairs, "excluded_seeds": excluded,
            "mean_final_percentage_point_difference": (
                fmean(pair["success_percentage_point_difference"]["final"] for pair in pairs) if pairs else None
            )}


def build_summary(root):
    groups = {variant.run_id: group_runs(root, variant) for variant in VARIANTS}
    all_runs = [run for group in groups.values() for run in group["runs"]]
    historical = groups["P2-P-E08"]["runs"][0]
    new_status_counts = dict(sorted(Counter(run["status"] for run in all_runs
                                           if run["origin"] == "phase2_stage_c").items()))
    comparisons = [compare_pair(groups, horizon, f"P2-P-{name}{horizon}")
                   for horizon in (4, 8) for name in ("FQL", "QF3")]
    comparisons.append(compare_pair(groups, 8, "P2-P-E08"))
    complete = all(run["status"] == "OK" for run in all_runs) and all(pair["complete"] for pair in comparisons)
    return {"phase": 2, "stage": "C", "task": TASK, "status": "complete" if complete else "partial",
            "protocol": {"total_updates": TOTAL_UPDATES, "checkpoint_steps": CHECKPOINTS,
                         "eval_episodes_per_checkpoint": EPISODES, "eval_policy_seed": POLICY_SEED,
                         "training_seeds": SEEDS, **FIXED_CONFIG, **GOAL_DEFAULTS},
            "progress": {"expected_new_runs": len(all_runs) - 1, "new_status_counts": new_status_counts,
                         "historical_e08_seed0_status": historical["status"]},
            "groups": groups, "paired_comparisons": comparisons,
            "notes": ["Differences are descriptive and use available complete, configuration-matched seed pairs.",
                      "Original E08 seed 0 is a Phase 1 historical run. E08 seeds 1 and 2 use the original method in Stage C.",
                      "Saved results record counts and schedule, while the per-episode seed list lives in the frozen evaluator."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.root / args.output
    summary = build_summary(args.root)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as stream:
        stream.write(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    Path(stream.name).replace(output)
    print(f"{summary['status']}: {output}")


if __name__ == "__main__":
    main()
