"""Refresh the Phase 2 handoff while preserving the committed Phase 1 report."""

import json
from pathlib import Path
import subprocess

from phase2_compare import build_summary
from render_log import row, table


ARCHIVED_HEAD = "0ca07ea"


def stage_a_details(base):
    analysis = base / "analysis"
    lines = []
    for filename, label in (
        ("cfm-ode-and-execution.json", "Pure CFM inference"),
        ("fql-teacher-execution.json", "FQL behavior teacher inference"),
        ("xyz-cfm-ode-and-execution.json", "Cube XYZ CFM inference"),
    ):
        path = analysis / filename
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        lines += ["", f"#### {label}", "",
                  *table(("Euler steps", "Execution", "Success", "Planned chunks", "Status"))]
        for item in data["results"]:
            lines.append(row(item["ode_steps"], item["execution"], item["success_rate"],
                             item["planned_chunks"], data["status"]))
    path = analysis / "historical-actor-norms.json"
    if path.exists():
        lines += ["", "#### Actor gradient norms on Phase 1 checkpoints", "",
                  *table(("Checkpoint", "WM", "CFM", "WM/CFM", "Effective WM/CFM"))]
        for entry in json.loads(path.read_text())["probes"]:
            values = entry["medians"]
            lines.append(row(Path(entry["checkpoint"]).stem, values["actor_grad_norm_wm"],
                             values["actor_grad_norm_cfm"], values["actor_grad_ratio"],
                             values["actor_grad_ratio_effective"]))
    return lines


def phase2_diagnostics(base, runs):
    entries = [(name, run["diagnostics"][-1]) for name, run in runs if run.get("diagnostics")]
    lines = []
    if entries:
        lines += ["", "#### Last held-out diagnostic batch", "", *table((
            "Run", "Update", "State MSE 1-step", "State MSE H-step", "Reward MSE H-step",
            "Action grad p50 / p95 / max", "Velocity keep", "Ensemble cosine p50",
            "Direction keep", "Mean direction weight", "WM/CFM actor norms", "Effective WM/CFM", "WM–critic cosine",
        ))]
        for name, d in entries:
            lines.append(row(
                name, d["updates"], d.get("wm_mse_1step"), d.get("wm_mse_Hstep"), d.get("wm_reward_mse_Hstep"),
                " / ".join(str(d.get(f"grad_norm_{key}")) for key in ("p50", "p95", "max")),
                d.get("velocity_keep_ratio", d.get("prox_keep_ratio")), d.get("ens_grad_cos_p50"),
                d.get("dir_gate_keep_ratio"), d.get("dir_gate_mean_weight"),
                d.get("actor_grad_ratio"), d.get("actor_grad_ratio_effective"), d.get("grad_sim_agreement"),
            ))
    probes = sorted((base / "probes").glob("*.json"))
    if probes:
        lines += ["", "#### Paired simulator perturbations", "", *table((
            "Probe", "Exact pairs", "Nonzero sparse reward contrasts", "Sparse reward ratio median",
            "Critic-tail ratio median", "Critic-tail + / 0 / −", "Critic-tail denominator support",
        ))]
        for path in probes:
            d = json.loads(path.read_text())
            reward, hybrid = d["reward_contrast_summary"], d["hybrid_contrast_summary"]
            positive = hybrid["positive_realized_delta_states"]
            negative = hybrid["negative_realized_delta_states"]
            zero = hybrid["paired_states"] - positive - negative
            lines.append(row(
                f"[{path.stem}](results/phase2/probes/{path.name})", reward["paired_states"],
                reward["nonzero_realized_delta_states"], reward["median_sim_to_model_delta_ratio"],
                hybrid["median_sim_to_model_delta_ratio"], f"{positive} / {zero} / {negative}",
                hybrid["denominator_supported_states"],
            ))
        lines += ["", "The critic-tail ratio adds a learned continuation value on the simulator and model endpoints. "
                  "The sparse-reward column identifies effects measured directly from the simulator reward. "
                  "The perturbation uses the raw mean gradient; gate-positive and zero-weight strata are descriptive."]
    return lines


def pointmaze_details(root):
    summary = build_summary(root)
    progress = summary["progress"]
    done = progress["new_status_counts"].get("OK", 0)
    lines = ["", "### PointMaze matched-horizon verification", "",
             f"{done} / {progress['expected_new_runs']} new Stage C runs verified.", "",
             *table(("Configuration", "H", "Seed 0", "Seed 1", "Seed 2", "Final total", "25k total"))]
    groups = summary["groups"]
    order = ("P2-P-FQL4", "P2-P-QF34", "P2-P-WM4", "P2-P-FQL8", "P2-P-QF38", "P2-P-WM8", "P2-P-E08")
    for run_id in order:
        group = groups[run_id]
        finished = [run for run in group["runs"] if run["status"] == "OK"]
        per_seed = {
            run["seed"]: f"{run['final']['success_count']}/50"
            + (" (Phase 1)" if run["origin"] == "phase1_historical" else "")
            for run in finished
        }
        totals = [f"{sum(run[point]['success_count'] for run in finished)}/{50 * len(finished)}" if finished else None
                  for point in ("final", "early")]
        lines.append(row(group["label"], group["horizon"], *(per_seed.get(seed) for seed in range(3)), *totals))
    lines += ["", "Counts are successful episodes in the corresponding frozen evaluations.",
              "", "#### Direct WM minus comparator at the final checkpoint", "",
              *table(("H", "Comparator", "Seed 0", "Seed 1", "Seed 2", "Paired success-count difference"))]
    for comparison in summary["paired_comparisons"]:
        deltas = {pair["seed"]: pair["success_count_difference"]["final"] for pair in comparison["pairs"]}
        lines.append(row(
            comparison["horizon"], groups[comparison["baseline"]]["label"],
            *(f"{deltas[seed]:+d}" if seed in deltas else None for seed in range(3)),
            f"{sum(deltas.values()):+d}/{50 * len(deltas)}" if deltas else None,
        ))
    lines += ["", "Stage C horizon-matched comparisons are descriptive. The legacy E08 comparison "
              "also changes the model and policy-gradient scheme."]
    return lines


def main():
    root = Path(__file__).resolve().parent
    base = root / "results" / "phase2"
    status_path = base / "status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    lines = ["# WM-QF3 experiment log", "", "## Phase 2 Summary Table", "",
             status.get("summary", "Stage A is isolating the Cube H=4 flow policy."),
             "", "Each checkpoint uses the frozen 50-episode evaluation. Phase 1 Section 5 is historical."]
    if status.get("stage") in ("C", "complete"):
        lines.extend(pointmaze_details(root))
    lines += ["", "### Run records", "", *table((
        "Stage", "Run", "Task", "H", "Seed", "Goal features", "Hindsight sampler", "Updates", "Final success",
        "Best success", "Wall seconds", "Peak GB", "Git source", "Status",
    ))]
    runs = []
    for path in sorted(base.glob("[ABC]/*.json")):
        data = json.loads(path.read_text())
        config = data["config"]
        metrics = data.get("final") or {}
        name = f"[{path.stem}]({path.relative_to(root).as_posix()})"
        sampler = "geometric"
        if fraction := config.get("chunk_hit_fraction"):
            sampler += f" + {fraction} success stratum"
        lines.append(row(data["stage"], name, config.get("task"), config.get("horizon"), config.get("seed"),
                         config.get("goal_features", "full"), sampler,
                         data.get("updates"), metrics.get("success_rate"), data.get("best_return"),
                         data.get("wall_time_s"), data.get("peak_vram_gb"), data["git_hash"], data["status"]))
        runs.append((name, data))
    lines += ["", "### Phase 2 checkpoints and diagnostics", ""]
    for name, run in runs:
        points = ", ".join(f"{item['updates']} → {item.get('success_rate')}" for item in run["evaluations"])
        if points:
            lines.append(f"- {name} {points}.")
        if run.get("error"):
            lines += ["", f"{name} recorded the following error.", "", "~~~", run["error"], "~~~", ""]
    for folder in ("analysis", "probes"):
        for path in sorted((base / folder).glob("*.json")):
            lines.append(f"- [{path.stem}]({path.relative_to(root).as_posix()})")
    lines.extend(stage_a_details(base))
    lines.extend(phase2_diagnostics(base, runs))
    lines += ["", "### Phase 2 interpretation", ""]
    lines.extend(f"- {item}" for item in status.get("observations", []))
    archive = subprocess.check_output(["git", "show", f"{ARCHIVED_HEAD}:EXPERIMENT_LOG.md"], cwd=root, text=True)
    archive = "\n".join("##" + line if line.startswith("#") else line for line in archive.splitlines())
    lines += ["", "## Phase 1 Archive", "", archive, ""]
    temp = root / ".experiment-log-phase2.tmp"
    temp.write_text("\n".join(lines))
    temp.replace(root / "EXPERIMENT_LOG.md")


if __name__ == "__main__":
    main()
