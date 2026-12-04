"""Refresh the Phase 2 handoff while preserving the committed Phase 1 report."""

import json
from pathlib import Path
import subprocess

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


def main():
    root = Path(__file__).resolve().parent
    base = root / "results" / "phase2"
    status_path = base / "status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    lines = ["# WM-QF3 experiment log", "", "## Phase 2 Summary Table", "",
             status.get("summary", "Stage A is isolating the Cube H=4 flow policy."),
             "", "Each checkpoint uses the frozen 50-episode evaluation. Phase 1 Section 5 is historical.",
             "", *table(("Stage", "Run", "Task", "H", "Seed", "Goal features", "Hindsight sampler",
                        "Updates", "Final success", "Best success",
                        "Wall seconds", "Peak GB", "Git source", "Status"))]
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
