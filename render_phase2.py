"""Refresh the Phase 2 handoff while preserving the committed Phase 1 report."""

import json
from pathlib import Path
import subprocess

from render_log import row, table


ARCHIVED_HEAD = "0ca07ea"


def main():
    root = Path(__file__).resolve().parent
    base = root / "results" / "phase2"
    status_path = base / "status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    lines = ["# WM-QF3 experiment log", "", "## Phase 2 Summary Table", "",
             status.get("summary", "Stage A is isolating the Cube H=4 flow policy."),
             "", "Each checkpoint uses the frozen 50-episode evaluation. Phase 1 Section 5 is historical.",
             "", *table(("Stage", "Run", "Task", "H", "Seed", "Updates", "Final success", "Best success",
                        "Wall seconds", "Peak GB", "Git source", "Status"))]
    runs = []
    for path in sorted(base.glob("[ABC]/*.json")):
        data = json.loads(path.read_text())
        config = data["config"]
        metrics = data.get("final") or {}
        name = f"[{path.stem}]({path.relative_to(root).as_posix()})"
        lines.append(row(data["stage"], name, config.get("task"), config.get("horizon"), config.get("seed"),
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
