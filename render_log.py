"""Render the living experiment log from committed or locally saved JSON."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import tempfile


RUN_NAME = re.compile(r"(?P<id>E0[1-8](?:-chunk)?)-s(?P<seed>\d+)(?:-.+)?$")
RUN_IDS = tuple(f"E{i:02}" for i in range(1, 9))
SHARED_CONFIG = (
    "total_steps", "warmup", "eval_every", "batch_size", "hidden_dim", "lr", "gamma",
    "target_tau", "random_action_prob", "flow_steps", "eval_policy_seed", "replay_capacity", "fast_update",
)
WM_CONFIG = ("horizon", "prox_delta", "cap", "lambda_wm", "wm_warmup")


def read(path):
    return json.loads(path.read_text())


def show(value):
    return "—" if value is None else str(value)


def row(*values):
    return "| " + " | ".join(show(v).replace("|", r"\|").replace("\n", " ") for v in values) + " |"


def table(headers):
    return [row(*headers), row(*(["---"] * len(headers)))]


@dataclass
class Run:
    path: str
    task: str
    run_id: str
    seed: int
    data: dict

    @property
    def name(self):
        return Path(self.path).stem

    @property
    def link(self):
        return f"[{self.name}]({self.path})"

    @property
    def config(self):
        return self.data.get("config", {})

    @property
    def status(self):
        return self.data.get("status", "Unknown")

    @property
    def final(self):
        return self.data.get("final") or {}

    @property
    def evaluations(self):
        return self.data.get("evaluations") or ([self.final] if self.final else [])


def load_runs(root, regime=None):
    runs = []
    directory = root / "results"
    if regime is not None:
        directory /= regime
    for path in sorted(directory.glob("*/*.json")):
        match = RUN_NAME.fullmatch(path.stem)
        if match is None or path.parent.name == "smoke":
            continue
        data = read(path)
        config = data.get("config", {})
        task = config.get("task", data.get("task", path.parent.name))
        seed = int(config.get("seed", data.get("seed", match["seed"])))
        runs.append(Run(path.relative_to(root).as_posix(), task, match["id"], seed, data))
    return sorted(runs, key=lambda run: (run.task, run.run_id, run.seed, run.name))


def render_system(root, head, runs):
    lines = ["## 1. System & Environment Summary", ""]
    system_path = root / "results" / "system.json"
    if system_path.exists():
        system = read(system_path)
        lines += [
            f"- Host `{show(system.get('host'))}`. GPU {show(system.get('gpu'))} with "
            f"{show(system.get('nvidia_smi_total_mib'))} MiB reported by `nvidia-smi`. [System probe](results/system.json)",
            f"- Python {show(system.get('python'))}, PyTorch {show(system.get('torch'))}, CUDA runtime "
            f"{show(system.get('cuda_runtime'))}, NVIDIA driver {show(system.get('cuda_driver'))}.",
        ]
        packages = system.get("packages", {})
        if packages:
            lines.append("- Packages " + ", ".join(f"`{name}=={version}`" for name, version in sorted(packages.items())) + ".")
    lines += [
        "- Offline OGBench uses the official train and validation splits and geometric future goals from the "
        "same trajectory. The relabeled reward is 1 on the task's native geometric success in the next "
        "state and 0 otherwise. Dense "
        "HalfCheetah uses native online rewards. The frozen harness evaluates 50 seeded episodes per "
        "checkpoint on either task. [OGBench protocol](https://github.com/seohongpark/ogbench#usage-for-offline-goal-conditioned-rl)",
        "- Offline chunk batches stay within physical episodes and the first relabeled goal hit. Dense "
        "online replay holds out complete episodes. The new actor, TD critic and bootstrap policy use the "
        "same action horizon within each variant.",
        f"- Repository HEAD at report generation `{head}`. The log's own subsequent commit is "
        "outside this snapshot. The run rows use the hashes captured by training.",
    ]
    if (root / "results" / "validation" / "offline-dataset.json").exists():
        lines.append("- The official Cube train and validation archives passed CRC and SHA-256 checks. "
                     "[Cube manifest](results/validation/offline-dataset.json)")
    if (root / "results" / "validation" / "pointmaze-offline-dataset.json").exists():
        lines.append("- The official PointMaze archives were downloaded on Mac, checksum-verified, and "
                     "uploaded to the server. [PointMaze manifest](results/validation/pointmaze-offline-dataset.json)")
    for task in dict.fromkeys(run.task for run in runs):
        budgets = sorted({run.config["total_steps"] for run in runs
                          if run.task == task and run.config.get("total_steps") is not None})
        if budgets:
            unit = "gradient updates" if any("/offline/" in run.path for run in runs if run.task == task) else "environment steps"
            lines.append(f"- `{task}` budget per run in {unit} " + ", ".join(map(str, budgets)) + ".")
    for path in sorted((root / "results" / "smoke").glob("*.json")):
        smoke = read(path)
        config = smoke.get("config", {})
        metrics = smoke.get("final") or smoke
        task = smoke.get("task", config.get("task", "unknown task"))
        relative = path.relative_to(root).as_posix()
        if metrics.get("eval_episodes") is not None:
            lines.append(f"- Smoke `{task}` over {metrics['eval_episodes']} episodes recorded mean return "
                         f"{show(metrics.get('mean_return'))} and success {show(metrics.get('success_rate'))}. "
                         f"[{path.stem}]({relative})")
        elif smoke.get("status") is not None:
            lines.append(f"- Smoke `{task}` recorded status `{smoke['status']}`. [{path.stem}]({relative})")
    return lines


def render_results(runs):
    lines = ["## 2. Master Results Table", ""] + table((
        "Run ID", "Git Hash", "Task", "Algo & Key Config", "Seed", "Final Return / Success", "Best Return",
        "Wall Time (min)", "Peak VRAM (GB)", "Status (OK/NaN/Timeout)",
    ))
    for run in runs:
        config = run.config
        algorithm = {"fql": "FQL", "qf3": "QF3", "wm_qf3": "WM-QF3"}.get(config.get("algo"), config.get("algo"))
        terms = [f"H={show(config.get('horizon'))}"]
        if algorithm in ("QF3", "WM-QF3"):
            terms.append(f"δ={show(config.get('prox_delta'))}")
        if algorithm == "WM-QF3":
            terms.extend(f"{label}={show(config.get(key))}" for label, key in (
                ("c", "cap"), ("τ min", "tau_min"), ("λ", "lambda_wm"), ("WM warmup", "wm_warmup"),
            ))
        seconds = run.data.get("wall_time_s")
        minutes = math.floor(seconds * 1000 / 60) / 1000 if seconds is not None else None
        lines.append(row(
            run.link, run.data.get("git_hash"), run.task, f"{show(algorithm)} ({', '.join(terms)})", run.seed,
            f"{show(run.final.get('mean_return'))} / {show(run.final.get('success_rate'))}",
            run.data.get("best_return"), f"{minutes:.3f}" if minutes is not None else None,
            run.data.get("peak_vram_gb"), run.status,
        ))
    return lines + ["", "Wall time is converted from saved seconds and truncated to three decimal places. "
                    "Peak VRAM is PyTorch peak allocated memory in decimal GB. "
                    "Missing measurements are shown as `—`. Run links contain the raw values."]


def render_followup(root):
    path = root / "results" / "validation" / "offline-follow-up.json"
    if not path.exists():
        return []
    summary = read(path)
    lines = ["### Final success by training seed", ""] + table((
        "Task", "Configuration", "Seed 0", "Seed 1", "Seed 2", "Seed 1–2 mean",
    ))

    def percent(value):
        return f"{value:.1%}" if value is not None else None

    for task in ("cube", "pointmaze"):
        for method, result in summary[task].items():
            rates = result["final_success_by_seed"]
            if not rates and not result["failed"]:
                continue
            lines.append(row(
                task, method, *(percent(rates.get(str(seed))) for seed in range(3)),
                percent(result["two_confirmatory_seeds_mean"]),
            ))
    lines += ["", "Training seeds 1 and 2 are the Cube follow-up after selection on seed 0. "
              "A single PointMaze seed is exploratory. [Raw summary](results/validation/offline-follow-up.json)"]
    if rescue := summary.get("lower_guidance"):
        lines += ["", f"The separate E05 reduced-guidance trial recorded status `{rescue['status']}`. "
                  f"Best and final success were {show(percent(rescue['trial_best']))} and "
                  f"{show(percent(rescue['trial_final']))}. The original E05 run recorded "
                  f"{show(percent(rescue['original_best']))} best and {show(percent(rescue['original_final']))} final."]
    return lines


def render_diagnostics(root, runs):
    lines = ["## 3. Diagnostic Signals Table", ""] + table((
        "Run ID", "wm_mse_1step", "wm_mse_Hstep", "grad_norm_p50 / p95 / max", "prox_keep_ratio",
        "cap_trigger_ratio", "grad_sim_agreement",
    ))
    for run in runs:
        for record in run.data.get("diagnostics") or ():
            checkpoint = f" at update {record['updates']}" if record.get("updates") is not None else ""
            lines.append(row(
                run.link + checkpoint, record.get("wm_mse_1step"), record.get("wm_mse_Hstep"),
                " / ".join(show(record.get(f"grad_norm_{name}")) for name in ("p50", "p95", "max")),
                record.get("prox_keep_ratio"), record.get("cap_trigger_ratio"), record.get("grad_sim_agreement"),
            ))
    lines += ["", "`grad_sim_agreement` in the new matrix reports the cosine between the world-model and critic "
              "gradients over the full action chunk. The archived runs used first-action gradients. "
              "Norms are measured before filtering. Cap "
              "triggers are measured after proximity masking and before the flow-time gate."]
    probes = sorted((root / "results" / "direct-probes").glob("*.json"))
    if probes:
        lines += ["", "### Paired simulator perturbations", ""]
        lines += table(("Checkpoint", "Probe Git Hash", "Task", "Exact pairs", "Supported reward denominators",
                        "Nonzero realized reward contrasts", "Median reward ratio", "Median critic-tail ratio"))
        pairs = 0
        nonzero = 0
        for path in probes:
            probe = read(path)
            reward = probe["reward_contrast_summary"]
            hybrid = probe["hybrid_contrast_summary"]
            pairs += reward["paired_states"]
            nonzero += reward["nonzero_realized_delta_states"]
            lines.append(row(
                f"[{path.stem}]({path.relative_to(root).as_posix()})", probe["probe_git_hash"], probe["task"],
                reward["paired_states"], reward["denominator_supported_states"],
                reward["nonzero_realized_delta_states"], reward["median_sim_to_model_delta_ratio"],
                hybrid["median_sim_to_model_delta_ratio"],
            ))
        lines += ["", "These checkpoint probes use independent simulator reset seeds and exact replayed initial "
                  "states. The primary ratio compares the sparse reward contrast between the WM direction and "
                  "a random direction with the model-predicted contrast. The critic-tail ratio adds learned "
                  "continuation values. A zero sparse contrast can reflect limited reward support over the chunk."]
        if pairs and not nonzero:
            lines.append(f"The observed sparse reward contrast was zero for all {pairs} paired states. "
                         "These perturbations provide no direct evidence about the gradient's effect on success.")
    return lines


def comparison(runs, left_id, right_id, keys):
    left = {run.seed: run for run in reversed(runs) if run.run_id == left_id and run.status == "OK"}
    right = {run.seed: run for run in reversed(runs) if run.run_id == right_id and run.status == "OK"}
    pairs = [(seed, left[seed], right[seed]) for seed in sorted(left.keys() & right.keys())
             if all(left[seed].config.get(key) == right[seed].config.get(key) for key in keys)]
    if not pairs:
        return f"`{left_id}` vs `{right_id}` has no configuration-matched completed seed pair."
    metric = "success_rate" if all(a.final.get("success_rate") is not None and b.final.get("success_rate") is not None
                                   for _, a, b in pairs) else "mean_return"
    measured = [(seed, a.final[metric] - b.final[metric]) for seed, a, b in pairs
                if a.final.get(metric) is not None and b.final.get(metric) is not None]
    if not measured:
        return f"`{left_id}` vs `{right_id}` has no paired final measurements."
    differences = ", ".join(f"seed {seed} {difference:+}" for seed, difference in measured)
    mean = statistics.fmean(difference for _, difference in measured)
    return f"`{left_id}` minus `{right_id}` final `{metric}` has paired mean difference {mean:+} ({differences})."


def render_observations(runs, *, archived=False):
    lines = ["## 4. Key Observations & Anomalies", ""]
    for task in dict.fromkeys(run.task for run in runs):
        subset = [run for run in runs if run.task == task]
        completed = [run for run in subset if run.status == "OK"]
        finished = {run.run_id for run in completed if run.seed == 0}
        if archived:
            pending = [run_id for run_id in RUN_IDS if run_id not in finished]
            if pending:
                lines.append(f"- The protocol pivot closed the archived `{task}` screen before completion of "
                             + ", ".join(pending) + ".")
            else:
                lines.append(f"- `{task}` seed-zero screening completed for E01–E08.")
        else:
            lines.append(f"- `{task}` completed seed-zero configurations "
                         + (", ".join(sorted(finished)) or "—") + ".")
        checkpoints = [entry for run in completed for entry in run.evaluations]
        if checkpoints and all(entry.get("success_rate") == 0 and entry.get("mean_return") == 0 for entry in checkpoints):
            lines.append(f"- Every saved checkpoint from completed `{task}` runs is at the zero-return and "
                         "zero-success floor, leaving learning performance inconclusive on that task.")
        if completed and all(run.data.get("completed_episode_successes") is not None for run in completed):
            episodes = [run.data.get("completed_training_episodes") for run in completed]
            episode_count = sum(episodes) if all(count is not None for count in episodes) else None
            successes = sum(run.data["completed_episode_successes"] for run in completed)
            lines.append(f"- Completed `{task}` runs recorded {successes} training episode successes "
                         f"across {show(episode_count)} completed training episodes.")
        baselines = ("E01", "E02") if archived else ("E01-chunk", "E02-chunk")
        h1a_keys = SHARED_CONFIG if archived else SHARED_CONFIG + ("horizon",)
        h1a = [comparison(subset, "E05", baseline, h1a_keys) for baseline in baselines]
        lines.append(f"- `{task}` H1A. " + " ".join(h1a))
        lines.append(f"- `{task}` H1B. " + comparison(subset, "E07", "E05", SHARED_CONFIG + WM_CONFIG))
    if not runs:
        lines.append("- No main experiment JSON is present. H1A and H1B have yet to be measured.")
    if archived:
        lines.append("- Archived E01 and E02 use primitive-action policies, so H1A changed both gradient "
                     "source and action representation in the previous protocol.")
    else:
        lines.append("- The sanity gate uses primitive FQL and QF3. The new H1A comparison uses the H=4 "
                     "baselines and matches the policy and critic horizon with E05.")
    lines += [
        "- FQL uses the shared PyTorch backbone and minimum target Q. "
        "[FQL paper](https://arxiv.org/abs/2502.02538)",
        "- E02 follows Gemini's endpoint-mask QF3 formula. Its critic receives the raw predicted endpoint, "
        "and the original paper queries a velocity-residual-clipped action. "
        "[QF3 paper, §3](https://qf3-rl.github.io/data/qf3.pdf#page=5)",
        "- The flow-time comparison changes both the time window and total guidance strength. It measures "
        "the effect of applying the gate in this implementation. A test of mode selection would require "
        "an action-diversity measurement.",
        "- WM-QF3 acts on the first action of each sampled chunk and replans at every environment step. "
        "The world model rolls out primitive transitions and the return tail uses a target critic with the "
        "terminal action held fixed. [MAC chunk model](https://openreview.net/forum?id=WXGb9unEHo)",
    ]
    failed = [run for run in runs if run.status != "OK"]
    if failed:
        lines += ["", "### Failed or interrupted runs", ""]
        for run in failed:
            lines.append(f"- `{run.task}` {run.link} recorded `{run.status}`.")
            error = run.data.get("error") or run.data.get("traceback")
            if error:
                message = error if isinstance(error, str) else json.dumps(error, ensure_ascii=False, indent=2)
                fence = "~" * max(3, 1 + max((len(match) for match in re.findall(r"~+", message)), default=0))
                lines += ["", fence, message.rstrip("\n"), fence, ""]
    curves = [run for run in runs if run.evaluations]
    if curves:
        lines += ["", "### Saved evaluation checkpoints", ""]
        for run in curves:
            points = ", ".join(
                f"{show(entry.get('step'))} → {show(entry.get('mean_return'))} / {show(entry.get('success_rate'))}"
                for entry in run.evaluations
            )
            lines.append(f"- `{run.task}` {run.link} at environment steps (return / success) {points}.")
    return lines


def render_next(root, runs):
    lines = ["## 5. Recommended Next Actions for Tomorrow Morning", ""]
    status_path = root / "results" / "protocol_status.json"
    if status_path.exists():
        decision = read(status_path)
        lines.extend(f"- {item}" for item in decision.get("next_steps", []))
    if not runs:
        lines.append("- Verify primitive FQL and QF3 on the official offline Cube dataset before running the WM matrix.")
    return lines + [
        "- Expand the two chunk baselines and top two WM configurations to seeds 1 and 2 after clear "
        "seed-zero separation. A dense fallback provides a control task with a learning signal.",
        "- Before attributing a positive WM result to guidance, add the paper's clipped-query QF3 baseline. "
        "Match guidance strength when comparing flow-time gates and measure action-mode coverage directly.",
    ]


def report(root, head):
    runs = load_runs(root, "offline") + load_runs(root, "dense")
    archived = load_runs(root)
    status_path = root / "results" / "protocol_status.json"
    status = read(status_path) if status_path.exists() else {}
    overview = ["# WM-QF3 experiment log"]
    if status.get("summary"):
        overview += ["", status["summary"] + " [Protocol record](results/protocol_status.json)"]
    if (root / "results" / "figures" / "cube-offline-curves.pdf").exists():
        overview += ["", "[Cube seed-zero learning curves](results/figures/cube-offline-curves.pdf)"]
    archive = ["## Archive", "", "Cube pure-online screening with a 20,000-environment-step budget."]
    archive += ["", "### Archived pure-online results", "", *render_results(archived)[2:]]
    archive += ["", "### Archived observations and failures", "", *render_observations(archived, archived=True)[2:]]
    results = render_results(runs)
    followup = render_followup(root)
    if followup:
        results[2:2] = [*followup, ""]
    sections = (
        overview, render_system(root, head, runs), results,
        render_diagnostics(root, runs), render_observations(runs), render_next(root, runs), archive,
    )
    return "\n\n".join("\n".join(section).rstrip() for section in sections) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root = args.root.resolve()
    head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root, text=True).strip()
    content = report(root, head)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, delete=False) as temporary:
        temporary.write(content)
    Path(temporary.name).replace(root / "EXPERIMENT_LOG.md")


if __name__ == "__main__":
    main()
