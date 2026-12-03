"""Render the living experiment log from committed or locally saved JSON."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import statistics
import subprocess
import tempfile


RUN_NAME = re.compile(r"(?P<id>E0[1-8])-s(?P<seed>\d+)(?:-.+)?$")
RUN_IDS = tuple(f"E{i:02}" for i in range(1, 9))
PRIMARY_TASK = "cube-single-play-v0"
SHARED_CONFIG = (
    "total_steps", "warmup", "eval_every", "batch_size", "hidden_dim", "lr", "gamma",
    "target_tau", "random_action_prob", "flow_steps", "eval_policy_seed", "replay_capacity",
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


def load_runs(root):
    runs = []
    for path in sorted((root / "results").glob("*/*.json")):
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
        "- Pure online off-policy training with native sparse rewards, goal-conditioned state observations, "
        "no offline dataset and no reward relabeling. Each checkpoint evaluates the same 50 episodes, "
        "stratified over the five benchmark goals. [OGBench protocol](https://github.com/seohongpark/ogbench#usage-for-offline-goal-conditioned-rl)",
        "- The replay split holds out complete episodes. Primitive model and critic batches include terminal "
        "transitions, and actor chunk batches stay within episode boundaries.",
        f"- Repository HEAD at report generation `{head}`. The log's own subsequent commit is "
        "outside this snapshot. The run rows use the hashes captured by training.",
    ]
    for task in dict.fromkeys(run.task for run in runs):
        budgets = sorted({run.config["total_steps"] for run in runs
                          if run.task == task and run.config.get("total_steps") is not None})
        if budgets:
            lines.append(f"- `{task}` budget per run in environment steps " + ", ".join(map(str, budgets)) + ".")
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
        lines.append(row(
            run.link, run.data.get("git_hash"), run.task, f"{show(algorithm)} ({', '.join(terms)})", run.seed,
            f"{show(run.final.get('mean_return'))} / {show(run.final.get('success_rate'))}",
            run.data.get("best_return"), f"{seconds / 60:.3f}" if seconds is not None else None,
            run.data.get("peak_vram_gb"), run.status,
        ))
    return lines + ["", "Wall time is converted from saved seconds and displayed to three decimal places. "
                    "Peak VRAM is PyTorch peak allocated memory in decimal GB. "
                    "Missing measurements are shown as `—`. Run links contain the raw values."]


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
    lines += ["", "`grad_sim_agreement` in the matrix reports the cosine between the world-model and critic "
              "gradients for the first action of each chunk. Norms are measured before filtering. Cap "
              "triggers are measured after proximity masking and before the flow-time gate."]
    probes = sorted((root / "results" / "direct-probes").glob("*.json"))
    if probes:
        lines += ["", "### Paired simulator perturbations", ""]
        lines += table(("Checkpoint", "Probe Git Hash", "Task", "Exact pairs", "Supported reward denominators",
                        "Nonzero realized reward contrasts", "Median reward ratio", "Median critic-tail ratio"))
        for path in probes:
            probe = read(path)
            reward = probe["reward_contrast_summary"]
            hybrid = probe["hybrid_contrast_summary"]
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


def render_observations(runs):
    lines = ["## 4. Key Observations & Anomalies", ""]
    for task in dict.fromkeys(run.task for run in runs):
        subset = [run for run in runs if run.task == task]
        completed = [run for run in subset if run.status == "OK"]
        finished = {run.run_id for run in completed if run.seed == 0}
        if task == PRIMARY_TASK:
            pending = [run_id for run_id in RUN_IDS if run_id not in finished]
            if pending:
                lines.append(f"- `{task}` seed-zero runs still lacking a completed result "
                             + ", ".join(pending) + ".")
            else:
                lines.append(f"- `{task}` seed-zero screening completed for E01–E08.")
        else:
            lines.append(f"- `{task}` follows up the baselines and up to two WM variants selected on Cube. "
                         "Completed seed-zero configurations " + (", ".join(sorted(finished)) or "—") + ".")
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
        h1a = [comparison(subset, "E05", baseline, SHARED_CONFIG) for baseline in ("E01", "E02")]
        lines.append(f"- `{task}` H1A. " + " ".join(h1a))
        lines.append(f"- `{task}` H1B. " + comparison(subset, "E07", "E05", SHARED_CONFIG + WM_CONFIG))
    if not runs:
        lines.append("- No main experiment JSON is present. H1A and H1B have yet to be measured.")
    lines += [
        "- Follow-up selection ranks the original WM configurations by final success and then best checkpoint "
        "return on Cube at seed zero. The declared tie order starts with E05 and E07.",
        "- H1A changes both the gradient source and the action representation. WM-QF3 uses a chunk policy, "
        "while the baseline runs use primitive-action policies. The paired results are preliminary screening evidence.",
        "- FQL uses the shared PyTorch backbone and minimum target Q in the pure online regime. "
        "[FQL paper](https://arxiv.org/abs/2502.02538)",
        "- E02 follows Gemini's endpoint-mask QF3 formula. Its critic receives the raw predicted endpoint, "
        "and the original paper queries a velocity-residual-clipped action. "
        "[QF3 paper, §3](https://qf3-rl.github.io/data/qf3.pdf#page=5)",
        "- The flow-time comparison changes both the time window and total guidance strength. It measures "
        "the effect of applying the gate in this implementation. Mode selection was not measured.",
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


def render_next(runs):
    lines = ["## 5. Recommended Next Actions for Tomorrow Morning", ""]
    if not runs:
        return lines + ["- Complete the seed-zero screen before interpreting either hypothesis."]
    complete = {run.run_id for run in runs if run.seed == 0 and run.status == "OK"
                and run.task == "cube-single-play-v0"}
    if complete != set(RUN_IDS):
        lines.append("- Complete the primary task's missing seed-zero runs and inspect exact failures before extending the matrix.")
    return lines + [
        "- If Cube stays at the sparse-reward floor, first test a common OGBench offline-to-online warm start "
        "for FQL, QF3 and the selected WM variants under the same frozen evaluation. Measure positive reward "
        "coverage in replay before scaling the run budget.",
        "- For a positive WM signal, add a horizon-matched actor control and the paper's clipped-query QF3 "
        "baseline before attributing the improvement to the model gradient. Match guidance strength when "
        "comparing flow-time gates and measure action-mode coverage directly.",
    ]


def report(root, head):
    runs = load_runs(root)
    sections = (
        ["# WM-QF3 experiment log"], render_system(root, head, runs), render_results(runs),
        render_diagnostics(root, runs), render_observations(runs), render_next(runs),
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
