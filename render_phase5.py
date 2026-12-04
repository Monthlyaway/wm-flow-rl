"""Render the unified Phase 5 results above the exact prior experiment log."""

import argparse
from dataclasses import dataclass
from math import isclose, isfinite
from pathlib import Path
from statistics import median
import subprocess
from tempfile import NamedTemporaryFile

from render_phase3 import EPISODES, count_text, numeric, table
from render_phase4 import read_json


ARCHIVE_REVISION = "87836351754cadbb4894cf7c235b9598efab2e60"
RESULTS = Path("results/phase5")
SEEDS = (0, 1, 2)
HOST_A = "5090-edge-11"
HOST_B = "4090-edge-04"
GPU = {HOST_A: "NVIDIA GeForce RTX 5090", HOST_B: "NVIDIA GeForce RTX 4090 D"}
FQL, QF3, MAC, WM, HYBRID = "FQL4", "QF34", "MACRS16", "WM4-nogate", "HYB4"
METHODS = {
    FQL: "FQL", QF3: "Clipped QF3", MAC: "MAC-RS-16", WM: "WM4-nogate",
    HYBRID: "Hybrid WM-QF3 (resln, η=0.65)",
}
FORMAL_METHODS = (FQL, QF3, HYBRID)
ACTOR_ALGO = {FQL: "fql", QF3: "qf3_clipped", MAC: "wm_qf3", WM: "wm_qf3", HYBRID: "wm_qf3"}
DIAGNOSTICS = (
    ("Standardized H-step MSE", "wm_normalized_mse_Hstep"),
    ("Ensemble cosine p50", "ens_grad_cos_p50"),
    ("Mean Hybrid Weight w", "hybrid_weight_mean"),
    ("Effective WM/CFM", "actor_grad_ratio_effective"),
)
GRADIENT_DIAGNOSTICS = (
    ("Raw WM RMS", "hybrid_wm_rms_raw"),
    ("Raw QF3 RMS", "hybrid_qf3_rms_raw"),
    ("Effective hybrid/CFM", "hybrid_actor_grad_ratio_effective"),
)


@dataclass(frozen=True)
class Benchmark:
    task: str
    prefix: str
    group: str
    host: str
    updates: int

    def path(self, method, seed):
        return RESULTS / self.task / f"P5-{self.prefix}-{method}-s{seed}.json"


SCENE = Benchmark("scene-play-v0", "SC", "A1", HOST_A, 300000)
ANT = Benchmark("antmaze-medium-navigate-v0", "AM", "A2", HOST_A, 500000)
CUBE = Benchmark("cube-single-play-v0", "C", "A3", HOST_A, 150000)
POINT = Benchmark("pointmaze-medium-navigate-v0", "PM", "B1", HOST_B, 150000)
LARGE = Benchmark("pointmaze-large-navigate-v0", "PL", "B1", HOST_B, 150000)
PUZZLE = Benchmark("puzzle-3x3-play-v0", "PZ", "B2", HOST_B, 300000)
GIANT = Benchmark("pointmaze-giant-navigate-v0", "PG", "B3", HOST_B, 300000)
BENCHMARKS = (SCENE, ANT, CUBE, POINT, LARGE, PUZZLE, GIANT)


@dataclass(frozen=True)
class Source:
    pattern: str
    host: str
    seeds: tuple[int, ...] = SEEDS

    def path(self, seed):
        return Path(self.pattern.format(seed=seed))


def archive_source(phase, benchmark, prefix, host=None, seeds=SEEDS):
    return Source(f"results/phase{phase}/{benchmark.task}/{prefix}-s{{seed}}.json", host or benchmark.host, seeds)


HISTORICAL = {
    SCENE: {
        method: (archive_source(4, SCENE, f"P4-SC-{method}-300k", HOST_B, (0,)),)
        for method in (FQL, QF3, WM)
    },
    ANT: {
        method: (archive_source(4, ANT, f"P4-AM-{method}-500k"),)
        for method in (FQL, QF3, WM)
    },
    CUBE: {
        FQL: (Source(f"results/offline/{CUBE.task}/E01-chunk-s{{seed}}.json", HOST_A),),
        QF3: (Source("results/phase2/A/A-QF3-4-s0.json", HOST_A, (0,)),
              archive_source(3, CUBE, "P3-C-QF34", seeds=(1, 2))),
        WM: (archive_source(3, CUBE, "P3-C-WM4-nogate"),),
        MAC: (archive_source(4, CUBE, "P4-C-MACRS16", HOST_B),),
    },
    POINT: {
        FQL: (Source("results/phase2/C/P2-P-FQL4-s{seed}.json", HOST_A),),
        QF3: (Source("results/phase2/C/P2-P-QF34-s{seed}.json", HOST_A),),
        WM: (archive_source(3, POINT, "P3-PM-WM4-nogate"),),
        MAC: (archive_source(4, POINT, "P4-PM-MACRS16"),),
    },
    LARGE: {
        FQL: (archive_source(3, LARGE, "P3-PL-FQL4"),),
        QF3: (archive_source(3, LARGE, "P3-PL-QF34"),),
        WM: (archive_source(4, LARGE, "P4-PL-WM4-nogate"),),
    },
}


def episode_count(evaluation):
    rate = evaluation.get("success_rate")
    if evaluation.get("eval_episodes") != EPISODES or not isinstance(rate, (float, int)) or not 0 <= rate <= 1:
        return None
    count = round(rate * EPISODES)
    return count if isclose(rate, count / EPISODES, abs_tol=1e-6) else None


@dataclass(frozen=True)
class Record:
    path: Path
    data: dict
    archived_host: str | None = None

    @property
    def config(self):
        return self.data.get("config") or {}

    @property
    def host(self):
        return self.data.get("host") or (self.data.get("machine") or {}).get("alias") or self.archived_host

    @property
    def gpu(self):
        return self.data.get("gpu_model") or (self.data.get("machine") or {}).get("gpu") or GPU.get(self.archived_host)

    @property
    def final(self):
        return self.data.get("final") or {}

    @property
    def count(self):
        return episode_count(self.final)

    @property
    def best_count(self):
        points = (self.data.get("evaluations") or []) + [self.final]
        return max((count for entry in points if (count := episode_count(entry)) is not None), default=None)

    def diagnostic(self, updates):
        return next((item for item in reversed(self.data.get("diagnostics") or []) if item.get("updates") == updates), {})

    def link(self, label=None):
        return f"[{label or self.path.stem}]({self.path.as_posix()})"

    def protocol_errors(self, benchmark, method, seed):
        config = self.config
        checks = {
            "task": config.get("task") == benchmark.task,
            "seed": config.get("seed") == seed,
            "algorithm": config.get("algo") == ACTOR_ALGO[method],
            "update budget": config.get("total_steps") == self.final.get("updates") == benchmark.updates,
            "H=4": config.get("horizon") == 4,
            "batch 256": config.get("batch_size") == 256,
            "10 Euler steps": config.get("flow_steps") == 10,
            "full goal": config.get("goal_features") == "full" or (
                self.path.parts[:2] == ("results", "offline") and benchmark == CUBE and config.get("goal_dim") == 28
            ),
            "geometric relabeling": (self.data.get("dataset") or {}).get("goal_sampling") == "geometric_future_same_trajectory"
            and config.get("chunk_hit_fraction", 0.0) == 0.0,
            "50-episode count": self.count is not None,
        }
        if method == HYBRID:
            checks.update({
                "hybrid fallback": config.get("hybrid_qf3_fallback") is True,
                "resln": config.get("wm_arch") == "resln",
                "observation normalization": config.get("wm_obs_norm") is True,
                "η=0.65": config.get("dir_gate_eta") == 0.65,
                "direct chunk": config.get("chunk_wm") is True,
                "QF3 clipping and CFM weights": config.get("qf3_alpha") == 1.0 and config.get("qf3_lambda_cfm") == 0.5,
            })
        if method == MAC:
            checks["MAC-RS-16"] = config.get("eval_mode") == "mac_rs" and config.get("num_candidates") == 16
        if self.archived_host is None:
            checks["training host"] = self.host == benchmark.host and bool(self.gpu)
        return [name for name, valid in checks.items() if not valid]


def read_selected(root, archive_root):
    selected = {}
    for benchmark in BENCHMARKS:
        for method in METHODS:
            for seed in SEEDS:
                for source in HISTORICAL.get(benchmark, {}).get(method, ()):
                    if seed in source.seeds:
                        path = source.path(seed)
                        data = read_json(archive_root or root, path)
                        if data:
                            selected[benchmark, method, seed] = Record(path, data, source.host)
                        break
                else:
                    if method in FORMAL_METHODS:
                        path = benchmark.path(method, seed)
                        data = read_json(root, path)
                        if data:
                            selected[benchmark, method, seed] = Record(path, data)
    return selected


def accepted_counts(selected):
    return {key: record.count for key, record in selected.items()
            if record.data.get("status") == "OK" and not record.protocol_errors(*key)}


def percent(count, seeds):
    return 100 * count / (EPISODES * seeds)


def matches(counts, benchmark, method):
    return all((benchmark, method, seed) in counts for seed in SEEDS)


def aggregate(counts, benchmark, method):
    if matches(counts, benchmark, method):
        total = sum(counts[benchmark, method, seed] for seed in SEEDS)
        return f"{total}/{EPISODES * len(SEEDS)} ({percent(total, len(SEEDS)):.1f}%)"
    return None


def paired_delta(counts, benchmark, reference, seeds):
    changes = []
    for seed in seeds:
        hybrid = counts.get((benchmark, HYBRID, seed))
        baseline = counts.get((benchmark, reference, seed))
        if hybrid is None or baseline is None:
            return None
        changes.append(hybrid - baseline)
    delta = sum(changes)
    return f"{delta:+d}/{EPISODES * len(seeds)} ({percent(delta, len(seeds)):+.1f} pp)"


def main_table(counts):
    rows = []
    for benchmark in BENCHMARKS:
        if all(matches(counts, benchmark, method) for method in FORMAL_METHODS):
            rows.append((benchmark.task, f"{benchmark.updates:,}",
                         *(aggregate(counts, benchmark, method) for method in METHODS)))
    lines = ["### Unified ICML main table", "",
             "Each cell reports final successes across seeds 0, 1 and 2 (150 episodes). A dash indicates that the arm lacks three qualifying seeds.", ""]
    if rows:
        lines += table(("Task", "Updates per seed", *METHODS.values()), rows)
    else:
        lines += ["The main table will populate as tasks reach three qualifying seeds for FQL, Clipped QF3 and Hybrid WM-QF3."]
    return lines


def score_cell(selected, counts, benchmark, method, seed):
    key = (benchmark, method, seed)
    record = selected.get(key)
    if record is None:
        return None
    score = count_text(counts.get(key))
    label = score or ("Protocol mismatch" if record.data.get("status") == "OK" else record.data.get("status", "Incomplete"))
    host = record.host or "Host unrecorded"
    return f"{record.link(label)} · {host}"


def paired_results(selected, counts):
    rows = []
    for benchmark in BENCHMARKS:
        for seed in SEEDS:
            scores = tuple(score_cell(selected, counts, benchmark, method, seed) for method in METHODS)
            if any(score is not None for score in scores):
                rows.append((benchmark.task, seed, *scores,
                             *(paired_delta(counts, benchmark, method, (seed,)) for method in (FQL, QF3, WM))))
    references = (FQL, QF3, WM)
    headers = tuple(f"Δ vs {METHODS[method]}" for method in references)
    lines = ["", "### Seed-matched results and paired deltas", "",
             "Deltas subtract the reference from Hybrid WM-QF3 at the same seed and budget. Scene FQL and Clipped QF3 reuse their RTX 4090 D seed-0 archive with the new RTX 5090 results. For PointMaze Medium, Phase 2 FQL and Clipped QF3 ran on RTX 5090. Hybrid, WM4-nogate and MAC-RS-16 ran on RTX 4090 D. The Cube MAC-RS-16 reference also ran on RTX 4090 D. Training and evaluation timings across GPU models are hardware-dependent.", ""]
    aggregate_rows = [(benchmark.task, *(paired_delta(counts, benchmark, method, SEEDS) for method in references))
                      for benchmark in BENCHMARKS if matches(counts, benchmark, HYBRID)]
    if aggregate_rows:
        lines += [*table(("Task, three-seed pairs", *headers), aggregate_rows), ""]
    return lines + table(("Task", "Seed", *METHODS.values(), *headers), rows)


def metric_value(diagnostics, key):
    value = diagnostics.get(key)
    return value if isinstance(value, (float, int)) and isfinite(value) else None


def diagnostic_tables(selected, counts):
    rows, seed_rows = [], []
    for benchmark in BENCHMARKS:
        final_diagnostics = []
        available_seeds = []
        for seed in SEEDS:
            key = (benchmark, HYBRID, seed)
            if key not in counts:
                continue
            run = selected[key]
            diagnostics = run.diagnostic(benchmark.updates)
            available_seeds.append(seed)
            final_diagnostics.append(diagnostics)
            seed_rows.append((benchmark.task, seed, run.link(),
                              *(numeric(metric_value(diagnostics, key)) for _, key in (*DIAGNOSTICS, *GRADIENT_DIAGNOSTICS)),
                              paired_delta(counts, benchmark, QF3, (seed,))))
        if available_seeds:
            medians = []
            for _, field in DIAGNOSTICS:
                values = [metric_value(diagnostics, field) for diagnostics in final_diagnostics]
                medians.append(numeric(median(values)) if None not in values else None)
            rows.append((benchmark.task, ", ".join(map(str, available_seeds)), *medians,
                         paired_delta(counts, benchmark, QF3, tuple(available_seeds))))
    lines = ["", "### Diagnostic regime table", "",
             "For each listed task, metrics are medians across the shown seeds at the final update. Standardized H-step state MSE is dimensionless and uses the training-split observation standard deviation. Effective WM/CFM measures the weighted WM component against the weighted CFM gradient. Per-checkpoint diagnostics are preserved in the run traces.", "",
             *table(("Task", "Seeds", *(label for label, _ in DIAGNOSTICS), "Paired Δ vs QF3"), rows)]
    if seed_rows:
        lines += ["", "#### Final hybrid diagnostics by seed", "",
                  *table(("Task", "Seed", "Run", *(label for label, _ in (*DIAGNOSTICS, *GRADIENT_DIAGNOSTICS)),
                          "Paired Δ vs QF3"), seed_rows)]
    return lines


def antmaze_trajectory(selected, counts):
    rows = []
    for method in (WM, HYBRID):
        key = (ANT, method, 2)
        if key not in counts:
            continue
        record = selected[key]
        earlier = [(count, entry["updates"]) for entry in record.data.get("evaluations", [])
                   if entry.get("updates", ANT.updates) < ANT.updates and (count := episode_count(entry)) is not None]
        if earlier:
            peak, checkpoint = max(earlier, key=lambda best: best[0])
            final = counts[key]
            rows.append((record.link(METHODS[method]), f"{checkpoint:,}", count_text(peak), count_text(final), f"{final - peak:+d}/50"))
    return ["", "#### AntMaze Medium seed 2 late-training check", "",
            *table(("Arm", "Peak checkpoint", "Peak before 500k", "Final at 500k", "Final minus earlier peak"), rows)]


def artifact_link(root, path, label):
    return f"[{label}]({path.as_posix()})" if (root / path).is_file() else None


def verification_records(root):
    rows = []
    receipts = [
        ("Scene 2,000-update smoke", RESULTS / "preflight/scene-2000.json"),
        ("Inference parity", RESULTS / "preflight/inference-parity.json"),
        *((benchmark.task, RESULTS / "datasets" / f"{benchmark.task}.json") for benchmark in (SCENE, PUZZLE, GIANT)),
    ]
    for name, path in receipts:
        link = artifact_link(root, path, name)
        if link:
            data = read_json(root, path)
            rows.append((link, data.get("status"), numeric(data.get("wall_time_s"), ".3f"), data.get("reason") or data.get("error")))
    if not rows:
        return []
    return ["", "#### Preflight and official dataset receipts", "",
            *table(("Evidence", "Status", "Wall seconds", "Detail"), rows)]


def queue_status(root, selected, counts):
    decision_path = RESULTS / "queue-status.json"
    decisions = read_json(root, decision_path)
    rows = []
    for group in dict.fromkeys(benchmark.group for benchmark in BENCHMARKS):
        decision = decisions.get(group) or {}
        benchmarks = [benchmark for benchmark in BENCHMARKS if benchmark.group == group]
        rows.append((group, ", ".join(benchmark.task for benchmark in benchmarks), benchmarks[0].host,
                     decision.get("status"), decision.get("reason")))
    lines = ["", "### Execution and benchmark screens", "",
             *table(("Group", "Task", "Host", "Recorded status", "Decision"), rows)]
    link = artifact_link(root, decision_path, "Queue decisions and elapsed times")
    if link:
        lines += ["", link]
    lines += ["", "Puzzle seeds 1 and 2 are conditional on a seed-0 score of at least 10/50 from Clipped QF3 or Hybrid and a Queue B elapsed time under 180 minutes. Giant is a seed-0 screen conditional on B1 and B2 finishing within 180 minutes."]
    screen_rows = []
    for benchmark in (PUZZLE, GIANT):
        score = [score_cell(selected, counts, benchmark, method, 0) for method in FORMAL_METHODS]
        if any(value is not None for value in score):
            screen_rows.append((benchmark.task, f"{benchmark.updates:,}", *score))
    if screen_rows:
        lines += ["", *table(("Seed-0 screen", "Updates", *(METHODS[method] for method in FORMAL_METHODS)), screen_rows)]
    return lines


def run_records(root, selected):
    rows, failures = [], []
    selected_by_path = {record.path: key for key, record in selected.items()}
    paths = set((root / RESULTS).glob("*/*.json")) | set((root / RESULTS).glob("*/attempts/*.json"))
    for target in sorted(paths):
        path = target.relative_to(root)
        data = read_json(root, path)
        if not data.get("run_id"):
            continue
        run = Record(path, data)
        key = selected_by_path.get(path)
        detail = data.get("error") or data.get("reason")
        status = data.get("status")
        if key is not None and status == "OK" and (errors := run.protocol_errors(*key)):
            status = "Protocol mismatch"
            detail = ", ".join(errors)
        trace = artifact_link(root, path.with_suffix(".jsonl"), "JSONL")
        rows.append((data.get("group"), run.config.get("task", path.parts[2]), run.config.get("seed"), run.link(),
                     status, run.host, run.gpu, data.get("git_hash"), data.get("updates", run.final.get("updates")),
                     count_text(run.count), count_text(run.best_count), numeric(run.final.get("eval_wall_time_s"), ".3f"),
                     numeric(data.get("wall_time_s"), ".3f"), trace))
        if status != "OK" or detail:
            failures.append((run.link(), status, detail, trace))
    lines = ["", "### Phase 5 run records", "",
             *table(("Group", "Task", "Seed", "JSON run record", "Status", "Host", "GPU", "Git", "Updates", "Final", "Best",
                     "Final eval seconds", "Run wall seconds", "Trace"), rows)]
    if failures:
        lines += ["", "#### Run issues", "", *table(("Run", "Status", "Detail", "Trace"), failures)]
    return lines


def render(root, archive_root=None):
    selected = read_selected(root, archive_root)
    counts = accepted_counts(selected)
    lines = ["## Phase 5 Summary Table", "",
             "The protocol uses official OGBench full goal features and pure geometric relabeling, H=4, batch size 256, ten Euler steps and the frozen 50-episode evaluator. Hybrid uses the same resln world model, observation normalization and η=0.65 across tasks.", "",
             *main_table(counts), *paired_results(selected, counts), *diagnostic_tables(selected, counts),
             *antmaze_trajectory(selected, counts), *queue_status(root, selected, counts), *verification_records(root),
             *run_records(root, selected), ""]
    archive = subprocess.check_output(["git", "show", f"{ARCHIVE_REVISION}:EXPERIMENT_LOG.md"], cwd=archive_root or root)
    title, separator, previous = archive.partition(b"\n\n")
    if not separator or not previous.startswith(b"## Phase 4 Summary Table"):
        raise ValueError(f"Unexpected Phase 4 log structure at {ARCHIVE_REVISION}.")
    return title + separator + ("\n".join(lines) + "\n").encode("utf-8") + previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--archive-root", type=Path, help="Git checkout with the historical log and evidence")
    parser.add_argument("--output", type=Path, help="Write a preview instead of updating EXPERIMENT_LOG.md")
    args = parser.parse_args()
    output = args.output or args.root / "EXPERIMENT_LOG.md"
    content = render(args.root, args.archive_root)
    with NamedTemporaryFile(mode="wb", prefix=f".{output.name}.", dir=output.parent, delete=False) as temporary:
        temporary.write(content)
        path = Path(temporary.name)
    path.replace(output)


if __name__ == "__main__":
    main()
