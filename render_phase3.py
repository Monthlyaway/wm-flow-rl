"""Render the Phase 3 results above the exact Phase 2 and Phase 1 archive."""

import argparse
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
from statistics import median
import subprocess
from tempfile import NamedTemporaryFile


ARCHIVE_REVISION = "a233ea9"
RESULTS = Path("results", "phase3")
CUDA_5090 = "5090-edge-11"
CUDA_4090 = "4090-edge-04"
EPISODES = 50
SEEDS = (0, 1, 2)
CUBE = "cube-single-play-v0"
POINT = "pointmaze-medium-navigate-v0"
LARGE = "pointmaze-large-navigate-v0"
ANT = "antmaze-medium-navigate-v0"
DOUBLE = "cube-double-play-v0"
FQL = "FQL"
QF3 = "Clipped QF3"
GATE_OFF = "Direct-Chunk WM-QF3, gate off"
GATE_ON = "Direct-Chunk WM-QF3, gate η = 0.5"
DIAGNOSTICS = (
    ("State MSE H-step", "wm_mse_Hstep"),
    ("Reward MSE H-step", "wm_reward_mse_Hstep"),
    ("Ensemble cosine p50", "ens_grad_cos_p50"),
    ("Direction keep", "dir_gate_keep_ratio"),
    ("Effective WM/CFM", "actor_grad_ratio_effective"),
    ("WM–critic cosine", "grad_sim_agreement"),
)


@dataclass(frozen=True)
class Arm:
    task: str
    method: str
    queue: str
    host: str
    prefix: str
    seeds: tuple[int, ...]
    historical_pattern: str = ""
    historical_seeds: tuple[int, ...] = ()

    def source(self, seed):
        if seed in self.historical_seeds:
            return Path(self.historical_pattern.format(seed=seed))
        return RESULTS / self.task / f"{self.prefix}-s{seed}.json"


@dataclass
class Record:
    path: Path
    data: dict
    planned_host: str = ""
    archive: str = ""

    @property
    def host(self):
        machine = self.data.get("machine") or {}
        return self.data.get("host") or machine.get("alias") or self.planned_host

    @property
    def gpu(self):
        machine = self.data.get("machine") or {}
        gpu_model = self.data.get("gpu_model") or machine.get("gpu")
        return gpu_model or ("NVIDIA GeForce RTX 5090" if self.archive else None)

    @property
    def status(self):
        return self.data.get("status")

    @property
    def final_count(self):
        final = self.data.get("final") or {}
        return as_count(final.get("success_rate"))

    @property
    def best_count(self):
        rates = [point["success_rate"] for point in self.data.get("evaluations", [])
                 if point.get("success_rate") is not None and isfinite(point["success_rate"])]
        return as_count(max(rates)) if rates else as_count(self.data.get("best_return"))

    @property
    def diagnostics(self):
        entries = self.data.get("diagnostics") or []
        return entries[-1] if entries else {}

    @property
    def win_count(self):
        return self.final_count if self.status == "OK" else None

    def source_link(self, label=None):
        return f"[{label or self.path.stem}]({self.path.as_posix()})"


CUBE_ARMS = (
    Arm(CUBE, FQL, "Phase 1", CUDA_5090, "", SEEDS,
        f"results/offline/{CUBE}/E01-chunk-s{{seed}}.json", SEEDS),
    Arm(CUBE, QF3, "A1", CUDA_5090, "P3-C-QF34", SEEDS, "results/phase2/A/A-QF3-4-s0.json", (0,)),
    Arm(CUBE, GATE_OFF, "A1", CUDA_5090, "P3-C-WM4-nogate", SEEDS),
    Arm(CUBE, GATE_ON, "A1", CUDA_5090, "P3-C-WM4-gate", SEEDS),
)
POINT_ARMS = (
    Arm(POINT, FQL, "Phase 2", CUDA_5090, "", SEEDS, "results/phase2/C/P2-P-FQL4-s{seed}.json", SEEDS),
    Arm(POINT, QF3, "Phase 2", CUDA_5090, "", SEEDS, "results/phase2/C/P2-P-QF34-s{seed}.json", SEEDS),
    Arm(POINT, GATE_OFF, "B1", CUDA_4090, "P3-PM-WM4-nogate", SEEDS),
    Arm(POINT, GATE_ON, "Phase 2", CUDA_5090, "", SEEDS, "results/phase2/C/P2-P-WM4-s{seed}.json", SEEDS),
)
HARD_TASKS = ((LARGE, "PL", "B2", CUDA_4090), (ANT, "AM", "A2", CUDA_5090), (DOUBLE, "CD", "A2", CUDA_5090))
HARD_ARMS = tuple(
    tuple(Arm(task, method, queue, host, f"P3-{prefix}-{suffix}", (0,))
          for suffix, method in (("FQL4", FQL), ("QF34", QF3), ("WM4", GATE_ON)))
    for task, prefix, queue, host in HARD_TASKS
)
SCALE_ARMS = (
    Arm(POINT, "Phase 2 unnormalized", "Phase 2", CUDA_5090, "", (0,), "results/phase2/C/P2-P-WM8-s0.json", (0,)),
    Arm(POINT, "Batch-RMS normalization", "B3", CUDA_4090, "P3-PM-WM8-norm", (0,)),
    Arm(CUBE, "Batch-RMS normalization", "B3", CUDA_4090, "P3-C-WM8-norm", (0,)),
)
ARMS = (*CUBE_ARMS, *POINT_ARMS, *(arm for arms in HARD_ARMS for arm in arms), *SCALE_ARMS)


def read_json(root, source):
    path = root / source
    return json.loads(path.read_text()) if path.exists() else {}


def get_record(root, arm, seed):
    source = arm.source(seed)
    archive = ""
    if seed in arm.historical_seeds:
        archive = "Phase 2" if source.parts[1] == "phase2" else "Phase 1"
    return Record(source, read_json(root, source), arm.host, archive)


def as_count(rate):
    return round(rate * EPISODES) if rate is not None and isfinite(rate) else None


def count_text(count):
    return f"{count}/{EPISODES}" if count is not None else None


def numeric(value, precision=".5g"):
    return format(value, precision) if value is not None else None


def table(headers, rows):
    def line(values):
        entries = ["—" if value is None else str(value) for value in values]
        return "| " + " | ".join(value.replace("|", r"\|").replace("\n", " ") for value in entries) + " |"

    return [line(headers), line(["---"] * len(headers)), *(line(values) for values in rows)]


def score_cell(record, skipped=False):
    if not record.status:
        return "Skipped" if skipped else "Pending"
    label = count_text(record.win_count) or record.status
    origin = f" ({record.archive})" if record.archive else ""
    return f"{record.source_link(label)}{origin}"


def score_arms(root, arms, title, seeds=SEEDS):
    rows = []
    for arm in arms:
        records = [get_record(root, arm, seed) for seed in seeds]
        counts = [record.win_count for record in records if record.win_count is not None]
        total = f"{sum(counts)}/{EPISODES * len(counts)}" if counts else None
        row = (arm.method, arm.host, *(score_cell(record) for record in records), total)
        rows.append(row)
    headers = ("Method", "Host", *(f"Seed {seed}" for seed in seeds), "Final successes")
    return ["", f"### {title}", "", *table(headers, rows)]


def paired_differences(root, pairs):
    rows = []
    for method, comparator in pairs:
        deltas = []
        for seed in method.seeds:
            use = get_record(root, method, seed)
            ref = get_record(root, comparator, seed)
            current, control = use.win_count, ref.win_count
            deltas.append(current - control if current is not None and control is not None else None)
        present = [value for value in deltas if value is not None]
        if present:
            total = f"{sum(present):+d}/{EPISODES * len(present)}"
            rows.append((method.method, comparator.method, *(f"{x:+d}" if x is not None else None for x in deltas), total))
    headers = ("Method", "Comparator", "Seed 0 Δ", "Seed 1 Δ", "Seed 2 Δ", "Paired total Δ")
    return ["", *table(headers, rows)] if rows else []


def hard_screen(root, datasets):
    rows = []
    for arms in HARD_ARMS:
        task, queue, host = arms[0].task, arms[0].queue, arms[0].host
        skipped = datasets[task].get("status") == "skipped"
        records = [get_record(root, arm, 0) for arm in arms]
        rows.append((task, queue, host, *(score_cell(record, skipped) for record in records)))
    headers = ("Task", "Group", "Host", FQL, QF3, GATE_ON)
    return ["", "### Hard OGBench generalization screen, seed 0 and H=4", "", *table(headers, rows)]


def dataset_details(datasets):
    rows = []
    for task, data in datasets.items():
        status = "Pending"
        if data:
            path = RESULTS / "datasets" / f"{task}.json"
            status = f"[{data['status'].capitalize()}]({path.as_posix()})"
        details = dict.fromkeys(data.get(key) for key in ("reason", "error") if data.get(key))
        detail = " ".join(details) if details else None
        rows.append((task, status, numeric(data.get("wall_time_s"), ".1f"), detail))
    return ["", "#### Official archive preparation", "", *table(("Task", "Status", "Seconds", "Detail"), rows)]


def optional_expansion(root, queue_status):
    lines = ["", "#### Optional queue expansions", ""]
    if queue_status:
        path = RESULTS / "queue-status.json"
        lines += [f"[Queue decisions]({path.as_posix()})", ""]
    rows = []
    for group in ("A3", "B4"):
        decision = queue_status.get(group) or {}
        task = decision.get("task")
        rows.append((group, task, decision.get("host"), decision.get("status", "Pending"), decision.get("reason")))
    lines.extend(table(("Group", "Task", "Host", "Decision", "Reason"), rows))
    for group, task, _, status, _ in rows:
        if status not in ("enabled", "complete"):
            continue
        arms = next((arms for arms in HARD_ARMS if arms[0].task == task), ())
        if arms:
            lines.extend(score_arms(root, arms, f"{group} expansion on `{task}`"))
    return lines


def scale_table(root):
    rows = []
    for arm in SCALE_ARMS:
        record = get_record(root, arm, 0)
        diag = record.diagnostics
        config = record.data.get("config") or {}
        diagnostics = record.data.get("diagnostics") or []
        warmup = config.get("wm_warmup", 0)
        ratios = [ratio for point in diagnostics if point.get("updates", -1) >= warmup
                  and (ratio := point.get("actor_grad_ratio_effective")) is not None and isfinite(ratio)]
        run = record.source_link() if record.status else record.path.stem
        rows.append((arm.task, arm.method, record.host, run, record.status or "Pending",
                     count_text(record.final_count), count_text(record.best_count),
                     numeric(diag.get("actor_grad_ratio_effective")), numeric(diag.get("grad_sim_agreement")),
                     numeric(median(ratios)) if ratios else None, numeric(max(ratios)) if ratios else None))
    headers = ("Task", "WM action-gradient scale", "Host", "Run", "Status", "Final success", "Best success",
               "Effective WM/CFM at last diagnostic", "WM–critic cosine at last diagnostic",
               "Post-warmup median ratio", "Post-warmup peak ratio")
    lines = ["", "### H=8 gradient-scale test, seed 0", "", *table(headers, rows), "",
             "The PointMaze before/after comparison also spans the RTX 5090 and RTX 4090. "
             "Cube has no official-protocol unnormalized H=8 baseline."]
    calibration_path = RESULTS / "rms-calibration.json"
    calibration = read_json(root, calibration_path)
    if calibration.get("action_gradient_rms_target") is not None:
        lines += ["", f"The batch-RMS target is {numeric(calibration['action_gradient_rms_target'])}. "
                  f"[Calibration record]({calibration_path.as_posix()})"]
    return lines


def all_saved(root):
    slots = {arm.source(seed): get_record(root, arm, seed) for arm in ARMS for seed in arm.seeds}
    for arms in HARD_ARMS:
        for arm in arms:
            for seed in (1, 2):
                record = get_record(root, arm, seed)
                slots[record.path] = record
    for path in sorted((root / RESULTS).glob("*/attempts/*.json")):
        source = path.relative_to(root)
        slots[source] = Record(source, read_json(root, source))
    return [record for record in slots.values() if record.status]


def full_records(root, records):
    rows, metrics, failures = [], [], []
    for record in records:
        data = record.data
        config = data.get("config") or {}
        task = config.get("task") or record.path.parts[2]
        group = record.archive or data.get("group")
        trace = record.path.with_suffix(".jsonl")
        trace_link = f"[JSONL]({trace.as_posix()})" if (root / trace).is_file() else None
        historical = f" ({record.archive})" if record.archive else ""
        label = f"{record.source_link()}{historical}"
        rows.append((group, task, label, record.status, record.host, record.gpu, data.get("git_hash"),
                     data.get("updates"), count_text(record.final_count), count_text(record.best_count),
                     numeric(data.get("wall_time_s"), ".3f"), numeric(data.get("peak_vram_gb")), trace_link))
        diag = record.diagnostics
        if diag:
            metrics.append((label, diag.get("updates"), *(numeric(diag.get(field)) for _, field in DIAGNOSTICS)))
        reason = data.get("error") or data.get("reason")
        if record.status != "OK" or reason:
            failures.append((group, label, record.status, reason, trace_link))
    headers = ("Group", "Task", "Run", "Status", "Host", "GPU", "Git", "Updates", "Final",
               "Best", "Wall seconds", "Peak GB", "Trace")
    lines = ["", "### Full run records", "",
             "Superseded attempts are archived as nonformal runs and excluded from summary totals.", "",
             *table(headers, rows)]
    if failures:
        lines += ["", "#### Failed, timed-out and superseded attempts", "",
                  *table(("Group", "Run", "Status", "Error or reason", "Trace"), failures)]
    if metrics:
        fields = ("Run", "Last diagnostic update", *(name for name, _ in DIAGNOSTICS))
        lines += ["", "#### World-model diagnostics", "", *table(fields, metrics)]
    return lines


def progress_line(root, datasets):
    records = [(arm, get_record(root, arm, seed)) for arm in ARMS for seed in arm.seeds
               if seed not in arm.historical_seeds]
    success = sum(record.status == "OK" for _, record in records)
    failure = sum(record.status not in (None, "OK", "Skipped") for _, record in records)
    skipped = sum(record.status == "Skipped" or
                  (not record.status and datasets.get(arm.task, {}).get("status") == "skipped")
                  for arm, record in records)
    pending = len(records) - success - failure - skipped
    return (f"Of {len(records)} core runs, {success} have an OK result, {failure} failed, {skipped} were skipped "
            f"and {pending} are pending.")


def render(root, archive_root=None):
    datasets = {task: read_json(root, RESULTS / "datasets" / f"{task}.json") for task, *_ in HARD_TASKS}
    queue_status = read_json(root, RESULTS / "queue-status.json")
    cube_pairs = ((CUBE_ARMS[3], CUBE_ARMS[2]), (CUBE_ARMS[3], CUBE_ARMS[1]), (CUBE_ARMS[3], CUBE_ARMS[0]))
    point_pairs = ((POINT_ARMS[3], POINT_ARMS[2]), (POINT_ARMS[3], POINT_ARMS[1]), (POINT_ARMS[3], POINT_ARMS[0]))
    lines = [
        "## Phase 3 Summary Table", "",
        progress_line(root, datasets),
        "Counts use the final 150,000-update checkpoint with 50 frozen evaluation episodes per seed.",
        "Phase 3 uses official OGBench splits, full goal features, geometric relabeling, batch size 256 and ten Euler steps.",
        *score_arms(root, CUBE_ARMS, f"`{CUBE}` official-protocol comparison, H=4"),
        *paired_differences(root, cube_pairs),
        *score_arms(root, POINT_ARMS, f"`{POINT}` official-protocol comparison, H=4"),
        "",
        "The PointMaze Medium gate comparison pairs seeds across hosts. The ungated B1 arm uses the RTX 4090 "
        "and the archived gated arm uses the RTX 5090, so this comparison also includes a hardware change.",
        *paired_differences(root, point_pairs),
        *hard_screen(root, datasets), *dataset_details(datasets), *optional_expansion(root, queue_status),
        *scale_table(root), *full_records(root, all_saved(root)), "",
    ]
    archive = subprocess.check_output(
        ["git", "show", f"{ARCHIVE_REVISION}:EXPERIMENT_LOG.md"], cwd=archive_root or root, text=True
    )
    title, separator, sections = archive.partition("\n\n")
    if not separator or not sections.startswith("## Phase 2 Summary Table"):
        raise ValueError(f"Unexpected Phase 2 log structure at commit {ARCHIVE_REVISION}.")
    return title + separator + "\n".join(lines) + "\n" + sections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--archive-root", type=Path, help="Git checkout containing the exact prior phase archive")
    parser.add_argument("--output", type=Path, help="Write a preview instead of updating EXPERIMENT_LOG.md.")
    args = parser.parse_args()
    output = args.output or (args.root / "EXPERIMENT_LOG.md")
    content = render(args.root, args.archive_root)
    with NamedTemporaryFile(mode="w", encoding="utf-8", prefix=f".{output.name}.", dir=output.parent,
                            delete=False) as temporary:
        temporary.write(content)
        path = Path(temporary.name)
    path.replace(output)


if __name__ == "__main__":
    main()
