"""Render Phase 4 above the exact Phase 3, Phase 2 and Phase 1 archive."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import median
import subprocess
from tempfile import NamedTemporaryFile

from render_phase3 import EPISODES, as_count, count_text, numeric, table


ARCHIVE_REVISION = "eccdde3fc84fef3faca937504492c1bee3172cf2"
RESULTS = Path("results/phase4")
SEEDS = (0, 1, 2)
CUBE = "cube-single-play-v0"
POINT = "pointmaze-medium-navigate-v0"
LARGE = "pointmaze-large-navigate-v0"
ANT = "antmaze-medium-navigate-v0"
DOUBLE = "cube-double-play-v0"
SCENE = "scene-play-v0"
A = "5090-edge-11"
B = "4090-edge-04"
FQL = "FQL"
QF3 = "Clipped QF3"
GATE_OFF = "Direct-Chunk WM-QF3, gate off"
GATE_ON = "Direct-Chunk WM-QF3, gate η = 0.5"
MAC_RS = "MAC-RS-16"
RAW_MSE = "wm_mse_Hstep"
NORMALIZED_MSE = "wm_normalized_mse_Hstep"
ANT_NORM_PILOT = RESULTS / "wm-obs-norm-smoke.json"
SCENE_NORM_PILOT = RESULTS / "scene-obs-norm-smoke.json"


@dataclass(frozen=True)
class Arm:
    task: str
    method: str
    group: str
    host: str
    pattern: str
    seeds: tuple[int, ...] = SEEDS

    def path(self, seed):
        return Path(self.pattern.format(seed=seed))


def phase4_arm(task, method, group, host, prefix, seeds=SEEDS):
    return Arm(task, method, group, host, f"{RESULTS}/{task}/{prefix}-s{{seed}}.json", seeds)


def hard_arms(task, prefix, group, host, steps):
    variants = (("FQL4", FQL), ("QF34", QF3), ("WM4-nogate", GATE_OFF), ("WM4-gate", GATE_ON))
    return tuple(phase4_arm(task, method, group, host, f"P4-{prefix}-{short}-{steps}k", (0,))
                 for short, method in variants)


ANT_ARMS = hard_arms(ANT, "AM", "A1", A, 500)
DOUBLE_ARMS = hard_arms(DOUBLE, "CD", "A2", A, 500)
SCENE_ARMS = hard_arms(SCENE, "SC", "B3", B, 300)
LARGE_OFF = phase4_arm(LARGE, GATE_OFF, "B1", B, "P4-PL-WM4-nogate")
HISTORICAL_CUBE_OFF = Arm(CUBE, GATE_OFF, "Phase 3 A1", A, f"results/phase3/{CUBE}/P3-C-WM4-nogate-s{{seed}}.json")
HISTORICAL_CUBE_ON = Arm(CUBE, GATE_ON, "Phase 3 A1", A, f"results/phase3/{CUBE}/P3-C-WM4-gate-s{{seed}}.json")
HISTORICAL_POINT_ON = Arm(POINT, GATE_ON, "Phase 2 C", A, "results/phase2/C/P2-P-WM4-s{seed}.json")
HISTORICAL_LARGE = tuple(
    Arm(LARGE, method, "Phase 3 B2/B4", B, f"results/phase3/{LARGE}/P3-PL-{prefix}-s{{seed}}.json")
    for prefix, method in (("FQL4", FQL), ("QF34", QF3), ("WM4", GATE_ON))
)
MAC_CUBE = phase4_arm(CUBE, MAC_RS, "B2", B, "P4-C-MACRS16")
MAC_POINT = phase4_arm(POINT, MAC_RS, "B2", B, "P4-PM-MACRS16")
CORE = (*ANT_ARMS, *DOUBLE_ARMS, LARGE_OFF, MAC_CUBE, MAC_POINT)


@dataclass(frozen=True)
class Record:
    path: Path
    data: dict
    planned_host: str = ""

    @property
    def status(self):
        return self.data.get("status")

    @property
    def host(self):
        return self.data.get("host") or (self.data.get("machine") or {}).get("alias") or self.planned_host

    @property
    def final(self):
        return self.data.get("final") or {}

    @property
    def successes(self):
        return as_count(self.final.get("success_rate")) if self.status == "OK" else None

    @property
    def best(self):
        counts = [as_count(item.get("success_rate")) for item in self.data.get("evaluations", [])]
        return max((count for count in counts if count is not None), default=self.successes)

    def diagnostic(self, updates=None):
        diagnostics = self.data.get("diagnostics") or []
        if updates is None:
            return diagnostics[-1] if diagnostics else {}
        return next((item for item in diagnostics if item.get("updates") == updates), {})

    def link(self, label=None):
        return f"[{label or self.path.stem}]({self.path.as_posix()})"


def read_json(root, path):
    target = root / path
    if not target.is_file():
        return {}
    return json.loads(target.read_text(encoding="utf-8"))


def load(root, arm, seed):
    path = arm.path(seed)
    return Record(path, read_json(root, path), arm.host)


def score(record):
    if not record.status:
        return "Pending"
    if record.successes is None:
        return record.link(record.status)
    return record.link(count_text(record.successes))


def total(records):
    successes = [record.successes for record in records if record.successes is not None]
    return f"{sum(successes)}/{EPISODES * len(successes)}" if successes else None


def progress(root):
    status = [load(root, arm, seed).status for arm in CORE for seed in arm.seeds]
    success = status.count("OK")
    pending = status.count(None)
    return f"{len(status)} core runs · {success} successful · {len(status) - success - pending} other recorded outcomes · {pending} pending."


def hard_screen(root, decisions):
    candidates = [(ANT_ARMS, 500000), (DOUBLE_ARMS, 500000)]
    scene = decisions.get("B3") or {}
    if scene.get("status") in {"enabled", "complete", "running"} or any(load(root, arm, 0).status for arm in SCENE_ARMS):
        candidates.append((SCENE_ARMS, 300000))
    rows = [(arms[0].task, arms[0].host, f"{steps:,}", *(score(load(root, arm, 0)) for arm in arms))
            for arms, steps in candidates]
    return ["", "### Hard OGBench training screen, seed 0 and H=4", "",
            *table(("Task", "Host", "Updates", FQL, QF3, GATE_OFF, GATE_ON), rows)]


def error_link(record, updates):
    error = record.diagnostic(updates).get(RAW_MSE)
    return record.link(numeric(error)) if error is not None else None


def observation_errors(root):
    rows = []
    for arms, prefix in ((ANT_ARMS, "AM"), (DOUBLE_ARMS, "CD")):
        task = arms[0].task
        reference = Arm(task, GATE_ON, "Phase 3 A2", A, f"results/phase3/{task}/P3-{prefix}-WM4-s{{seed}}.json", (0,))
        before = load(root, reference, 0)
        for arm in arms[2:]:
            run = load(root, arm, 0)
            final = run.diagnostic(run.data.get("updates"))
            rows.append((task, arm.method, error_link(before, 100000),
                         numeric(run.diagnostic(100000).get(RAW_MSE)),
                         error_link(before, 150000),
                         numeric(final.get(RAW_MSE)), numeric(final.get(NORMALIZED_MSE))))
    if any(load(root, arm, 0).status for arm in SCENE_ARMS):
        for arm in SCENE_ARMS[2:]:
            run = load(root, arm, 0)
            final = run.diagnostic(run.data.get("updates"))
            rows.append((SCENE, arm.method, None, numeric(run.diagnostic(100000).get(RAW_MSE)), None,
                         numeric(final.get(RAW_MSE)), numeric(final.get(NORMALIZED_MSE))))
    fields = ("Task", "Phase 4 method", "Phase 3 gate-on raw, 100k", "Phase 4 raw, 100k",
              "Phase 3 gate-on raw, 150k", "Phase 4 final raw", "Phase 4 final standardized")
    lines = ["", "#### Held-out H-step state prediction error", "",
             "Raw MSE uses the original observation coordinates. Standardized MSE is dimensionless and uses the offline training split standard deviation. The 100k columns align update counts. The Phase 3 references use the gate-on arm.", "",
             *table(fields, rows)]
    for task, smoke_path, host in (("AntMaze", ANT_NORM_PILOT, A), ("Scene", SCENE_NORM_PILOT, B)):
        smoke = read_json(root, smoke_path)
        if not smoke:
            continue
        variants = (("Unnormalized training", smoke.get("control") or {}),
                    ("Observation-normalized training", smoke.get("normalized") or {}))
        smoke_rows = [(name, entry.get("seed"), numeric(entry.get("raw_mse")),
                       numeric(entry.get("standardized_mse"))) for name, entry in variants]
        lines += ["", f"[Matched 5k-update {task} pilot]({smoke_path.as_posix()}) on {smoke.get('host', host)}. Both standardized errors use the same training-split standard deviations and fixed hold-out batches.", "",
                  *table(("Training objective", "Seed", "Raw H-step MSE", "Standardized H-step MSE"), smoke_rows)]
    return lines


def replay_record(root, task, seed):
    path = RESULTS / task / "first_order_replay" / f"seed-{seed}.json"
    summary = read_json(root, path)
    final = summary.get("final") or {}
    if summary and not summary.get("status") and final.get("success_rate") is not None:
        summary = {**summary, "status": "OK"}
    return Record(path, summary, B)


def paired_mac_record(replay):
    final = replay.data.get("paired_mac") or {}
    status = replay.status if final.get("success_rate") is not None else None
    return Record(replay.path, {"status": status, "final": final}, replay.host)


def latency_fields(record):
    if record.status != "OK":
        return None, None, None
    seconds = record.final.get("eval_wall_time_s")
    steps = record.final.get("eval_env_steps")
    return numeric(seconds, ".3f"), steps, numeric((1000 * seconds / steps) if seconds is not None and steps else None, ".3f")


def mac_comparison(root):
    rows, totals, ratios = [], [], []
    for mac, historical in ((MAC_CUBE, HISTORICAL_CUBE_OFF), (MAC_POINT, HISTORICAL_POINT_ON)):
        mac_records = [load(root, mac, seed) for seed in SEEDS]
        archive_records = [load(root, historical, seed) for seed in SEEDS]
        replay_records = [replay_record(root, mac.task, seed) for seed in SEEDS]
        paired_records = [paired_mac_record(replay) for replay in replay_records]
        for seed, mac_run, past, replay, paired_mac in zip(SEEDS, mac_records, archive_records, replay_records, paired_records):
            rows.append((mac.task, seed, f"{MAC_RS}, main B2 evaluation", mac_run.host, score(mac_run), *latency_fields(mac_run)))
            rows.append((mac.task, seed, f"{historical.method}, archived", past.host, score(past), *latency_fields(past)))
            rows.append((mac.task, seed, "First-order checkpoint replay", replay.host, score(replay), *latency_fields(replay)))
            rows.append((mac.task, seed, f"{MAC_RS} checkpoint replay", paired_mac.host, score(paired_mac), *latency_fields(paired_mac)))
            replay_time = replay.final.get("eval_wall_time_s")
            mac_time = paired_mac.final.get("eval_wall_time_s")
            replay_steps = replay.final.get("eval_env_steps")
            mac_steps = paired_mac.final.get("eval_env_steps")
            if (replay.status == "OK" == paired_mac.status and replay.host == mac_run.host
                    and replay_time is not None and replay_time > 0 and mac_time is not None):
                ratio = mac_time / replay_time
                transition_ratio = ratio * replay_steps / mac_steps if replay_steps and mac_steps else None
                delta = paired_mac.successes - replay.successes if paired_mac.successes is not None and replay.successes is not None else None
                ratios.append((mac.task, seed, f"{delta:+d}" if delta is not None else None,
                               numeric(ratio, ".3f"), numeric(transition_ratio, ".3f")))
        for label, records in ((f"{MAC_RS}, main B2 evaluation", mac_records), ("First-order archived", archive_records),
                               ("First-order checkpoint replay", replay_records), (f"{MAC_RS} checkpoint replay", paired_records)):
            seconds = [record.final["eval_wall_time_s"] for record in records
                       if record.status == "OK" and record.final.get("eval_wall_time_s") is not None]
            totals.append((mac.task, label, total(records), numeric(median(seconds) if seconds else None, ".3f")))
    lines = ["", "### First-order WM-QF3 and zeroth-order MAC-RS-16", "",
             "The archived first-order scores use RTX 5090. The same-hardware checkpoint replay and MAC-RS runs use RTX 4090 D. Eval wall time includes simulation and policy execution over the frozen 50 episodes. Episode termination changes the number of environment transitions.", "",
             *table(("Task", "Arm", "Final successes", "Median eval seconds across recorded seeds"), totals), "",
             *table(("Task", "Seed", "Arm", "Host", "Final successes", "Eval seconds", "Env transitions", "Eval ms per env transition"), rows)]
    if ratios:
        lines += ["", "Paired differences and ratios from the two checkpoint replays on RTX 4090 D", "",
                  *table(("Task", "Seed", "MAC-RS success Δ", "MAC-RS / first-order eval wall time",
                          "MAC-RS / first-order eval time per env transition"), ratios)]
    return lines


def gate_ablation(root):
    rows, pairs = [], []
    for task, arms, paired in (
        (CUBE, (HISTORICAL_CUBE_OFF, HISTORICAL_CUBE_ON), (HISTORICAL_CUBE_OFF, HISTORICAL_CUBE_ON)),
        (LARGE, (*HISTORICAL_LARGE, LARGE_OFF), (LARGE_OFF, HISTORICAL_LARGE[-1])),
        (ANT, ANT_ARMS[2:], ANT_ARMS[2:]),
    ):
        for arm in arms:
            records = {seed: load(root, arm, seed) for seed in arm.seeds}
            rows.append((task, arm.group, arm.host, 500000 if task == ANT else 150000, arm.method,
                         *(score(records[seed]) if seed in records else None for seed in SEEDS), total(records.values())))
        off, on = paired
        differences = {}
        for seed in set(off.seeds) & set(on.seeds):
            first, second = load(root, off, seed), load(root, on, seed)
            if first.successes is not None and second.successes is not None and first.host == second.host:
                differences[seed] = second.successes - first.successes
        if differences:
            pairs.append((task, off.host,
                          *(f"{differences[seed]:+d}" if seed in differences else None for seed in SEEDS),
                          f"{sum(differences.values()):+d}/{EPISODES * len(differences)}"))
    return ["", "### Same-host directional-gate ablation", "",
            *table(("Task", "Group", "Host", "Updates", "Arm", "Seed 0", "Seed 1", "Seed 2", "Final successes"), rows), "",
            *table(("Task", "Host", "Seed 0 gate-on Δ", "Seed 1 gate-on Δ", "Seed 2 gate-on Δ", "Paired gate-on Δ"), pairs)]


def expansions(root, decisions):
    rows = []
    for group in ("A3", "B3"):
        decision = decisions.get(group) or {}
        rows.append((group, decision.get("task"), decision.get("host"), decision.get("status", "Pending"), decision.get("reason")))
    lines = ["", "#### Optional queue expansions", ""]
    if decisions:
        lines += [f"[Queue decisions]({RESULTS / 'queue-status.json'})", ""]
    lines += table(("Group", "Task", "Host", "Decision", "Reason"), rows)
    expansion = decisions.get("A3") or {}
    if expansion.get("status") == "complete":
        arms = {ANT: ANT_ARMS, DOUBLE: DOUBLE_ARMS}[expansion["task"]]
        fql, clipped, gate_off, gate_on = arms
        selected_wm = {"on": gate_on, "off": gate_off}[expansion["gate_selection"]]
        matched = []
        for arm in (fql, clipped, selected_wm):
            records = [load(root, arm, seed) for seed in SEEDS]
            matched.append((arm.task, arm.method, *(score(record) for record in records), total(records)))
        lines += ["", *table(("A3 task", "Arm", "Seed 0", "Seed 1", "Seed 2", "Final successes"), matched)]
    else:
        attempts = []
        for task in (ANT, DOUBLE):
            for path in sorted((root / RESULTS / task).glob("P4-*.json")):
                data = read_json(root, path.relative_to(root))
                if data.get("group") == "A3":
                    run = Record(path.relative_to(root), data, A)
                    attempts.append((task, data.get("config", {}).get("seed"), score(run)))
        if attempts:
            lines += ["", *table(("A3 task", "Seed", "Final successes"), attempts)]
    dataset_path = RESULTS / "datasets" / f"{SCENE}.json"
    dataset = read_json(root, dataset_path)
    if dataset:
        lines += ["", *table(("Bonus-task archive", "Status", "Wall seconds", "Detail"),
                              [(f"[{SCENE}]({dataset_path.as_posix()})", dataset.get("status"),
                                numeric(dataset.get("wall_time_s"), ".1f"), dataset.get("reason") or dataset.get("error"))])]
    return lines


def run_records(root):
    rows, diagnostics, failures = [], [], []
    paths = set((root / RESULTS).glob("*/*.json")) | set((root / RESULTS).glob("*/attempts/*.json"))
    for target in sorted(paths):
        path = target.relative_to(root)
        data = read_json(root, path)
        if not data.get("run_id"):
            continue
        run = Record(path, data)
        status = run.status
        task = (data.get("config") or {}).get("task", path.parts[2])
        gpu = data.get("gpu_model") or (data.get("machine") or {}).get("gpu")
        trace = path.with_suffix(".jsonl")
        trace_link = f"[JSONL]({trace.as_posix()})" if (root / trace).is_file() else None
        rows.append((data.get("group"), task, run.link(), status, run.host, gpu, data.get("git_hash"),
                     data.get("updates"), count_text(run.successes), count_text(run.best),
                     numeric(run.final.get("eval_wall_time_s"), ".3f"), numeric(data.get("wall_time_s"), ".3f"), trace_link))
        last = run.diagnostic()
        if RAW_MSE in last:
            diagnostics.append((run.link(), last.get("updates"), numeric(last.get(RAW_MSE)), numeric(last.get(NORMALIZED_MSE)),
                                numeric(last.get("wm_reward_mse_Hstep")), numeric(last.get("ens_grad_cos_p50")),
                                numeric(last.get("dir_gate_keep_ratio")), numeric(last.get("actor_grad_ratio_effective"))))
        if status != "OK" or data.get("error") or data.get("reason"):
            failures.append((run.link(), status, data.get("error") or data.get("reason"), trace_link))
    lines = ["", "### Phase 4 run records", "",
             *table(("Group", "Task", "Run", "Status", "Host", "GPU", "Git", "Updates", "Final", "Best",
                     "Final eval seconds", "Run wall seconds", "Trace"), rows)]
    if diagnostics:
        lines += ["", "#### World-model diagnostics at the last recorded update", "",
                  *table(("Run", "Update", "Raw H-step MSE", "Standardized H-step MSE", "Reward MSE", "Ensemble cosine p50",
                          "Directional keep", "Effective WM/CFM"), diagnostics)]
    if failures:
        lines += ["", "#### Failed, timed-out and superseded attempts", "", *table(("Run", "Status", "Detail", "Trace"), failures)]
    return lines


def render(root, archive_root=None):
    decisions = read_json(root, RESULTS / "queue-status.json")
    lines = ["## Phase 4 Summary Table", "", progress(root), "",
             "All scores use the frozen 50-episode evaluator. Phase 4 uses H=4, batch size 256, ten Euler steps, full OGBench goal features and geometric relabeling.",
             *hard_screen(root, decisions), *observation_errors(root), *mac_comparison(root),
             *gate_ablation(root), *expansions(root, decisions), *run_records(root), ""]
    archive = subprocess.check_output(["git", "show", f"{ARCHIVE_REVISION}:EXPERIMENT_LOG.md"], cwd=archive_root or root).decode("utf-8")
    title, separator, previous = archive.partition("\n\n")
    if not separator or not previous.startswith("## Phase 3 Summary Table"):
        raise ValueError(f"Unexpected Phase 3 log structure at commit {ARCHIVE_REVISION}.")
    return title + separator + "\n".join(lines) + "\n" + previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--archive-root", type=Path, help="Git checkout that contains the exact prior phase archive")
    parser.add_argument("--output", type=Path, help="Write a preview instead of updating EXPERIMENT_LOG.md")
    args = parser.parse_args()
    output = args.output or (args.root / "EXPERIMENT_LOG.md")
    content = render(args.root, args.archive_root)
    with NamedTemporaryFile(mode="wb", prefix=f".{output.name}.", dir=output.parent, delete=False) as temporary:
        temporary.write(content.encode("utf-8"))
        path = Path(temporary.name)
    path.replace(output)


if __name__ == "__main__":
    main()
