"""Bounded Phase 5 Scene training and paired first-order inference preflight."""

import argparse
import ast
from contextlib import ExitStack
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
from statistics import median
import subprocess
import time
import types
from unittest.mock import patch

import numpy as np
import torch

from envs import SCENE_TASK, make_eval_env
from eval import EVAL_BATCH_SIZE, EVAL_SEEDS, evaluate
from offline_train import parse_offline_args
from phase3_screen import execution_machine
from screen import active_compute, ensure_idle
from train import Policy, build_agent, write_json


PHASE4 = "8783635"
RAW = Path(".raw/phase5/preflight")
CUBE = "cube-single-play-v0"
REFERENCE = Path("results/phase4") / CUBE / "first_order_replay/seed-0.json"
SCENE_MANIFEST = Path("results/phase4/datasets/scene-play-v0.json")
UPDATES = 2_000
DEADLINE = 175
OUTPUT = {"scene": RAW / "scene-2000.json", "inference": RAW / "inference-parity.json"}


def git(*args):
    return subprocess.check_output(["git", *args], text=True, timeout=10).strip()


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_idle():
    other = active_compute() - {os.getpid()}
    if other:
        raise RuntimeError(f"Another GPU process was observed during preflight: {sorted(other)}")


def verify_scene_archives(dataset_dir):
    manifest = json.loads(SCENE_MANIFEST.read_text())
    files = {item["filename"]: item for item in manifest["files"]}
    if (manifest["status"] != "ready" or manifest["task"] != SCENE_TASK
            or set(files) != {f"{SCENE_TASK}.npz", f"{SCENE_TASK}-val.npz"}):
        raise RuntimeError("The Phase 4 Scene archive receipt is incomplete.")
    for name, proof in files.items():
        archive = dataset_dir / name
        if archive.stat().st_size != proof["bytes"] or sha256(archive) != proof["sha256"]:
            raise RuntimeError(f"Official Scene archive could not be verified: {archive}")
    return files


def scene_smoke(dataset_dir, output):
    import offline_train

    archives = verify_scene_archives(dataset_dir)
    training_result = output.with_suffix(".train.json")
    checkpoint = output.with_suffix(".pt")
    trace = output.with_suffix(".jsonl")
    temp_trace = trace.with_suffix(".jsonl.tmp")
    config = parse_offline_args([
        "--algo", "wm_qf3", "--task", SCENE_TASK, "--seed", "0", "--horizon", "4",
        "--goal-features", "full", "--batch-size", "256", "--flow-steps", "10", "--cpu-threads", "1",
        "--chunk-wm", "--wm-obs-norm", "--wm-arch", "resln", "--hybrid-qf3-fallback", "--dir-gate-eta", "0.65",
        "--wm-warmup", "0", "--fast-update", "--total-steps", str(UPDATES), "--progress-every", "1",
        "--eval-every", str(UPDATES), "--diagnostic-every", str(UPDATES), "--dataset-dir", str(dataset_dir),
        "--checkpoint", str(checkpoint), "--result", str(training_result),
    ])
    finite_updates = 0
    active_weight_updates = 0
    peak_weight = 0.0
    peak_rms = {key: 0.0 for key in ("hybrid_wm_rms_raw", "hybrid_qf3_rms_raw")}
    original_emit = offline_train.emit
    required = ("actor_loss", "cfm_loss", "critic_loss", "wm_state_loss", "wm_reward_loss",
                "hybrid_weight_mean", "hybrid_wm_rms_raw", "hybrid_qf3_rms_raw")
    with temp_trace.open("w") as stream:
        def emit(kind, **fields):
            nonlocal finite_updates, active_weight_updates, peak_weight
            if kind == "train":
                if fields["updates"] != finite_updates + 1 or not all(
                        isinstance(fields.get(key), (int, float)) and math.isfinite(fields[key]) for key in required):
                    raise RuntimeError(f"Missing or nonfinite Scene update {fields['updates']}")
                finite_updates += 1
                weight = fields["hybrid_weight_mean"]
                if not 0 <= weight <= 1 or any(fields[key] < 0 for key in peak_rms):
                    raise RuntimeError(f"Invalid hybrid weight or raw RMS at Scene update {finite_updates}")
                active_weight_updates += weight > 0
                peak_weight = max(peak_weight, weight)
                for key in peak_rms:
                    peak_rms[key] = max(peak_rms[key], fields[key])
                print(json.dumps({"type": kind, **fields}, allow_nan=False), file=stream)
                if finite_updates != 1 and finite_updates % 250:
                    return
                check_idle()
            else:
                print(json.dumps({"type": kind, **fields}, allow_nan=False), file=stream)
            original_emit(kind, **fields)

        with patch.object(offline_train, "emit", emit):
            offline_train.train(config)
    check_idle()
    run = json.loads(training_result.read_text())
    if (run["status"] != "OK" or run["updates"] != UPDATES or finite_updates != UPDATES
            or len(run["evaluations"]) != 1 or run["final"]["eval_episodes"] != len(EVAL_SEEDS)
            or run["final"]["success_rate"] is None or not run["diagnostics"]
            or run["dataset"]["wm_obs_norm"]["source"] != "offline_train"
            or not active_weight_updates or not all(peak_rms.values())):
        raise RuntimeError("The Scene run did not produce the full finite-update and frozen-eval receipt.")
    temp_trace.replace(trace)
    return {"status": "OK", "task": SCENE_TASK, "finite_updates": finite_updates,
            "active_hybrid_weight_updates": active_weight_updates, "peak_hybrid_weight_mean": peak_weight,
            "peak_hybrid_raw_rms": peak_rms,
            "archives": archives, "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
            "trace": str(trace), "trace_sha256": sha256(trace), "run": run}


def methods(source, cls, names):
    model, = (node for node in ast.parse(source).body if isinstance(node, ast.ClassDef) and node.name == cls)
    definitions = {node.name: ast.dump(node) for node in model.body if isinstance(node, ast.FunctionDef)}
    return tuple(definitions[name] for name in names)


def actor_pair(checkpoint, device):
    phase4_source = git("show", f"{PHASE4}:algos/wm_qf3.py")
    methods_checked = ("sample_chunk", "act")
    if (methods(phase4_source, "Agent", methods_checked)
            != methods(Path("algos/wm_qf3.py").read_text(), "Agent", methods_checked)
            or methods(git("show", f"{PHASE4}:train.py"), "Policy", ("batch_policy",))
            != methods(Path("train.py").read_text(), "Policy", ("batch_policy",))):
        raise RuntimeError("Phase 5 changed the first-order inference call path.")
    subprocess.run(["git", "diff", "--exit-code", PHASE4, "--", "models/flow_policy.py", "goal_features.py"],
                   check=True, timeout=10)
    archived = types.ModuleType("phase4_archived_actor")
    exec(compile(phase4_source, f"{PHASE4}:algos/wm_qf3.py", "exec"), archived.__dict__)
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    settings = saved["config"]
    if (settings["task"] != CUBE or settings["seed"] != 0 or settings["horizon"] != 4
            or settings["flow_steps"] != 10 or settings["goal_features"] != "full"):
        raise RuntimeError("The archived checkpoint is not the selected official Cube reference.")
    shape = (saved["obs_dim"], saved["action_dim"])
    before = archived.Agent(*shape, argparse.Namespace(**settings), device).to(device)
    before.load_state_dict(saved["agent"], strict=True)
    before.goal_features = settings["goal_features"]
    hybrid_settings = {**settings, "wm_arch": "resln", "wm_obs_norm": True,
                       "hybrid_qf3_fallback": True, "dir_gate_eta": 0.65, "wm_warmup": 0}
    after = build_agent(argparse.Namespace(**hybrid_settings), *shape, device)
    after.flow.load_state_dict(before.flow.state_dict(), strict=True)
    return {"phase4": before.eval(), "hybrid": after.eval()}, settings["eval_policy_seed"], shape[0]


def assert_identical_proposals(actors, seed, obs_dim, device):
    observations = torch.randn((EVAL_BATCH_SIZE, obs_dim), generator=torch.Generator().manual_seed(19)).to(device)
    chunks, actions = {}, {}
    with torch.inference_mode(), ExitStack() as guards:
        for label, agent in actors.items():
            error = AssertionError("First-order inference called a world model or critic")
            for owner, method in ((agent.world_model, "step"), (agent.critic, "forward"),
                                  (agent.target_critic, "forward")):
                guards.enter_context(patch.object(owner, method, side_effect=error))
            chunks[label] = agent.sample_chunk(observations, generator=torch.Generator(device=device).manual_seed(seed))
            actions[label] = Policy(agent, device, seed).batch_policy(observations)
    if not (torch.equal(chunks["phase4"], chunks["hybrid"])
            and np.array_equal(actions["phase4"], actions["hybrid"])):
        raise RuntimeError("Identical actor weights produced different proposals.")


def timed_evaluations(actors, seed, device):
    pairs = []
    env = make_eval_env(CUBE)
    try:
        for order in (("phase4", "hybrid"), ("hybrid", "phase4")):
            pair = {"order": list(order)}
            for label in order:
                check_idle()
                policy = Policy(actors[label], device, seed)
                pair[label] = evaluate(env, policy, device=device, batch_policy=policy.batch_policy,
                                       env_factory=lambda: make_eval_env(CUBE))
            before, after = pair["phase4"], pair["hybrid"]
            if (before["eval_episodes"] != len(EVAL_SEEDS) or before["success_rate"] is None or any(
                    before[key] != after[key] for key in ("eval_episodes", "eval_env_steps", "success_rate",
                                                        "mean_return", "std_return"))):
                raise RuntimeError("First-order paired policies did not visit the same frozen evaluation trajectories.")
            pair["hybrid_over_phase4_wall_time"] = after["eval_wall_time_s"] / before["eval_wall_time_s"]
            pairs.append(pair)
    finally:
        env.close()
    check_idle()
    return pairs


def inference_smoke(checkpoint):
    reference = json.loads(REFERENCE.read_text())
    checkpoint = checkpoint or Path(reference["checkpoint"])
    if sha256(checkpoint) != reference["checkpoint_sha256"]:
        raise RuntimeError(f"Archived first-order checkpoint SHA-256 does not match Phase 4: {checkpoint}")
    device = "cuda"
    torch.set_num_threads(1)
    actors, seed, obs_dim = actor_pair(checkpoint, device)
    assert_identical_proposals(actors, seed, obs_dim, device)
    pairs = timed_evaluations(actors, seed, device)
    medians = {label: median(pair[label]["eval_wall_time_s"] for pair in pairs) for label in ("phase4", "hybrid")}
    return {"status": "OK", "task": CUBE, "reference_receipt": str(REFERENCE), "checkpoint": str(checkpoint),
            "checkpoint_sha256": reference["checkpoint_sha256"], "eval_policy_seed": seed,
            "phase4_archived_final": reference["final"], "same_proposals": True,
            "same_action_selection_graph": True, "world_model_or_critic_called_at_inference": False,
            "paired_frozen_evaluations": pairs, "median_eval_wall_time_s": medians,
            "hybrid_over_phase4_wall_time": medians["hybrid"] / medians["phase4"]}


def timeout_handler(signum, frame):
    raise TimeoutError("Phase 5 preflight exceeded its 175-second deadline")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=tuple(OUTPUT))
    parser.add_argument("--preflight", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dataset-dir", type=Path, default=Path(".raw/data"))
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    output = args.output or OUTPUT[args.mode]
    if git("rev-parse", "HEAD") != args.preflight:
        raise RuntimeError("Phase 5 smoke needs the exact approved preflight checkout.")
    subprocess.run(["git", "diff", "--exit-code", PHASE4, "--", "eval.py"], check=True, timeout=10)
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "*.py"], check=True, timeout=10)
    machine = execution_machine()
    if args.mode == "inference" and machine["alias"] != "4090-edge-04":
        raise RuntimeError("The paired inference comparison requires the 4090 used for the Phase 4 replay.")
    os.environ.setdefault("MUJOCO_GL", "egl")
    output.parent.mkdir(parents=True, exist_ok=True)
    with Path(".run.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        ensure_idle()
        start = time.monotonic()
        signal.signal(signal.SIGALRM, timeout_handler)
        signal.setitimer(signal.ITIMER_REAL, DEADLINE)
        try:
            summary = (scene_smoke(args.dataset_dir, output) if args.mode == "scene"
                       else inference_smoke(args.checkpoint))
            summary.update(phase=5, mode=args.mode, git_hash=args.preflight, host=machine["alias"],
                           gpu_model=machine["gpu"], machine=machine, eval_sha256=sha256(Path("eval.py")),
                           wall_time_s=time.monotonic() - start)
            write_json(output, summary)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps({"status": "OK", "output": str(output), "wall_time_s": summary["wall_time_s"]}), flush=True)


if __name__ == "__main__":
    main()
