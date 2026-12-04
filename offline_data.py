"""Official OGBench state train/validation data and future-goal relabeling."""

import numpy as np
import torch

from envs import GIANT_TASK, PUZZLE_TASK, SCENE_TASK, make_eval_env


TASK = "cube-single-play-v0"
POINTMAZE_TASK = "pointmaze-medium-navigate-v0"
GOAL_GEOMETRY = {
    # qpos coordinates, position count, dimension per position, and success radius.
    TASK: (slice(14, 17), 1, 3, 0.04),
    POINTMAZE_TASK: (slice(0, 2), 1, 2, 1.0),
    "pointmaze-large-navigate-v0": (slice(0, 2), 1, 2, 1.0),
    GIANT_TASK: (slice(0, 2), 1, 2, 1.0),
    "antmaze-medium-navigate-v0": (slice(0, 2), 1, 2, 0.5),
    "cube-double-play-v0": ((14, 15, 16, 21, 22, 23), 2, 3, 0.04),
    # Scene concatenates cube XYZ, drawer/window slide positions, and two button states.
    SCENE_TASK: ((14, 15, 16, 23, 24), 1, 7, 0.04),
    # Puzzle's official success condition is equality of the whole button grid.
    PUZZLE_TASK: (slice(0, 0), 1, 9, 0.0),
}
BUTTON_COUNTS = {SCENE_TASK: 2, PUZZLE_TASK: 9}
SUCCESS_BANK_TARGET = 8_192
SUCCESS_BANK_MAX_PROPOSALS = 1_048_576
SUCCESS_BANK_PROPOSAL_BATCH = 16_384


class OfflineSampler:
    """Seeded transition and episode-safe action-chunk sampling."""

    def __init__(self, data, device, seed, discount=0.99, *, task=TASK, chunk_hit_fraction=0.0):
        if not 0 <= discount < 1:
            raise ValueError("Geometric future-goal discount must be in [0, 1).")
        if not 0 <= chunk_hit_fraction <= 1:
            raise ValueError("Chunk hit fraction must be in [0, 1].")
        position_index, self.goal_position_count, position_dim, self.goal_tolerance = GOAL_GEOMETRY[task]
        self.task = task
        self.observations = np.asarray(data["observations"], dtype=np.float32)
        self.actions = np.asarray(data["actions"], dtype=np.float32)
        positions = data["qpos"][:, position_index]
        if task in BUTTON_COUNTS:
            buttons = np.asarray(data.get("button_states"))
            count = BUTTON_COUNTS[task]
            if buttons.shape != (len(self.observations), count) or not ((buttons == 0) | (buttons == 1)).all():
                raise ValueError(f"{task} requires {count} binary button states per observation.")
            positions = np.column_stack((positions, buttons))
        self.achieved_positions = np.ascontiguousarray(positions)
        valid = np.asarray(data["valids"], dtype=bool)
        size = len(self.observations)
        if (self.observations.ndim != 2 or self.actions.ndim != 2
                or len(self.actions) != size
                or self.achieved_positions.shape != (size, self.goal_position_count * position_dim)
                or valid.shape != (size,) or size == 0 or valid[-1]):
            raise ValueError("Malformed OGBench compact state dataset or missing final-state marker.")
        self.indices = np.arange(size)
        finals = np.flatnonzero(~valid)
        self.final_indices = finals[np.searchsorted(finals, self.indices)]
        self.max_horizons = self.final_indices - self.indices
        self.available = {}
        seeds = np.random.SeedSequence(seed)
        transitions, chunks = seeds.spawn(2)
        self.transition_rng = np.random.default_rng(transitions)
        self.chunk_rng = np.random.default_rng(chunks)
        self.chunk_hit_fraction = float(chunk_hit_fraction)
        self.success_bank_sizes = {}
        self._success_strata = {}
        self._success_seed = seeds.spawn(1)[0].generate_state(4).tolist()
        self.discount = discount
        self.device = device
        self.trajectory_count = len(finals)
        self.transition_count = int(valid.sum())

    def _eligible_starts(self, horizon):
        if horizon not in self.available:
            self.available[horizon] = self.indices[self.max_horizons >= horizon]
        eligible = self.available[horizon]
        if not len(eligible):
            raise ValueError(f"Dataset has no complete {horizon}-step action chunks.")
        return eligible

    def _goal_distances(self, displacement):
        if self.task == SCENE_TASK:
            cube_distance = np.linalg.norm(displacement[..., :3], axis=-1)
            slide_distance = np.abs(displacement[..., 3:5]).max(axis=-1)
            button_mismatch = (displacement[..., 5:] != 0).any(axis=-1)
            return np.where(button_mismatch, np.inf, np.maximum(cube_distance, slide_distance))
        if self.goal_position_count == 1:
            return np.linalg.norm(displacement, axis=-1)
        # All named cubes must be within the radius of their own target.
        coordinates = displacement.shape[-1] // self.goal_position_count
        object_displacements = displacement.reshape(*displacement.shape[:-1], self.goal_position_count, coordinates)
        return np.linalg.norm(object_displacements, axis=-1).max(axis=-1)

    def _propose_goals(self, eligible, count, offsets, rng):
        starts = rng.choice(eligible, size=count, replace=True)
        ahead = rng.geometric(p=1 - self.discount, size=count)
        goals = starts + np.minimum(ahead, self.max_horizons[starts])
        successors = self.achieved_positions[starts[:, None] + offsets]
        distances = self._goal_distances(successors - self.achieved_positions[goals, None])
        return starts, goals, distances <= self.goal_tolerance

    def _relabeled_indices(self, batch_size, horizon, rng):
        eligible = self._eligible_starts(horizon)
        # Resample chunks that would continue after a goal success. The physical
        # episode boundary is already enforced by eligible starts and goal indices.
        remaining = batch_size
        sampled_starts, sampled_goals, sampled_hits = [], [], []
        offsets = np.arange(1, horizon + 1)
        for _ in range(64):
            count = remaining if horizon == 1 else max(32, 4 * remaining)
            starts, goals, hits = self._propose_goals(eligible, count, offsets, rng)
            accepted = np.flatnonzero(~hits[:, :-1].any(axis=1))[:remaining]
            sampled_starts.append(starts[accepted])
            sampled_goals.append(goals[accepted])
            sampled_hits.append(hits[accepted])
            remaining -= len(accepted)
            if not remaining:
                return np.concatenate(sampled_starts), np.concatenate(sampled_goals), np.concatenate(sampled_hits)
        raise RuntimeError(f"Could not sample {batch_size} {horizon}-step chunks without crossing a goal hit.")

    def _build_success_bank(self, horizon):
        eligible = self._eligible_starts(horizon)
        offsets = np.arange(1, horizon + 1)
        rng = np.random.default_rng([*self._success_seed, horizon, 0])
        blocks = []
        remaining = SUCCESS_BANK_TARGET
        for consumed in range(0, SUCCESS_BANK_MAX_PROPOSALS, SUCCESS_BANK_PROPOSAL_BATCH):
            count = min(SUCCESS_BANK_PROPOSAL_BATCH, SUCCESS_BANK_MAX_PROPOSALS - consumed)
            starts, goals, hits = self._propose_goals(eligible, count, offsets, rng)
            first_hits = np.flatnonzero(hits[:, -1] & ~hits[:, :-1].any(axis=1))
            initial_delta = self.achieved_positions[starts[first_hits]] - self.achieved_positions[goals[first_hits]]
            initially_outside = self._goal_distances(initial_delta) > self.goal_tolerance
            accepted = first_hits[initially_outside][:remaining]
            blocks.append(np.column_stack((starts[accepted], goals[accepted])))
            remaining -= len(accepted)
            if not remaining:
                break
        # Keep repeats to preserve the original proposal probabilities within the stratum.
        bank = np.concatenate(blocks)
        self.success_bank_sizes[horizon] = len(bank)
        if not len(bank):
            raise RuntimeError(
                f"No initially outside first-hit-at-{horizon} chunks in {SUCCESS_BANK_MAX_PROPOSALS} proposals."
            )
        selection_rng = np.random.default_rng([*self._success_seed, horizon, 1])
        return bank, selection_rng

    def _stratify_chunks(self, starts, goals, hits, horizon):
        replacement_count = int(len(starts) * self.chunk_hit_fraction)
        if not replacement_count:
            return starts, goals, hits
        if horizon not in self._success_strata:
            self._success_strata[horizon] = self._build_success_bank(horizon)
        bank, rng = self._success_strata[horizon]
        chosen = bank[rng.integers(len(bank), size=replacement_count)]
        starts[:replacement_count], goals[:replacement_count] = chosen.T
        hits[:replacement_count] = False
        hits[:replacement_count, -1] = True
        order = rng.permutation(len(starts))
        return starts[order], goals[order], hits[order]

    def _numpy_batch(self, batch_size, horizon, rng):
        starts, goals, hits = self._relabeled_indices(batch_size, horizon, rng)
        if horizon > 1 and self.chunk_hit_fraction:
            starts, goals, hits = self._stratify_chunks(starts, goals, hits, horizon)
        positions = starts[:, None] + np.arange(horizon)
        goal_observations = self.observations[goals]
        chunk_goals = np.broadcast_to(goal_observations[:, None], (batch_size, horizon, goal_observations.shape[-1]))
        goal_conditioned_next = np.concatenate((self.observations[positions + 1], chunk_goals), axis=-1)
        conditioned_start = np.concatenate((self.observations[starts], goal_observations), axis=-1)
        labels = hits.astype(np.float32)[..., None]
        return conditioned_start, goal_conditioned_next, self.actions[positions], labels

    def sample(self, batch_size, horizon):
        if batch_size <= 0 or horizon <= 0:
            raise ValueError("batch_size and horizon must be positive.")
        obs, next_obs, actions, labels = self._numpy_batch(batch_size, 1, self.transition_rng)
        batch = {
            "obs": obs,
            "next_obs": next_obs[:, 0],
            "actions": actions[:, 0],
            "rewards": labels[:, 0],
            "terminals": labels[:, 0],
        }
        if horizon > 1:
            obs, next_obs, actions, labels = self._numpy_batch(batch_size, horizon, self.chunk_rng)
            batch.update(chunk_obs=obs, chunk_next_obs=next_obs, chunk_actions=actions,
                         chunk_rewards=labels, chunk_terminals=labels)
        return {key: torch.as_tensor(value, device=self.device) for key, value in batch.items()}


def make_offline_batches(task, device, seed, dataset_dir=None, *, discount=0.99, chunk_hit_fraction=0.0):
    """Load distinct official train and validation splits plus the frozen evaluator."""
    if task not in GOAL_GEOMETRY:
        raise ValueError(f"Offline goal relabeling does not support {task!r}.")

    import ogbench

    directory = {} if dataset_dir is None else {"dataset_dir": str(dataset_dir)}
    original_env, train_data, val_data = ogbench.make_env_and_datasets(
        task, compact_dataset=True, add_info=True, **directory
    )
    original_env.close()
    train_sampler = OfflineSampler(train_data, device, seed, discount, task=task,
                                  chunk_hit_fraction=chunk_hit_fraction)
    # The validation goal/anchor stream is common to all run seeds and methods.
    val_sampler = OfflineSampler(val_data, device, [0, 1], discount, task=task)
    del train_data, val_data
    eval_env = make_eval_env(task)
    expected = (eval_env.goal_dim, eval_env.action_space.shape[0])
    for sampler in (train_sampler, val_sampler):
        dims = (sampler.observations.shape[1], sampler.actions.shape[1])
        if dims != expected:
            eval_env.close()
            raise ValueError(f"Offline state/action dimensions {dims} differ from the frozen evaluator {expected}.")
    return train_sampler, val_sampler, eval_env
