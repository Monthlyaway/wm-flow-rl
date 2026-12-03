"""Official OGBench state train/validation data and future-goal relabeling."""

import numpy as np
import torch

from envs import make_eval_env


TASK = "cube-single-play-v0"
POINTMAZE_TASK = "pointmaze-medium-navigate-v0"
GOAL_GEOMETRY = {
    TASK: (slice(14, 17), 3, 0.04),  # Cube object XYZ from OGBench's reward relabeler.
    POINTMAZE_TASK: (slice(0, 2), 2, 1.0),  # PointMaze agent XY and simulator success radius.
}


class OfflineSampler:
    """Seeded transition and episode-safe action-chunk sampling."""

    def __init__(self, data, device, seed, discount=0.99, *, task=TASK):
        if not 0 <= discount < 1:
            raise ValueError("Geometric future-goal discount must be in [0, 1).")
        position_slice, position_dim, self.goal_tolerance = GOAL_GEOMETRY[task]
        self.observations = np.asarray(data["observations"], dtype=np.float32)
        self.actions = np.asarray(data["actions"], dtype=np.float32)
        self.achieved_positions = np.ascontiguousarray(data["qpos"][:, position_slice])
        valid = np.asarray(data["valids"], dtype=bool)
        size = len(self.observations)
        if (self.observations.ndim != 2 or self.actions.ndim != 2
                or len(self.actions) != size or self.achieved_positions.shape != (size, position_dim)
                or valid.shape != (size,) or size == 0 or valid[-1]):
            raise ValueError("Malformed OGBench compact state dataset or missing final-state marker.")
        self.indices = np.arange(size)
        finals = np.flatnonzero(~valid)
        self.final_indices = finals[np.searchsorted(finals, self.indices)]
        self.max_horizons = self.final_indices - self.indices
        self.available = {}
        transitions, chunks = np.random.SeedSequence(seed).spawn(2)
        self.transition_rng = np.random.default_rng(transitions)
        self.chunk_rng = np.random.default_rng(chunks)
        self.discount = discount
        self.device = device
        self.trajectory_count = len(finals)
        self.transition_count = int(valid.sum())

    def _relabeled_indices(self, batch_size, horizon, rng):
        if horizon not in self.available:
            self.available[horizon] = self.indices[self.max_horizons >= horizon]
        eligible = self.available[horizon]
        if not len(eligible):
            raise ValueError(f"Dataset has no complete {horizon}-step action chunks.")

        # Resample chunks that would continue after a goal success. The physical
        # episode boundary is already enforced by eligible starts and goal indices.
        remaining = batch_size
        sampled_starts, sampled_goals, sampled_hits = [], [], []
        offsets = np.arange(1, horizon + 1)
        for _ in range(64):
            count = remaining if horizon == 1 else max(32, 4 * remaining)
            starts = rng.choice(eligible, size=count, replace=True)
            ahead = rng.geometric(p=1 - self.discount, size=count)
            goals = starts + np.minimum(ahead, self.max_horizons[starts])
            successors = self.achieved_positions[starts[:, None] + offsets]
            distances = np.linalg.norm(successors - self.achieved_positions[goals, None], axis=-1)
            hits = distances <= self.goal_tolerance
            accepted = np.flatnonzero(~hits[:, :-1].any(axis=1))[:remaining]
            sampled_starts.append(starts[accepted])
            sampled_goals.append(goals[accepted])
            sampled_hits.append(hits[accepted])
            remaining -= len(accepted)
            if not remaining:
                return np.concatenate(sampled_starts), np.concatenate(sampled_goals), np.concatenate(sampled_hits)
        raise RuntimeError(f"Could not sample {batch_size} {horizon}-step chunks without crossing a goal hit.")

    def _numpy_batch(self, batch_size, horizon, rng):
        starts, goals, hits = self._relabeled_indices(batch_size, horizon, rng)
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


def make_offline_batches(task, device, seed, dataset_dir=None, *, discount=0.99):
    """Load distinct official train and validation splits plus the frozen evaluator."""
    if task not in GOAL_GEOMETRY:
        raise ValueError(f"Offline goal relabeling does not support {task!r}.")

    import ogbench

    directory = {} if dataset_dir is None else {"dataset_dir": str(dataset_dir)}
    original_env, train_data, val_data = ogbench.make_env_and_datasets(
        task, compact_dataset=True, add_info=True, **directory
    )
    original_env.close()
    train_sampler = OfflineSampler(train_data, device, seed, discount, task=task)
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
