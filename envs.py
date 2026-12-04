"""State-based benchmark environments for the online off-policy protocol."""

from dataclasses import replace
from functools import cached_property

import gymnasium as gym
import numpy as np


SCENE_TASK = "scene-play-v0"
PUZZLE_TASK = "puzzle-3x3-play-v0"
GIANT_TASK = "pointmaze-giant-navigate-v0"
OGBENCH_TASKS = (
    "cube-single-play-v0",
    "pointmaze-medium-navigate-v0",
    "pointmaze-large-navigate-v0",
    "antmaze-medium-navigate-v0",
    "cube-double-play-v0",
    SCENE_TASK,
    PUZZLE_TASK,
    GIANT_TASK,
)
MUJOCO_TASKS = ("HalfCheetah-v5", "Ant-v5")
TASKS = OGBENCH_TASKS + MUJOCO_TASKS


class GoalObservation(gym.Wrapper):
    """Present OGBench's state and episode goal as one float32 vector."""

    def __init__(self, env):
        super().__init__(env)
        self.goal_count = env.unwrapped.num_tasks
        self._goal_rng = np.random.default_rng()
        self._goal = None
        state_size = gym.spaces.flatdim(env.observation_space)
        self.goal_dim = state_size
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, (2 * state_size,), dtype=np.float32
        )

    def _observation(self, state):
        return np.concatenate((np.asarray(state, dtype=np.float32).ravel(), self._goal))

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._goal_rng = np.random.default_rng(seed)
        options = {} if options is None else dict(options)
        if "task_id" not in options and "task_info" not in options:
            options["task_id"] = int(self._goal_rng.integers(1, self.goal_count + 1))
        episode_seed = seed if seed is not None else int(self._goal_rng.integers(2**32))
        noise_seed, action_seed = np.random.SeedSequence(episode_seed).generate_state(2)
        self.env.action_space.seed(int(action_seed))
        # OGBench navigation draws its reset jitter from the legacy global RNG.
        numpy_state = np.random.get_state()
        np.random.seed(noise_seed)
        try:
            observation, info = self.env.reset(seed=episode_seed, options=options)
        finally:
            np.random.set_state(numpy_state)
        self._goal = np.array(info["goal"], dtype=np.float32, copy=True).ravel()
        return self._observation(observation), info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        return self._observation(observation), reward, terminated, truncated, info


class FloatObservation(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        bounds = env.observation_space
        self.observation_space = gym.spaces.Box(
            bounds.low.ravel(), bounds.high.ravel(), dtype=np.float32
        )

    def observation(self, observation):
        return np.asarray(observation, dtype=np.float32).ravel()


def _environment(task, dataset_dir):
    if task in OGBENCH_TASKS:
        import ogbench

        if task in ("cube-single-play-v0", "cube-double-play-v0", SCENE_TASK, PUZZLE_TASK):
            if task == SCENE_TASK:
                from ogbench.manipspace.envs.scene_env import SceneEnv as ManipulationEnv
            elif task == PUZZLE_TASK:
                from ogbench.manipspace.envs.puzzle_env import PuzzleEnv as ManipulationEnv
            else:
                from ogbench.manipspace.envs.cube_env import CubeEnv as ManipulationEnv

            class SeededManipulation(ManipulationEnv):
                # The original property returns a fresh Box for each reset-time sample.
                @cached_property
                def action_space(self):
                    return super().action_space

            env_id = task.replace("-play-", "-")
            env = gym.make(replace(gym.spec(env_id), entry_point=SeededManipulation))
        else:
            options = {} if dataset_dir is None else {"dataset_dir": dataset_dir}
            env = ogbench.make_env_and_datasets(task, env_only=True, **options)
        return GoalObservation(env)
    if task in MUJOCO_TASKS:
        env = gym.make(task)
        return FloatObservation(gym.wrappers.RescaleAction(env, -1.0, 1.0))
    raise ValueError(f"Unknown task {task!r}. Choose from {', '.join(TASKS)}.")


def make_benchmark(task, dataset_dir=None):
    """Return separate training and evaluation environments for pure online RL."""
    train_env = _environment(task, dataset_dir)
    try:
        eval_env = _environment(task, dataset_dir)
    except Exception:
        train_env.close()
        raise
    return train_env, None, eval_env


def make_eval_env(task):
    return _environment(task, dataset_dir=None)
