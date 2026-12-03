import numpy as np
import torch


class Replay:
    """Ring buffer with contiguous chunks that never cross an episode boundary."""

    def __init__(self, capacity, obs_dim, action_dim):
        self.capacity = capacity
        self.count = 0
        self.episode = np.empty(capacity, dtype=np.int64)
        self.ends = np.empty(capacity, dtype=np.bool_)
        self.data = {
            "obs": np.empty((capacity, obs_dim), dtype=np.float32),
            "next_obs": np.empty((capacity, obs_dim), dtype=np.float32),
            "actions": np.empty((capacity, action_dim), dtype=np.float32),
            "rewards": np.empty((capacity, 1), dtype=np.float32),
            "terminals": np.empty((capacity, 1), dtype=np.float32),
        }

    def add(self, obs, next_obs, action, reward, terminated, truncated, episode):
        idx = self.count % self.capacity
        for key, value in zip(self.data, (obs, next_obs, action, reward, terminated), strict=True):
            self.data[key][idx] = value
        self.episode[idx] = episode
        self.ends[idx] = terminated or truncated
        self.count += 1

    def sample(self, batch_size, horizon, rng, device):
        first = max(0, self.count - self.capacity)
        last = self.count - horizon + 1
        if last <= first:
            return None
        primitive = rng.integers(first, self.count, size=batch_size) % self.capacity
        batch = {key: value[primitive] for key, value in self.data.items()}
        if horizon > 1:
            selected = []
            remaining = batch_size
            for _ in range(16):
                candidates = rng.integers(first, last, size=max(64, remaining * 2))
                before_tail = (candidates[:, None] + np.arange(horizon - 1)) % self.capacity
                same_episode = (self.episode[candidates % self.capacity]
                                == self.episode[(candidates + horizon - 1) % self.capacity])
                valid = candidates[same_episode & ~self.ends[before_tail].any(axis=1)][:remaining]
                selected.append(valid)
                remaining -= len(valid)
                if not remaining:
                    break
            if remaining:
                return None
            start = np.concatenate(selected)
            batch["chunk_obs"] = self.data["obs"][start % self.capacity]
            positions = (start[:, None] + np.arange(horizon)) % self.capacity
            for key in ("actions", "next_obs", "rewards", "terminals"):
                batch["chunk_" + key] = self.data[key][positions]
        return {key: torch.as_tensor(value, device=device) for key, value in batch.items()}
