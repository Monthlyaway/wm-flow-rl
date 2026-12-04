"""Optional goal features shared by training and checkpoint inference."""

from torch import Tensor


MODES = ("full", "cube-xyz")
CUBE_TASK = "cube-single-play-v0"
CUBE_STATE_DIM = 28
CUBE_OBS_DIM = 2 * CUBE_STATE_DIM
CUBE_GOAL_XYZ = slice(CUBE_STATE_DIM + 19, CUBE_STATE_DIM + 22)
OBSERVATION_KEYS = ("obs", "next_obs", "chunk_obs", "chunk_next_obs")


def validate_goal_features(mode: str, task: str | None, obs_dim: int | None = None) -> None:
    if mode not in MODES:
        raise ValueError(f"Unknown goal features {mode!r}; expected one of {MODES}.")
    if mode == "cube-xyz" and (task != CUBE_TASK or obs_dim not in (None, CUBE_OBS_DIM)):
        raise ValueError(f"cube-xyz requires {CUBE_TASK!r} and {CUBE_OBS_DIM} input features.")


def encode_observation(observation: Tensor, mode: str = "full") -> Tensor:
    if mode == "full":
        return observation
    if mode != "cube-xyz" or observation.ndim == 0 or observation.shape[-1] != CUBE_OBS_DIM:
        raise ValueError(f"Cannot encode observation of shape {tuple(observation.shape)} as {mode!r}.")
    encoded = observation.clone()
    encoded[..., CUBE_STATE_DIM:CUBE_GOAL_XYZ.start].zero_()
    encoded[..., CUBE_GOAL_XYZ.stop:].zero_()
    return encoded


def encode_batch(batch: dict[str, Tensor], mode: str = "full") -> dict[str, Tensor]:
    if mode == "full":
        return batch
    encoded = batch.copy()
    for key in OBSERVATION_KEYS:
        if key in encoded:
            encoded[key] = encode_observation(batch[key], mode)
    return encoded
