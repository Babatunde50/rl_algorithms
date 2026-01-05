# rl/core/rng.py
import numpy as np
from dataclasses import dataclass


@dataclass
class SeedManager:
    base_seed: int

    def __post_init__(self):
        self._global_rng = np.random.default_rng(self.base_seed)

    def global_rng(self) -> np.random.Generator:
        """Global RNG (for experiment-level randomness)."""
        return self._global_rng

    def spawn_run_rng(self, run_id: int) -> np.random.Generator:
        """Independent RNG per run."""
        seed = self.base_seed + 10_000 * run_id
        return np.random.default_rng(seed)

    def spawn_episode_rng(self, run_id: int, episode_id: int) -> np.random.Generator:
        """Independent RNG per episode."""
        seed = self.base_seed + 10_000 * run_id + episode_id
        return np.random.default_rng(seed)
