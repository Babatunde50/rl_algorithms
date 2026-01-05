# rl/core/utils.py
import numpy as np


def argmax_random_tie(values: np.ndarray, rng: np.random.Generator) -> int:
    """
    Argmax with random tie-breaking.
    Required for correct bandit behavior.
    """
    max_value = np.max(values)
    candidates = np.flatnonzero(values == max_value)
    return rng.choice(candidates)


def moving_average(x, window: int):
    if window <= 1:
        return x
    return np.convolve(x, np.ones(window) / window, mode="valid")
