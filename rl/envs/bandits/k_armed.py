# rl/envs/bandits/k_armed.py
import numpy as np


class KArmedBandit:
    def __init__(self, k: int = 10, stationary: bool = True):
        self.k = k
        self.stationary = stationary

        self.q_true = None
        self.optimal_action = None
        self.rng = None

    def reset(self, rng: np.random.Generator):
        self.rng = rng
        self.q_true = self.rng.normal(0.0, 1.0, size=self.k)
        self.optimal_action = int(np.argmax(self.q_true))
        return None  # no state

    def step(self, action: int):
        reward = self.rng.normal(self.q_true[action], 1.0)

        if not self.stationary:
            # random walk: q*(a) <- q*(a) + N(0, 0.01)
            self.q_true += self.rng.normal(0.0, 0.01, size=self.k)
            self.optimal_action = int(np.argmax(self.q_true))

        return None, reward, False, {}
