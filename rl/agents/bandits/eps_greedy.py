# rl/agents/bandits/eps_greedy.py
import numpy as np
from rl.core.utils import argmax_random_tie


class EpsilonGreedyBanditAgent:
    def __init__(self, k: int, epsilon: float):
        self.k = k
        self.epsilon = epsilon

        self.q_est = None
        self.action_counts = None
        self.rng = None

    def start(self, rng: np.random.Generator):
        self.rng = rng
        self.q_est = np.zeros(self.k)
        self.action_counts = np.zeros(self.k)
        return self.select_action()

    def select_action(self):
        if self.rng.random() < self.epsilon:
            return self.rng.integers(self.k)
        return argmax_random_tie(self.q_est, self.rng)

    def step(self, action: int, reward: float):
        self.action_counts[action] += 1
        alpha = 1.0 / self.action_counts[action]
        self.q_est[action] += alpha * (reward - self.q_est[action])
        return self.select_action()


class EpsilonGreedyConstantStepAgent:
    def __init__(self, k: int, epsilon: float, alpha: float):
        self.k = k
        self.epsilon = epsilon
        self.alpha = alpha

        self.q_est = None
        self.rng = None

    def start(self, rng: np.random.Generator):
        self.rng = rng
        self.q_est = np.zeros(self.k)
        return self.select_action()

    def select_action(self):
        if self.rng.random() < self.epsilon:
            return self.rng.integers(self.k)
        return argmax_random_tie(self.q_est, self.rng)

    def step(self, action: int, reward: float):
        self.q_est[action] += self.alpha * (reward - self.q_est[action])
        return self.select_action()
