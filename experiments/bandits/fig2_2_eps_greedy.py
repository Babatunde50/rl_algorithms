# experiments/bandits/fig2_2_eps_greedy.py
import numpy as np
from pathlib import Path

from rl.core.rng import SeedManager
from rl.core.logger import Logger
from rl.core.plot import Plotter
from rl.envs.bandits.k_armed import KArmedBandit
from rl.agents.bandits.eps_greedy import EpsilonGreedyBanditAgent


def run_experiment(epsilon, n_runs=2000, n_steps=1000):
    seed_manager = SeedManager(123)
    rewards = np.zeros((n_runs, n_steps))
    optimal = np.zeros((n_runs, n_steps))

    for run in range(n_runs):
        rng = seed_manager.spawn_run_rng(run)
        env = KArmedBandit(k=10, stationary=True)
        env.reset(rng)

        agent = EpsilonGreedyBanditAgent(k=10, epsilon=epsilon)
        agent.start(rng)

        for t in range(n_steps):
            action = agent.select_action()
            _, reward, _, _ = env.step(action)
            agent.step(action, reward)

            rewards[run, t] = reward
            optimal[run, t] = 1 if action == env.optimal_action else 0

    return rewards.mean(axis=0), optimal.mean(axis=0)


def main():
    output_dir = Path("results/fig2_2")
    output_dir.mkdir(parents=True, exist_ok=True)

    epsilons = [0.0, 0.01, 0.1]
    curves_reward = {}
    curves_optimal = {}

    for eps in epsilons:
        avg_r, pct_opt = run_experiment(eps)
        curves_reward[f"ε={eps}"] = avg_r
        curves_optimal[f"ε={eps}"] = pct_opt * 100

    plotter = Plotter(output_dir)

    plotter.plot_curves(
        curves_reward,
        xlabel="Steps",
        ylabel="Average Reward",
        title="ε-Greedy Action-Value Methods",
        filename="avg_reward_vs_steps.png",
    )

    plotter.plot_curves(
        curves_optimal,
        xlabel="Steps",
        ylabel="% Optimal Action",
        title="ε-Greedy Action-Value Methods",
        filename="pct_optimal_vs_steps.png",
    )


if __name__ == "__main__":
    main()
