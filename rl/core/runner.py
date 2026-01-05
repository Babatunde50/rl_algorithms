# rl/core/runner.py
from typing import Callable
from tqdm import trange


class ExperimentRunner:
    def __init__(
        self,
        env_factory: Callable,
        agent_factory: Callable,
        n_runs: int,
        n_episodes: int,
        seed_manager,
    ):
        self.env_factory = env_factory
        self.agent_factory = agent_factory
        self.n_runs = n_runs
        self.n_episodes = n_episodes
        self.seed_manager = seed_manager

    def run(self):
        all_returns = []

        for run_id in trange(self.n_runs, desc="Runs"):
            run_rng = self.seed_manager.spawn_run_rng(run_id)

            env = self.env_factory(run_rng)
            agent = self.agent_factory(run_rng)

            episode_returns = []

            for ep in range(self.n_episodes):
                ep_rng = self.seed_manager.spawn_episode_rng(run_id, ep)

                state = env.reset(ep_rng)
                action = agent.start(state)

                done = False
                total_reward = 0.0

                while not done:
                    next_state, reward, done, _ = env.step(action)
                    total_reward += reward

                    if done:
                        agent.end(reward)
                    else:
                        action = agent.step(reward, next_state)

                episode_returns.append(total_reward)

            all_returns.append(episode_returns)

        return all_returns
