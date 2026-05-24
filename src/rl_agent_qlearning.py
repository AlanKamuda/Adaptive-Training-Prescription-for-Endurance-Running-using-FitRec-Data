"""
src/rl_agent_qlearning.py
Tabular Q-learning agent with discretized state space.
"""
from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).parent.parent
print(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
import logging

from src.rl_environment import make_env, N_ACTIONS, ACTION_NAMES

logger = logging.getLogger(__name__)

# ── Hyperparameters ───────────────────────────────────────────
Q_CONFIG = dict(
    n_episodes=5000,
    alpha=0.1,              # learning rate
    gamma=0.99,             # discount factor
    epsilon_start=1.0,
    epsilon_end=0.05,
    epsilon_decay=0.998,    # per episode

    # state discretization bins
    n_bins=4,           # per dimension → 4^7 
)


def discretize_obs(obs, n_bins):
    """
    Convert continuous obs [0,1]^7 → tuple of ints for Q-table key.
    """
    bins = np.linspace(0, 1, n_bins + 1)[1:-1]  # n_bins-1 edges
    discrete = tuple(np.digitize(obs[i], bins) for i in range(len(obs)))
    return discrete


class QLearningAgent:
    def __init__(self, config=None):
        self.cfg = config or Q_CONFIG
        self.q_table = defaultdict(lambda: np.zeros(N_ACTIONS))
        self.epsilon = self.cfg['epsilon_start']

        # tracking
        self.episode_rewards = []
        self.episode_ctls = []


    def select_action(self, state_key, greedy=False):
        if not greedy and np.random.random() < self.epsilon:
            return np.random.randint(N_ACTIONS)
        
        # if state unseen, find nearest visited state
        if state_key not in self.q_table:
            if len(self.q_table) == 0:
                return 1  # default easy
            best_key = min(
                self.q_table.keys(),
                key=lambda k: sum((a - b) ** 2 for a, b in zip(k, state_key))
            )
            return int(np.argmax(self.q_table[best_key]))
        
        return int(np.argmax(self.q_table[state_key]))


    def update(self, state_key, action, reward, next_state_key, done):
        alpha = self.cfg['alpha']
        gamma = self.cfg['gamma']

        current_q = self.q_table[state_key][action]
        if done:
            target = reward
        else:
            target = reward + gamma * np.max(self.q_table[next_state_key])

        self.q_table[state_key][action] += alpha * (target - current_q)

    def decay_epsilon(self):
        self.epsilon = max(
            self.cfg['epsilon_end'],
            self.epsilon * self.cfg['epsilon_decay']
        )

    def train(self, env):
        cfg = self.cfg
        n_bins = cfg['n_bins']
        best_avg = -float('inf')

        for ep in range(cfg['n_episodes']):
            obs, _ = env.reset()
            state_key = discretize_obs(obs, n_bins)
            total_reward = 0

            for step in range(env.episode_length):
                action = self.select_action(state_key)
                next_obs, reward, terminated, truncated, info = env.step(action)
                next_key = discretize_obs(next_obs, n_bins)

                self.update(state_key, action, reward, next_key, terminated)

                state_key = next_key
                total_reward += reward

                if terminated:
                    break

            self.episode_rewards.append(total_reward)
            self.episode_ctls.append(info['CTL'])
            self.decay_epsilon()

            # logging
            if (ep + 1) % 500 == 0:
                recent_r = np.mean(self.episode_rewards[-500:])
                recent_ctl = np.mean(self.episode_ctls[-500:])
                n_states = len(self.q_table)

                if recent_r > best_avg:
                    best_avg = recent_r
                    marker = " ★"
                else:
                    marker = ""

                logger.info(
                    f"  Ep {ep+1:>5d} | "
                    f"reward={recent_r:>7.1f} | "
                    f"CTL={recent_ctl:>5.1f} | "
                    f"ε={self.epsilon:.3f} | "
                    f"states={n_states:,}{marker}"
                )

        return self

    def evaluate(self, env, n_episodes=100):
        """Run greedy policy, return stats."""
        rewards, ctls, tsbs = [], [], []
        action_counts = np.zeros(N_ACTIONS)
        n_bins = self.cfg['n_bins']

        for _ in range(n_episodes):
            obs, _ = env.reset()
            total_reward = 0

            for step in range(env.episode_length):
                state_key = discretize_obs(obs, n_bins)
                action = self.select_action(state_key, greedy=True)
                action_counts[action] += 1
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                if terminated:
                    break

            rewards.append(total_reward)
            ctls.append(info['CTL'])
            tsbs.append(info['TSB'])

        results = {
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'mean_final_ctl': np.mean(ctls),
            'mean_final_tsb': np.mean(tsbs),
            'action_distribution': {
                ACTION_NAMES[i]: action_counts[i] / action_counts.sum()
                for i in range(N_ACTIONS)
            },
        }
        return results


def run_qlearning(processed_dir='data/cleaned'):
    pdir = Path(processed_dir)

    logger.info("Building environment …")
    env = make_env(processed_dir, episode_length=90)

    logger.info(f"Training Q-learning agent ({Q_CONFIG['n_episodes']} episodes) …")
    agent = QLearningAgent()
    agent.train(env)

    logger.info(f"\nEvaluating greedy policy (100 episodes) …")
    results = agent.evaluate(env, n_episodes=100)

    # random baseline
    logger.info(f"Evaluating random baseline …")
    random_rewards = []
    random_ctls = []
    for _ in range(100):
        obs, _ = env.reset()
        total_r = 0
        for step in range(env.episode_length):
            action = env.action_space.sample()
            obs, r, done, _, info = env.step(action)
            total_r += r
            if done:
                break
        random_rewards.append(total_r)
        random_ctls.append(info['CTL'])

    logger.info(f"\n{'='*55}")
    logger.info(f" Q-LEARNING RESULTS")
    logger.info(f"{'='*55}")
    logger.info(f"\n  Q-learning agent:")
    logger.info(f"    Reward:    {results['mean_reward']:.1f} ± {results['std_reward']:.1f}")
    logger.info(f"    Final CTL: {results['mean_final_ctl']:.1f}")
    logger.info(f"    Final TSB: {results['mean_final_tsb']:.1f}")
    logger.info(f"\n  Random baseline:")
    logger.info(f"    Reward:    {np.mean(random_rewards):.1f} ± {np.std(random_rewards):.1f}")
    logger.info(f"    Final CTL: {np.mean(random_ctls):.1f}")

    improvement = (results['mean_reward'] - np.mean(random_rewards))
    logger.info(f"\n  Improvement over random: {improvement:+.1f}")

    logger.info(f"\n  Action distribution (greedy):")
    for zone, pct in results['action_distribution'].items():
        logger.info(f"    {zone:<12s}: {pct:.1%}")

    logger.info(f"\n  Q-table size: {len(agent.q_table):,} states visited")

    # save training curve
    curve = pd.DataFrame({
        'episode': range(len(agent.episode_rewards)),
        'reward': agent.episode_rewards,
        'final_ctl': agent.episode_ctls,
    })
    curve.to_parquet(pdir / 'qlearning_training_curve.parquet', index=False)
    logger.info(f"  Saved qlearning_training_curve.parquet")

    return agent, results


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(name)s | %(levelname)s | %(message)s',
    )
    agent, results = run_qlearning()