"""
src/exp_hyperparams.py
Hyperparameter sensitivity: vary n_bins, learning rate, epsilon decay.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import logging
import time
from itertools import product

from src.rl_environment import make_env, ACTION_NAMES
from src.rl_agent_qlearning import QLearningAgent, Q_CONFIG, discretize_obs

logger = logging.getLogger(__name__)

EVAL_EPISODES = 100

GRID = {
    'n_bins': [3, 4, 6, 8],
    'alpha': [0.05, 0.1, 0.2],
    'epsilon_decay': [0.995, 0.998, 0.999],
}


def evaluate_agent(agent, env):
    rewards = []
    for _ in range(EVAL_EPISODES):
        obs, _ = env.reset()
        total_r = 0
        for step in range(env.episode_length):
            key = discretize_obs(obs, agent.cfg['n_bins'])
            action = agent.select_action(key, greedy=True)
            obs, r, done, _, info = env.step(action)
            total_r += r
            if done:
                break
        rewards.append(total_r)
    return np.mean(rewards), np.std(rewards)


def run_hyperparams(processed_dir='data/cleaned'):
    pdir = Path(processed_dir)

    user_split = pd.read_parquet(pdir / 'user_split.parquet')
    train_users = set(user_split[user_split['user_split'] == 'train']['user_id'])
    test_users = set(user_split[user_split['user_split'] == 'test']['user_id'])

    train_env = make_env(processed_dir, episode_length=90, user_filter=train_users)
    test_env = make_env(processed_dir, episode_length=90, user_filter=test_users)

    # generate all combinations
    keys = list(GRID.keys())
    combos = list(product(*GRID.values()))
    logger.info(f"Testing {len(combos)} hyperparameter combinations …")

    results = []

    for i, combo in enumerate(combos):
        params = dict(zip(keys, combo))

        config = {
            **Q_CONFIG,
            'n_episodes': 3000,  # reduced for speed
            'n_bins': params['n_bins'],
            'alpha': params['alpha'],
            'epsilon_decay': params['epsilon_decay'],
        }

        t0 = time.time()
        agent = QLearningAgent(config=config)
        agent.train(train_env)
        train_time = time.time() - t0

        mean_r, std_r = evaluate_agent(agent, test_env)

        result = {
            **params,
            'mean_reward': mean_r,
            'std_reward': std_r,
            'n_states': len(agent.q_table),
            'train_time': train_time,
        }
        results.append(result)

        logger.info(
            f"  [{i+1}/{len(combos)}] bins={params['n_bins']} "
            f"α={params['alpha']} decay={params['epsilon_decay']} → "
            f"reward={mean_r:.1f} ± {std_r:.1f} | "
            f"states={len(agent.q_table):,} | {train_time:.0f}s"
        )

    results_df = pd.DataFrame(results)

    # ── Summary ──────────────────────────────────────────────
    logger.info(f"\n{'='*70}")
    logger.info(f" HYPERPARAMETER SENSITIVITY RESULTS")
    logger.info(f"{'='*70}")

    # best overall
    best = results_df.loc[results_df['mean_reward'].idxmax()]
    worst = results_df.loc[results_df['mean_reward'].idxmin()]

    logger.info(f"\n  Best:  bins={best['n_bins']:.0f}, "
                f"α={best['alpha']}, decay={best['epsilon_decay']} "
                f"→ reward={best['mean_reward']:.1f}")
    logger.info(f"  Worst: bins={worst['n_bins']:.0f}, "
                f"α={worst['alpha']}, decay={worst['epsilon_decay']} "
                f"→ reward={worst['mean_reward']:.1f}")
    logger.info(f"  Spread: {best['mean_reward'] - worst['mean_reward']:.1f}")

    # per-parameter sensitivity
    logger.info(f"\n  PER-PARAMETER SENSITIVITY:")
    for param in keys:
        logger.info(f"\n  {param}:")
        for val in GRID[param]:
            subset = results_df[results_df[param] == val]
            logger.info(
                f"    {val:<8} → reward={subset['mean_reward'].mean():>8.1f} "
                f"± {subset['mean_reward'].std():>5.1f} "
                f"(n={len(subset)})"
            )

    results_df.to_parquet(pdir / 'exp_hyperparams.parquet', index=False)
    logger.info(f"\n Saved exp_hyperparams.parquet")
    return results_df


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(name)s | %(levelname)s | %(message)s',
    )
    run_hyperparams()