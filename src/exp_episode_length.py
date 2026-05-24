"""
src/exp_episode_length.py
Compare RL performance across different planning horizons.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import logging
import time

from src.rl_environment import make_env, ACTION_NAMES
from src.rl_agent_qlearning import QLearningAgent, Q_CONFIG

logger = logging.getLogger(__name__)

EVAL_EPISODES = 200
EPISODE_LENGTHS = [30, 60, 90, 120, 180]


def run_episode_length(processed_dir='data/cleaned'):
    pdir = Path(processed_dir)

    user_split = pd.read_parquet(pdir / 'user_split.parquet')
    train_users = set(user_split[user_split['user_split'] == 'train']['user_id'])
    test_users = set(user_split[user_split['user_split'] == 'test']['user_id'])

    results = []

    for ep_len in EPISODE_LENGTHS:
        logger.info(f"\n{'='*50}")
        logger.info(f" EPISODE LENGTH: {ep_len} days")
        logger.info(f"{'='*50}")

        train_env = make_env(processed_dir, episode_length=ep_len,
                            user_filter=train_users)
        test_env = make_env(processed_dir, episode_length=ep_len,
                           user_filter=test_users)

        # train
        t0 = time.time()
        agent = QLearningAgent(config={**Q_CONFIG, 'n_bins': 4})
        agent.train(train_env)
        train_time = time.time() - t0

        # evaluate RL
        rl_rewards, rl_ctls, rl_injury = [], [], []
        action_counts = np.zeros(len(ACTION_NAMES))

        for _ in range(EVAL_EPISODES):
            obs, _ = test_env.reset()
            total_r = 0
            ep_injury = 0
            for step in range(test_env.episode_length):
                from src.rl_agent_qlearning import discretize_obs
                key = discretize_obs(obs, agent.cfg['n_bins'])
                action = agent.select_action(key, greedy=True)
                action_counts[action] += 1
                obs, r, done, _, info = test_env.step(action)
                total_r += r
                if info['TSB'] < -25:
                    ep_injury += 1
                if done:
                    break
            rl_rewards.append(total_r)
            rl_ctls.append(info['CTL'])
            rl_injury.append(ep_injury)

        # random baseline
        rand_rewards = []
        for _ in range(EVAL_EPISODES):
            obs, _ = test_env.reset()
            total_r = 0
            for step in range(test_env.episode_length):
                obs, r, done, _, info = test_env.step(test_env.action_space.sample())
                total_r += r
                if done:
                    break
            rand_rewards.append(total_r)

        improvement = np.mean(rl_rewards) - np.mean(rand_rewards)
        # normalize by episode length for fair comparison
        reward_per_day = np.mean(rl_rewards) / ep_len
        injury_per_day = np.mean(rl_injury) / ep_len

        results.append({
            'episode_length': ep_len,
            'rl_reward': np.mean(rl_rewards),
            'rl_std': np.std(rl_rewards),
            'random_reward': np.mean(rand_rewards),
            'improvement': improvement,
            'reward_per_day': reward_per_day,
            'mean_ctl': np.mean(rl_ctls),
            'mean_injury': np.mean(rl_injury),
            'injury_per_day': injury_per_day,
            'rest_pct': action_counts[0] / action_counts.sum(),
            'train_time': train_time,
            'n_states': len(agent.q_table),
        })

        logger.info(
            f"  RL: {np.mean(rl_rewards):.1f} | "
            f"Random: {np.mean(rand_rewards):.1f} | "
            f"Δ: {improvement:+.1f} | "
            f"R/day: {reward_per_day:.2f} | "
            f"CTL: {np.mean(rl_ctls):.1f} | "
            f"Injury/day: {injury_per_day:.2f}"
        )

    results_df = pd.DataFrame(results)

    logger.info(f"\n{'='*70}")
    logger.info(f" EPIexp_hyperparamsSODE LENGTH COMPARISON")
    logger.info(f"{'='*70}")
    logger.info(f"\n  {'Days':>5s} {'RL Reward':>10s} {'Random':>8s} {'Δ':>8s} "
                f"{'R/day':>7s} {'CTL':>6s} {'Inj/day':>8s} {'Rest%':>6s}")
    logger.info(f"  {'-'*62}")

    for _, r in results_df.iterrows():
        logger.info(
            f"  {r['episode_length']:>5.0f} "
            f"{r['rl_reward']:>10.1f} {r['random_reward']:>8.1f} "
            f"{r['improvement']:>+8.1f} "
            f"{r['reward_per_day']:>7.2f} "
            f"{r['mean_ctl']:>6.1f} "
            f"{r['injury_per_day']:>8.3f} "
            f"{r['rest_pct']:>6.1%}"
        )

    results_df.to_parquet(pdir / 'exp_episode_length.parquet', index=False)
    logger.info(f"\n Saved exp_episode_length.parquet")
    return results_df


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(name)s | %(levelname)s | %(message)s',
    )
    run_episode_length()