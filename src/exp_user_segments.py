"""
src/exp_user_segments.py
Does RL work better for high-volume vs casual runners?
Segment users, train/evaluate separately.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import logging

from src.rl_environment import make_env, ACTION_NAMES
from src.rl_agent_qlearning import QLearningAgent, Q_CONFIG

logger = logging.getLogger(__name__)

EVAL_EPISODES = 100


def segment_users(profiles):
    """Split users into segments based on training volume."""
    med_workouts = profiles['avg_workouts_per_week'].median()
    med_distance = profiles['avg_distance_m'].median()

    profiles = profiles.copy()
    profiles['volume_segment'] = np.where(
        profiles['avg_workouts_per_week'] >= med_workouts, 'high_freq', 'low_freq'
    )
    profiles['distance_segment'] = np.where(
        profiles['avg_distance_m'] >= med_distance, 'long', 'short'
    )
    profiles['combined_segment'] = np.where(
        (profiles['volume_segment'] == 'high_freq') &
        (profiles['distance_segment'] == 'long'),
        'serious', np.where(
            (profiles['volume_segment'] == 'low_freq') &
            (profiles['distance_segment'] == 'short'),
            'casual', 'moderate'
        )
    )
    return profiles


def evaluate_on_segment(env, agent, n_episodes=EVAL_EPISODES):
    """Evaluate agent on given env."""
    rewards, ctls, injury = [], [], []

    for _ in range(n_episodes):
        obs, _ = env.reset()
        total_r = 0
        ep_injury = 0
        for step in range(env.episode_length):
            from src.rl_agent_qlearning import discretize_obs
            key = discretize_obs(obs, agent.cfg['n_bins'])
            action = agent.select_action(key, greedy=True)
            obs, r, done, _, info = env.step(action)
            total_r += r
            if info['TSB'] < -25:
                ep_injury += 1
            if done:
                break
        rewards.append(total_r)
        ctls.append(info['CTL'])
        injury.append(ep_injury)

    return {
        'mean_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'mean_ctl': np.mean(ctls),
        'mean_injury': np.mean(injury),
    }


def run_user_segments(processed_dir='data/cleaned'):
    pdir = Path(processed_dir)

    profiles = pd.read_parquet(pdir / 'user_profiles.parquet')
    user_split = pd.read_parquet(pdir / 'user_split.parquet')

    train_users = set(user_split[user_split['user_split'] == 'train']['user_id'])
    test_users = set(user_split[user_split['user_split'] == 'test']['user_id'])

    profiles = segment_users(profiles)

    # train one global agent
    logger.info("Training global Q-learning agent …")
    train_env = make_env(processed_dir, episode_length=90, user_filter=train_users)
    agent = QLearningAgent(config={**Q_CONFIG, 'n_bins': 4})
    agent.train(train_env)

    # evaluate per segment on test users
    test_profiles = profiles[profiles['user_id'].isin(test_users)]
    segments = ['casual', 'moderate', 'serious']

    results = []

    for seg in segments:
        seg_users = set(
            test_profiles[test_profiles['combined_segment'] == seg]['user_id']
        )

        if len(seg_users) < 3:
            logger.info(f"  Segment '{seg}': only {len(seg_users)} users, skipping")
            continue

        seg_env = make_env(processed_dir, episode_length=90, user_filter=seg_users)

        # RL agent
        rl_res = evaluate_on_segment(seg_env, agent)

        # random baseline
        random_rewards = []
        for _ in range(EVAL_EPISODES):
            obs, _ = seg_env.reset()
            total_r = 0
            for step in range(seg_env.episode_length):
                obs, r, done, _, info = seg_env.step(seg_env.action_space.sample())
                total_r += r
                if done:
                    break
            random_rewards.append(total_r)

        improvement = rl_res['mean_reward'] - np.mean(random_rewards)

        seg_stats = test_profiles[test_profiles['combined_segment'] == seg]
        results.append({
            'segment': seg,
            'n_users': len(seg_users),
            'avg_workouts_week': seg_stats['avg_workouts_per_week'].mean(),
            'avg_distance_m': seg_stats['avg_distance_m'].mean(),
            'rl_reward': rl_res['mean_reward'],
            'rl_ctl': rl_res['mean_ctl'],
            'rl_injury': rl_res['mean_injury'],
            'random_reward': np.mean(random_rewards),
            'improvement': improvement,
            'improvement_pct': improvement / abs(np.mean(random_rewards)) * 100
                              if np.mean(random_rewards) != 0 else 0,
        })

        logger.info(
            f"  {seg:<10s}: {len(seg_users)} users | "
            f"RL={rl_res['mean_reward']:.1f} | "
            f"Random={np.mean(random_rewards):.1f} | "
            f"Improvement={improvement:+.1f} ({results[-1]['improvement_pct']:+.0f}%)"
        )

    results_df = pd.DataFrame(results)

    logger.info(f"\n{'='*65}")
    logger.info(f" USER SEGMENTATION RESULTS")
    logger.info(f"{'='*65}")
    logger.info(f"\n  {'Segment':<10s} {'N':>4s} {'Wk/wk':>6s} {'Dist(m)':>8s} "
                f"{'RL':>8s} {'Random':>8s} {'Δ':>8s} {'%':>6s}")
    logger.info(f"  {'-'*60}")

    for _, r in results_df.iterrows():
        logger.info(
            f"  {r['segment']:<10s} {r['n_users']:>4.0f} "
            f"{r['avg_workouts_week']:>6.1f} {r['avg_distance_m']:>8.0f} "
            f"{r['rl_reward']:>8.1f} {r['random_reward']:>8.1f} "
            f"{r['improvement']:>+8.1f} {r['improvement_pct']:>+5.0f}%"
        )

    results_df.to_parquet(pdir / 'exp_user_segments.parquet', index=False)
    logger.info(f"\n Saved exp_user_segments.parquet")
    return results_df


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(name)s | %(levelname)s | %(message)s',
    )
    run_user_segments()