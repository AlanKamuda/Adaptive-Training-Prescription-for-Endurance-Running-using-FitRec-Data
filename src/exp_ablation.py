"""
src/exp_ablation.py
Ablation study: remove each reward component one at a time,
measure impact on Q-learning agent performance.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from copy import deepcopy
import logging
import time

from src.rl_environment import make_env, ACTION_NAMES
from src.rl_reward import REWARD_CONFIG
from src.rl_agent_qlearning import QLearningAgent, Q_CONFIG

logger = logging.getLogger(__name__)

EVAL_EPISODES = 200
TRAIN_EPISODES = 5000


def make_ablated_config(component_to_remove):
    """Zero out one reward component."""
    cfg = deepcopy(REWARD_CONFIG)

    ablations = {
        'full': {},  # no changes — baseline
        'no_ctl_growth': {'ctl_growth_weight': 0.0},
        'no_tsb_penalty': {
            'tsb_penalty_weight': 0.0,
            'tsb_critical_penalty': 0.0,
        },
        'no_monotony': {'monotony_penalty': 0.0},
        'no_weekly_cap': {'weekly_cap_penalty': 0.0},
        'no_rest_logic': {'rest_bonus': 0.0, 'rest_penalty': 0.0},
        'no_back_to_back': {'back_to_back_hard_penalty': 0.0},
        'no_terminal': {'terminal_ctl_weight': 0.0, 'terminal_tsb_bonus': 0.0,
                        'terminal_vo2max_weight': 0.0},
        'no_vo2max_terminal': {  # ADD THIS ENTIRE BLOCK
            'terminal_vo2max_weight': 0.0,
        },
        'no_diversity': {},  # if diversity bonus exists
    }

    changes = ablations.get(component_to_remove, {})
    cfg.update(changes)
    return cfg


def train_and_evaluate(env, reward_config, label):
    """Train Q-learning with given reward config, evaluate."""
    # monkey-patch the reward config
    import src.rl_reward as reward_module
    original_config = reward_module.REWARD_CONFIG.copy()
    reward_module.REWARD_CONFIG.update(reward_config)

    try:
        agent = QLearningAgent(config={**Q_CONFIG, 'n_episodes': TRAIN_EPISODES, 'n_bins': 4})
        agent.train(env)
        
        # evaluate
        rewards, ctls, tsbs, injury_days = [], [], [], []
        action_counts = np.zeros(len(ACTION_NAMES))

        for _ in range(EVAL_EPISODES):
            obs, _ = env.reset()
            total_r = 0
            ep_injury = 0

            for step in range(env.episode_length):
                from src.rl_agent_qlearning import discretize_obs
                key = discretize_obs(obs, agent.cfg['n_bins'])
                action = agent.select_action(key, greedy=True)
                action_counts[action] += 1
                obs, r, done, _, info = env.step(action)
                total_r += r
                if info['TSB'] < -25:
                    ep_injury += 1
                if done:
                    break

            rewards.append(total_r)
            ctls.append(info['CTL'])
            tsbs.append(info['TSB'])
            injury_days.append(ep_injury)

    finally:
        # restore original config
        reward_module.REWARD_CONFIG.update(original_config)

    return {
        'label': label,
        'mean_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'mean_ctl': np.mean(ctls),
        'mean_tsb': np.mean(tsbs),
        'mean_injury_days': np.mean(injury_days),
        'action_dist': {
            ACTION_NAMES[i]: action_counts[i] / action_counts.sum()
            for i in range(len(ACTION_NAMES))
        },
        'rest_pct': action_counts[0] / action_counts.sum(),
        'n_states': len(agent.q_table),
    }


def run_ablation(processed_dir='data/cleaned'):
    pdir = Path(processed_dir)

    user_split = pd.read_parquet(pdir / 'user_split.parquet')
    train_users = set(user_split[user_split['user_split'] == 'train']['user_id'])
    test_users = set(user_split[user_split['user_split'] == 'test']['user_id'])

    logger.info("Building environments …")
    #train_env = make_env(processed_dir, episode_length=90, user_filter=train_users)

    train_env = make_env(processed_dir, episode_length=90,
                         user_filter=train_users, use_vo2max=True)
    test_env = make_env(processed_dir, episode_length=90,
                        user_filter=test_users, use_vo2max=True)
    #test_env = make_env(processed_dir, episode_length=90, user_filter=test_users)

    ablations = [
        'full',
        'no_ctl_growth',
        'no_tsb_penalty',
        'no_monotony',
        'no_weekly_cap',
        'no_rest_logic',
        'no_back_to_back',
        'no_terminal',
        'no_vo2max_terminal',
    ]

    results = []

    for ablation in ablations:
        logger.info(f"\n{'='*50}")
        logger.info(f" ABLATION: {ablation}")
        logger.info(f"{'='*50}")

        t0 = time.time()
        cfg = make_ablated_config(ablation)

        # train on train env
        res = train_and_evaluate(train_env, cfg, ablation)

        # also evaluate on test env with same agent? 
        # for simplicity, train and eval on train_env (within-sample)
        elapsed = time.time() - t0

        res['train_time'] = elapsed
        results.append(res)

        logger.info(
            f"  Reward: {res['mean_reward']:.1f} ± {res['std_reward']:.1f} | "
            f"CTL: {res['mean_ctl']:.1f} | "
            f"Injury: {res['mean_injury_days']:.1f} | "
            f"Rest: {res['rest_pct']:.1%} | "
            f"Time: {elapsed:.0f}s"
        )

    # ── Summary ──────────────────────────────────────────────
    results_df = pd.DataFrame(results)
    baseline = results_df[results_df['label'] == 'full'].iloc[0]

    logger.info(f"\n{'='*70}")
    logger.info(f" ABLATION STUDY RESULTS")
    logger.info(f"{'='*70}")

    logger.info(f"\n  {'Component':<20s} {'Reward':>10s} {'Δ Reward':>10s} "
                f"{'CTL':>7s} {'Injury':>8s} {'Rest%':>7s}")
    logger.info(f"  {'-'*65}")

    for _, row in results_df.iterrows():
        delta = row['mean_reward'] - baseline['mean_reward']
        marker = " ⚠️" if abs(delta) > 50 else ""
        logger.info(
            f"  {row['label']:<20s} {row['mean_reward']:>10.1f} "
            f"{delta:>+10.1f} "
            f"{row['mean_ctl']:>7.1f} "
            f"{row['mean_injury_days']:>8.1f} "
            f"{row['rest_pct']:>7.1%}{marker}"
        )

    # impact ranking
    logger.info(f"\n IMPACT RANKING (most to least critical):")
    impacts = []
    for _, row in results_df.iterrows():
        if row['label'] == 'full':
            continue
        delta = baseline['mean_reward'] - row['mean_reward']
        impacts.append((row['label'], delta))

    impacts.sort(key=lambda x: abs(x[1]), reverse=True)
    for i, (label, delta) in enumerate(impacts):
        direction = "hurts" if delta > 0 else "helps (removing improves!)"
        logger.info(f"  {i+1}. {label:<20s}: Δ={delta:>+8.1f} — removing {direction}")

    # save
    # flatten action_dist for saving
    for row in results:
        for zone, pct in row.pop('action_dist').items():
            row[f'action_{zone}'] = pct

    save_df = pd.DataFrame(results)
    save_df.to_parquet(pdir / 'exp_ablation.parquet', index=False)
    logger.info(f"\n Saved exp_ablation.parquet")

    return save_df


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(name)s | %(levelname)s | %(message)s',
    )
    run_ablation()