"""
src/eval_simulated.py
Run 90-day forward simulations per user with each policy.
Compare final CTL, TSB, injury-penalty days, rest distribution.
Statistical tests (Wilcoxon signed-rank, bootstrap CI, effect sizes).
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
import logging
from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).parent.parent
print(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from src.rl_environment import make_env, ACTION_NAMES, N_ACTIONS
from src.rl_agent_qlearning import QLearningAgent, discretize_obs, Q_CONFIG
from src.rl_agent_policy_gradient import PolicyGradientAgent
from src.heuristic_prescriptor import prescribe
import torch

logger = logging.getLogger(__name__)

N_SIMS_PER_USER = 5       # repeat per user for variance
EPISODE_LENGTH = 90
TSB_INJURY_THRESHOLD = -25


def run_episode(env, policy_fn, user_id):
    """Run one episode with a given policy function. Returns trajectory."""
    obs, _ = env.reset(options={'user_id': user_id})
    trajectory = []
    total_reward = 0

    for day in range(env.episode_length):
        action = policy_fn(obs, env.state_dict)
        next_obs, reward, terminated, truncated, info = env.step(action)

        trajectory.append({
            'day': day,
            'action': action,
            'zone': info['zone'],
            'trimp': info['trimp'],
            'CTL': info['CTL'],
            'ATL': info['ATL'],
            'TSB': info['TSB'],
            'reward': reward,
        })
        total_reward += reward
        obs = next_obs

        if terminated:
            break

    traj_df = pd.DataFrame(trajectory)

    # summary metrics
    return {
        'total_reward': total_reward,
        'final_ctl': traj_df.iloc[-1]['CTL'],
        'final_tsb': traj_df.iloc[-1]['TSB'],
        'ctl_gain': traj_df.iloc[-1]['CTL'] - traj_df.iloc[0]['CTL'],
        'max_ctl': traj_df['CTL'].max(),
        'min_tsb': traj_df['TSB'].min(),
        'injury_days': (traj_df['TSB'] < TSB_INJURY_THRESHOLD).sum(),
        'rest_days': (traj_df['action'] == 0).sum(),
        'n_unique_zones': traj_df['zone'].nunique(),
        'total_trimp': traj_df['trimp'].sum(),
    }, traj_df


def make_q_policy(agent):
    """Create policy function from Q-learning agent."""
    def policy(obs, state_dict):
        key = discretize_obs(obs, agent.cfg['n_bins'])
        return agent.select_action(key, greedy=True)
    return policy


def make_pg_policy(agent):
    """Create policy function from PG agent."""
    def policy(obs, state_dict):
        obs_t = torch.tensor(obs, dtype=torch.float32)
        return agent.policy.get_action(obs_t, greedy=True)
    return policy


def make_heuristic_policy(user_avg_trimp):
    """Create policy function from heuristic prescriptor."""
    zone_to_action = {z: i for i, z in enumerate(ACTION_NAMES)}

    def policy(obs, state_dict):
        s = state_dict
        ctx = {
            'CTL': s['CTL'],
            'ATL': s['ATL'],
            'TSB': s['TSB'],
            'current_week_trimp': s['week_trimp'],
            'prev_week_trimp': s['prev_week_trimp'],
            'last_zone': ACTION_NAMES[s['last_zone']],
            'days_since': s['days_since'],
            'hard_last3': sum(1 for z in s['recent_zones'][-3:] if z in [4, 5]),
        }

        recent = s['recent_zones'][-14:]
        fake_past = pd.DataFrame({
            'date': pd.date_range(end=pd.Timestamp.now(), periods=len(recent), freq='D'),
            'zone': [ACTION_NAMES[z] for z in recent],
        })
        current_date = fake_past['date'].iloc[-1] + pd.Timedelta(days=1)

        zone_rx, _, _ = prescribe(ctx, user_avg_trimp, fake_past, current_date)
        return zone_to_action.get(zone_rx, 1)

    return policy


def make_random_policy():
    """Random baseline."""
    def policy(obs, state_dict):
        return np.random.randint(N_ACTIONS)
    return policy


def cohens_d(x, y):
    """Effect size."""
    nx, ny = len(x), len(y)
    pooled_std = np.sqrt(((nx - 1) * np.std(x, ddof=1)**2 +
                           (ny - 1) * np.std(y, ddof=1)**2) / (nx + ny - 2))
    if pooled_std < 1e-10:
        return 0.0
    return (np.mean(x) - np.mean(y)) / pooled_std


def bootstrap_ci(x, y, n_boot=5000, ci=0.95):
    """Bootstrap CI for mean difference."""
    diffs = []
    for _ in range(n_boot):
        bx = np.random.choice(x, size=len(x), replace=True)
        by = np.random.choice(y, size=len(y), replace=True)
        diffs.append(np.mean(bx) - np.mean(by))
    alpha = (1 - ci) / 2
    return np.percentile(diffs, [alpha * 100, (1 - alpha) * 100])


def run_simulated(processed_dir='data/cleaned'):
    pdir = Path(processed_dir)

    logger.info("Loading data …")
    user_split = pd.read_parquet(pdir / 'user_split.parquet')
    workouts = pd.read_parquet(pdir / 'workouts_zoned.parquet')

    train_users = set(user_split[user_split['user_split'] == 'train']['user_id'])
    test_users = sorted(user_split[user_split['user_split'] == 'test']['user_id'])

    user_avg_trimp_map = workouts.groupby('user_id')['trimp_banister'].mean().to_dict()

    # ── Train agents on train users ──────────────────────────
    logger.info("Building environments …")
    train_env = make_env(processed_dir, episode_length=EPISODE_LENGTH,
                         user_filter=train_users)
    test_env = make_env(processed_dir, episode_length=EPISODE_LENGTH,
                        user_filter=set(test_users))

    logger.info("Training Q-learning …")
    q_agent = QLearningAgent()
    q_agent.train(train_env)

    logger.info("Training Policy Gradient …")
    pg_agent = PolicyGradientAgent()
    pg_agent.train(train_env)

    # ── Build policies ───────────────────────────────────────
    policies = {
        'Q-Learning': make_q_policy(q_agent),
        'PG': make_pg_policy(pg_agent),
        'Random': make_random_policy(),
    }

    # ── Simulate ─────────────────────────────────────────────
    logger.info(f"\nSimulating {len(test_users)} test users × "
                f"{N_SIMS_PER_USER} runs × {len(policies)+1} methods …")

    all_results = []
    sample_trajectories = {}

    for i, uid in enumerate(test_users):
        avg_t = user_avg_trimp_map.get(uid, 60.0)
        h_policy = make_heuristic_policy(avg_t)
        user_policies = {**policies, 'Heuristic': h_policy}

        for method_name, policy_fn in user_policies.items():
            for sim in range(N_SIMS_PER_USER):
                metrics, traj = run_episode(test_env, policy_fn, uid)
                metrics['user_id'] = uid
                metrics['method'] = method_name
                metrics['sim'] = sim
                all_results.append(metrics)

                # save one sample trajectory per method
                if i == 0 and sim == 0:
                    sample_trajectories[method_name] = traj

        if (i + 1) % 10 == 0:
            logger.info(f"  {i+1}/{len(test_users)} users done")

    results_df = pd.DataFrame(all_results)

    # ── Aggregate per user (mean over sims) ──────────────────
    user_means = results_df.groupby(['user_id', 'method']).agg({
        'total_reward': 'mean',
        'final_ctl': 'mean',
        'final_tsb': 'mean',
        'ctl_gain': 'mean',
        'injury_days': 'mean',
        'rest_days': 'mean',
        'n_unique_zones': 'mean',
        'total_trimp': 'mean',
    }).reset_index()

    # ── Summary table ────────────────────────────────────────
    logger.info(f"\n{'='*70}")
    logger.info(f" SIMULATED FORWARD EVALUATION ({EPISODE_LENGTH} days)")
    logger.info(f"{'='*70}")

    metrics_show = ['total_reward', 'final_ctl', 'ctl_gain', 'final_tsb',
                    'injury_days', 'rest_days', 'n_unique_zones', 'total_trimp']

    logger.info(f"\n MEAN METRICS (averaged over users and sims):")
    header = f"  {'Metric':<18s}" + "".join(
        f" {m:>12s}" for m in ['Q-Learning', 'PG', 'Heuristic', 'Random']
    )
    logger.info(header)
    logger.info(f"  {'-'*70}")

    for metric in metrics_show:
        row = f"  {metric:<18s}"
        for method in ['Q-Learning', 'PG', 'Heuristic', 'Random']:
            vals = user_means[user_means['method'] == method][metric]
            row += f" {vals.mean():>12.1f}"
        logger.info(row)

    # ── Statistical tests ────────────────────────────────────
    logger.info(f"\n STATISTICAL TESTS (paired per user):")
    logger.info(f"  {'Comparison':<28s} {'Δ Reward':>10s} {'p-value':>10s} "
                f"{'Cohen d':>9s} {'95% CI':>20s} {'Sig':>5s}")
    logger.info(f"  {'-'*85}")

    comparisons = [
        ('Q-Learning', 'Random'),
        ('Q-Learning', 'Heuristic'),
        ('Q-Learning', 'PG'),
        ('PG', 'Random'),
        ('PG', 'Heuristic'),
        ('Heuristic', 'Random'),
    ]

    test_results = []

    for m1, m2 in comparisons:
        v1 = user_means[user_means['method'] == m1].set_index('user_id')['total_reward']
        v2 = user_means[user_means['method'] == m2].set_index('user_id')['total_reward']
        common = v1.index.intersection(v2.index)
        x, y = v1[common].values, v2[common].values

        diff = np.mean(x) - np.mean(y)
        stat, pval = stats.wilcoxon(x, y, alternative='two-sided')
        d = cohens_d(x, y)
        ci = bootstrap_ci(x, y)
        sig = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else "ns"

        logger.info(
            f"  {m1+' vs '+m2:<28s} {diff:>+10.1f} {pval:>10.4f} "
            f"{d:>9.2f} [{ci[0]:>+8.1f}, {ci[1]:>+8.1f}] {sig:>5s}"
        )

        test_results.append({
            'method_1': m1, 'method_2': m2,
            'mean_diff': diff, 'p_value': pval,
            'cohens_d': d, 'ci_lower': ci[0], 'ci_upper': ci[1],
            'significant': sig,
        })

    # ── Per-user win rates ───────────────────────────────────
    logger.info(f"\n PER-USER WIN RATES (% of users where method 1 > method 2):")
    for m1, m2 in comparisons:
        v1 = user_means[user_means['method'] == m1].set_index('user_id')['total_reward']
        v2 = user_means[user_means['method'] == m2].set_index('user_id')['total_reward']
        common = v1.index.intersection(v2.index)
        wins = (v1[common].values > v2[common].values).mean()
        logger.info(f"  {m1+' > '+m2:<28s}: {wins:.1%}")

    # ── Save ─────────────────────────────────────────────────
    results_df.to_parquet(pdir / 'eval_simulated_raw.parquet', index=False)
    user_means.to_parquet(pdir / 'eval_simulated_means.parquet', index=False)
    pd.DataFrame(test_results).to_parquet(
        pdir / 'eval_statistical_tests.parquet', index=False
    )

    # save sample trajectories
    for method, traj in sample_trajectories.items():
        traj['method'] = method
    all_traj = pd.concat(sample_trajectories.values(), ignore_index=True)
    all_traj.to_parquet(pdir / 'eval_sample_trajectories.parquet', index=False)

    logger.info(f"\n Saved eval_simulated_raw.parquet")
    logger.info(f" Saved eval_simulated_means.parquet")
    logger.info(f" Saved eval_statistical_tests.parquet")
    logger.info(f" Saved eval_sample_trajectories.parquet")

    return results_df, user_means


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(name)s | %(levelname)s | %(message)s',
    )
    run_simulated()