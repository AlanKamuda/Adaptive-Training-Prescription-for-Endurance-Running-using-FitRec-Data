"""
src/rl_training.py
Unified training & comparison: Q-learning vs Policy Gradient vs Heuristic vs Random.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import logging
import time

from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).parent.parent
print(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from src.rl_environment import make_env, ACTION_NAMES, N_ACTIONS
from src.rl_agent_qlearning import QLearningAgent, Q_CONFIG
from src.rl_agent_policy_gradient import PolicyGradientAgent, PG_CONFIG
from src.heuristic_prescriptor import prescribe, get_recent_context

logger = logging.getLogger(__name__)

EVAL_EPISODES = 200


def evaluate_heuristic(env, workouts_df, n_episodes=EVAL_EPISODES):
    """Run heuristic prescriptor as a policy in the env."""
    zone_to_action = {z: i for i, z in enumerate(ACTION_NAMES)}

    # per-user avg trimp
    user_avg = workouts_df.groupby('user_id')['trimp_banister'].mean().to_dict()

    rewards, ctls, tsbs = [], [], []
    action_counts = np.zeros(N_ACTIONS)

    for _ in range(n_episodes):
        obs, _ = env.reset()
        uid = env.current_uid
        avg_t = user_avg.get(uid, 60.0)
        total_reward = 0

        # build a simple fake context from env state
        for step in range(env.episode_length):
            s = env.state_dict
            ctx = {
                'CTL': s['CTL'],
                'ATL': s['ATL'],
                'TSB': s['TSB'],
                'current_week_trimp': s['week_trimp'],
                'prev_week_trimp': s['prev_week_trimp'],
                'last_zone': ACTION_NAMES[s['last_zone']],
                'days_since': s['days_since'],
                'hard_last3': sum(
                    1 for z in s['recent_zones'][-3:]
                    if z in [4, 5]
                ),
            }

            # build past_workouts stub for long_run check
            recent = s['recent_zones'][-14:]
            fake_past = pd.DataFrame({
                'date': pd.date_range(
                    end=pd.Timestamp.now(), periods=len(recent), freq='D'
                ),
                'zone': [ACTION_NAMES[z] for z in recent],
            })
            current_date = fake_past['date'].iloc[-1] + pd.Timedelta(days=1)

            zone_rx, trimp_rx, rule = prescribe(ctx, avg_t, fake_past, current_date)

            action = zone_to_action.get(zone_rx, 1)  # default easy
            action_counts[action] += 1

            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            if terminated:
                break

        rewards.append(total_reward)
        ctls.append(info['CTL'])
        tsbs.append(info['TSB'])

    return {
        'mean_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'mean_final_ctl': np.mean(ctls),
        'mean_final_tsb': np.mean(tsbs),
        'action_distribution': {
            ACTION_NAMES[i]: action_counts[i] / action_counts.sum()
            for i in range(N_ACTIONS)
        },
    }


def evaluate_random(env, n_episodes=EVAL_EPISODES):
    """Random baseline."""
    rewards, ctls, tsbs = [], [], []
    action_counts = np.zeros(N_ACTIONS)

    for _ in range(n_episodes):
        obs, _ = env.reset()
        total_reward = 0
        for step in range(env.episode_length):
            action = env.action_space.sample()
            action_counts[action] += 1
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            if terminated:
                break
        rewards.append(total_reward)
        ctls.append(info['CTL'])
        tsbs.append(info['TSB'])

    return {
        'mean_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'mean_final_ctl': np.mean(ctls),
        'mean_final_tsb': np.mean(tsbs),
        'action_distribution': {
            ACTION_NAMES[i]: action_counts[i] / action_counts.sum()
            for i in range(N_ACTIONS)
        },
    }



def run_full_comparison(processed_dir='data/cleaned'):
    pdir = Path(processed_dir)
    workouts = pd.read_parquet(pdir / 'workouts_zoned.parquet')

    # load splits
    user_split = pd.read_parquet(pdir / 'user_split.parquet')
    train_users = set(user_split[user_split['user_split'] == 'train']['user_id'])
    test_users = set(user_split[user_split['user_split'] == 'test']['user_id'])

    logger.info(f"Train users: {len(train_users)}, Test users: {len(test_users)}")

    # train on train users only
    logger.info("Building TRAIN environment …")
    train_env = make_env(processed_dir, episode_length=90, user_filter=train_users)

    # evaluate on test users only
    logger.info("Building TEST environment …")
    test_env = make_env(processed_dir, episode_length=90, user_filter=test_users)

    # ── 1. Train Q-learning on train_env ─────────────────────
    logger.info(f"\n{'='*55}")
    logger.info(f" TRAINING Q-LEARNING ({Q_CONFIG['n_episodes']} episodes)")
    logger.info(f"{'='*55}")
    t0 = time.time()
    q_agent = QLearningAgent()
    q_agent.train(train_env)
    q_time = time.time() - t0
    logger.info(f"  Training time: {q_time:.1f}s")

    # ── 2. Train Policy Gradient on train_env ────────────────
    logger.info(f"\n{'='*55}")
    logger.info(f" TRAINING POLICY GRADIENT ({PG_CONFIG['n_episodes']} episodes)")
    logger.info(f"{'='*55}")
    t0 = time.time()
    pg_agent = PolicyGradientAgent()
    pg_agent.train(train_env)
    pg_time = time.time() - t0
    logger.info(f"  Training time: {pg_time:.1f}s")

    # ── 3. Evaluate all on TEST env ──────────────────────────
    logger.info(f"\n{'='*55}")
    logger.info(f" EVALUATING ON TEST USERS ({EVAL_EPISODES} episodes)")
    logger.info(f"{'='*55}")

    logger.info("  Evaluating Q-learning …")
    q_results = q_agent.evaluate(test_env, n_episodes=EVAL_EPISODES)

    logger.info("  Evaluating Policy Gradient …")
    pg_results = pg_agent.evaluate(test_env, n_episodes=EVAL_EPISODES)

    logger.info("  Evaluating Heuristic …")
    h_results = evaluate_heuristic(test_env, workouts, n_episodes=EVAL_EPISODES)

    logger.info("  Evaluating Random …")
    r_results = evaluate_random(test_env, n_episodes=EVAL_EPISODES)

def run_vo2max_comparison(processed_dir='data/cleaned'):
    """Run full comparison with VO₂max-enhanced pipeline."""
    pdir = Path(processed_dir)
    workouts = pd.read_parquet(pdir / 'workouts_zoned.parquet')

    user_split = pd.read_parquet(pdir / 'user_split.parquet')
    train_users = set(
        user_split[user_split['user_split'] == 'train']['user_id']
    )
    test_users = set(
        user_split[user_split['user_split'] == 'test']['user_id']
    )

    logger.info(f"\n{'=' * 60}")
    logger.info(f" VO₂MAX-ENHANCED PIPELINE COMPARISON")
    logger.info(f"{'=' * 60}")

    # ── Standard pipeline ────────────────────────────────────
    logger.info("\n── Standard pipeline (CTL-based) ──")
    train_env = make_env(processed_dir, episode_length=90,
                         user_filter=train_users, use_vo2max=False)
    test_env = make_env(processed_dir, episode_length=90,
                        user_filter=test_users, use_vo2max=False)

    q_std = QLearningAgent()
    q_std.train(train_env)
    std_results = q_std.evaluate(test_env, n_episodes=EVAL_EPISODES)

    # ── VO₂max pipeline ─────────────────────────────────────
    logger.info("\n── VO₂max-enhanced pipeline ──")
    train_env_v = make_env(processed_dir, episode_length=90,
                           user_filter=train_users, use_vo2max=True)
    test_env_v = make_env(processed_dir, episode_length=90,
                          user_filter=test_users, use_vo2max=True)

    q_vo2 = QLearningAgent()
    q_vo2.train(train_env_v)
    vo2_results = q_vo2.evaluate(test_env_v, n_episodes=EVAL_EPISODES)

    # ── PG with VO₂max ───────────────────────────────────────
    pg_vo2 = PolicyGradientAgent(obs_dim=9)
    pg_vo2.train(train_env_v)
    pg_vo2_results = pg_vo2.evaluate(test_env_v, n_episodes=EVAL_EPISODES)

    # ── Random on VO₂max env ─────────────────────────────────
    r_vo2_results = evaluate_random(test_env_v, n_episodes=EVAL_EPISODES)

    # ── Heuristic on VO₂max env ──────────────────────────────
    h_vo2_results = evaluate_heuristic(
        test_env_v, workouts, n_episodes=EVAL_EPISODES
    )

    # ── Print comparison ─────────────────────────────────────
    all_results = {
        'Q-Learn (std)': std_results,
        'Q-Learn (VO₂max)': vo2_results,
        'PG (VO₂max)': pg_vo2_results,
        'Heuristic (VO₂max)': h_vo2_results,
        'Random (VO₂max)': r_vo2_results,
    }

    logger.info(f"\n{'=' * 70}")
    logger.info(f" VO₂MAX COMPARISON RESULTS")
    logger.info(f"{'=' * 70}")

    header = (f"  {'Method':<22s} {'Reward':>10s} {'± Std':>8s} "
              f"{'CTL':>7s} {'TSB':>7s}")
    logger.info(header)
    logger.info(f"  {'-' * 58}")

    for name, res in all_results.items():
        logger.info(
            f"  {name:<22s} "
            f"{res['mean_reward']:>10.1f} "
            f"{res['std_reward']:>8.1f} "
            f"{res['mean_final_ctl']:>7.1f} "
            f"{res['mean_final_tsb']:>7.1f}"
        )

    # improvement table
    random_r = r_vo2_results['mean_reward']
    logger.info(f"\n  Improvement over Random (VO₂max env):")
    for name, res in all_results.items():
        if 'Random' in name:
            continue
        diff = res['mean_reward'] - random_r
        pct = (diff / abs(random_r) * 100) if abs(random_r) > 0 else 0
        logger.info(f"    {name:<22s}: {diff:>+8.1f}  ({pct:>+5.1f}%)")

    # action distributions
    logger.info(f"\n  Action Distributions:")
    header = (f"  {'Zone':<12s}" +
              "".join(f" {n:>16s}" for n in all_results.keys()))
    logger.info(header)
    for zone in ACTION_NAMES:
        row = f"  {zone:<12s}"
        for name, res in all_results.items():
            pct = res['action_distribution'].get(zone, 0)
            row += f" {pct:>15.1%}"
        logger.info(row)

    # save
    comp_rows = []
    for name, res in all_results.items():
        row = {'method': name,
               'mean_reward': res['mean_reward'],
               'std_reward': res['std_reward'],
               'mean_final_ctl': res['mean_final_ctl'],
               'mean_final_tsb': res['mean_final_tsb']}
        row.update({f'action_{z}': res['action_distribution'].get(z, 0)
                    for z in ACTION_NAMES})
        comp_rows.append(row)

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_parquet(pdir / 'rl_vo2max_comparison.parquet', index=False)
    logger.info(f"\n  Saved rl_vo2max_comparison.parquet")

    return all_results

# def run_full_comparison(processed_dir='data/cleaned'):
#     pdir = Path(processed_dir)
#     workouts = pd.read_parquet(pdir / 'workouts_zoned.parquet')

#     logger.info("Building environment …")
#     env = make_env(processed_dir, episode_length=90)

#     # ── 1. Train Q-learning ──────────────────────────────────
#     logger.info(f"\n{'='*55}")
#     logger.info(f" TRAINING Q-LEARNING ({Q_CONFIG['n_episodes']} episodes)")
#     logger.info(f"{'='*55}")
#     t0 = time.time()
#     q_agent = QLearningAgent()
#     q_agent.train(env)
#     q_time = time.time() - t0
#     logger.info(f"  Training time: {q_time:.1f}s")

#     # ── 2. Train Policy Gradient ─────────────────────────────
#     logger.info(f"\n{'='*55}")
#     logger.info(f" TRAINING POLICY GRADIENT ({PG_CONFIG['n_episodes']} episodes)")
#     logger.info(f"{'='*55}")
#     t0 = time.time()
#     pg_agent = PolicyGradientAgent()
#     pg_agent.train(env)
#     pg_time = time.time() - t0
#     logger.info(f"  Training time: {pg_time:.1f}s")

#     # ── 3. Evaluate all four ─────────────────────────────────
#     logger.info(f"\n{'='*55}")
#     logger.info(f" EVALUATING ALL POLICIES ({EVAL_EPISODES} episodes each)")
#     logger.info(f"{'='*55}")

#     logger.info("  Evaluating Q-learning …")
#     q_results = q_agent.evaluate(env, n_episodes=EVAL_EPISODES)

#     logger.info("  Evaluating Policy Gradient …")
#     pg_results = pg_agent.evaluate(env, n_episodes=EVAL_EPISODES)

#     logger.info("  Evaluating Heuristic …")
#     h_results = evaluate_heuristic(env, workouts, n_episodes=EVAL_EPISODES)

#     logger.info("  Evaluating Random …")
#     r_results = evaluate_random(env, n_episodes=EVAL_EPISODES)

    # ── 4. Print comparison ──────────────────────────────────
    all_results = {
        'Q-Learning': q_results,
        'Policy Gradient': pg_results,
        'Heuristic': h_results,
        'Random': r_results,
    }

    logger.info(f"\n{'='*70}")
    logger.info(f" FULL COMPARISON")
    logger.info(f"{'='*70}")

    header = f"  {'Method':<18s} {'Reward':>10s} {'± Std':>8s} {'CTL':>7s} {'TSB':>7s}"
    logger.info(header)
    logger.info(f"  {'-'*52}")

    for name, res in all_results.items():
        logger.info(
            f"  {name:<18s} "
            f"{res['mean_reward']:>10.1f} "
            f"{res['std_reward']:>8.1f} "
            f"{res['mean_final_ctl']:>7.1f} "
            f"{res['mean_final_tsb']:>7.1f}"
        )

    # improvement table
    random_r = r_results['mean_reward']
    logger.info(f"\n  Improvement over Random:")
    for name, res in all_results.items():
        if name == 'Random':
            continue
        diff = res['mean_reward'] - random_r
        pct = (diff / abs(random_r) * 100) if abs(random_r) > 0 else 0
        logger.info(f"    {name:<18s}: {diff:>+8.1f}  ({pct:>+5.1f}%)")

    # action distributions
    logger.info(f"\n  Action Distributions:")
    header = f"  {'Zone':<12s}" + "".join(f" {n:>14s}" for n in all_results.keys())
    logger.info(header)
    logger.info(f"  {'-'*70}")
    for zone in ACTION_NAMES:
        row = f"  {zone:<12s}"
        for name, res in all_results.items():
            pct = res['action_distribution'].get(zone, 0)
            row += f" {pct:>13.1%}"
        logger.info(row)

    # ── 5. Save everything ───────────────────────────────────
    # comparison table
    comp_rows = []
    for name, res in all_results.items():
        row = {
            'method': name,
            'mean_reward': res['mean_reward'],
            'std_reward': res['std_reward'],
            'mean_final_ctl': res['mean_final_ctl'],
            'mean_final_tsb': res['mean_final_tsb'],
        }
        row.update({
            f'action_{z}': res['action_distribution'].get(z, 0)
            for z in ACTION_NAMES
        })
        comp_rows.append(row)

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_parquet(pdir / 'rl_comparison.parquet', index=False)

    # training curves
    q_curve = pd.DataFrame({
        'episode': range(len(q_agent.episode_rewards)),
        'reward': q_agent.episode_rewards,
        'final_ctl': q_agent.episode_ctls,
        'method': 'Q-Learning',
    })
    pg_curve = pd.DataFrame({
        'episode': range(len(pg_agent.episode_rewards)),
        'reward': pg_agent.episode_rewards,
        'final_ctl': pg_agent.episode_ctls,
        'method': 'Policy Gradient',
    })
    curves = pd.concat([q_curve, pg_curve], ignore_index=True)
    curves.to_parquet(pdir / 'rl_training_curves.parquet', index=False)

    logger.info(f"\n  Saved rl_comparison.parquet")
    logger.info(f"  Saved rl_training_curves.parquet")
    logger.info(f"\n  Training times: Q={q_time:.0f}s  PG={pg_time:.0f}s")

    return all_results


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(name)s | %(levelname)s | %(message)s',
    )
    results = run_full_comparison()

    # VO₂max comparison (run after banister_vo2max_fit.py)
    vo2_results = run_vo2max_comparison()