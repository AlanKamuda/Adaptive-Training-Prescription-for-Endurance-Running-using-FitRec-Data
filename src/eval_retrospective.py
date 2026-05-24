"""
src/eval_retrospective.py
Replay real workout history day-by-day.
At each actual workout, ask each method "what would you prescribe?"
Compare prescriptions to what the runner actually did.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import logging

from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).parent.parent
print(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from src.rl_environment import make_env, ACTION_NAMES, N_ACTIONS
from src.rl_agent_qlearning import QLearningAgent, discretize_obs, Q_CONFIG
from src.rl_agent_policy_gradient import PolicyGradientAgent
from src.heuristic_prescriptor import prescribe, get_recent_context
from src.heuristic_validation import recompute_ewma_states
import torch

logger = logging.getLogger(__name__)


# def get_env_obs_for_state(state_dict, user_data):
#     """Convert a state dict to normalized obs vector (same as env)."""
#     s = state_dict
#     u = user_data
#     obs = np.array([
#         np.clip(s['CTL'] / u['max_ctl'], 0, 1),
#         np.clip(s['ATL'] / u['max_atl'], 0, 1),
#         np.clip((s['TSB'] + 50) / 100, 0, 1),
#         s['last_zone'] / 5.0,
#         np.clip(s['week_trimp'] / u['avg_weekly'], 0, 2) / 2.0,
#         np.clip(s['days_since'] / 7.0, 0, 1),
#         0.5,  # mid-episode placeholder
#     ], dtype=np.float32)
#     return obs
def get_env_obs_for_state(state_dict, user_data):
    s = state_dict
    u = user_data
    obs = np.array([
        np.clip(s['CTL'] / u['max_ctl'], 0, 1),
        np.clip(s['ATL'] / u['max_atl'], 0, 1),
        np.clip((s['TSB'] + 50) / 100, 0, 1),
        s['last_zone'] / 5.0,
        np.clip(s['week_trimp'] / u['avg_weekly'], 0, 2) / 2.0,
        np.clip(s['days_since'] / 7.0, 0, 1),
        0.5,
        np.clip(u.get('avg_elev_per_km', 0) / 50.0, 0, 1),  # NEW
    ], dtype=np.float32)
    return obs

def build_state_from_daily(daily_row, workouts_before, zone_to_int):
    """Build state dict from real data at a given date."""
    date = daily_row['date']

    # ctl = daily_row.get('CTL_fitted', daily_row.get('CTL', 0))
    # atl = daily_row.get('ATL_fitted', daily_row.get('ATL', 0))
    # tsb = daily_row.get('TSB_fitted', daily_row.get('TSB', 0))
    ctl = daily_row.get('CTL_ewma', daily_row.get('CTL', 0))
    atl = daily_row.get('ATL_ewma', daily_row.get('ATL', 0))
    tsb = daily_row.get('TSB_ewma', daily_row.get('TSB', 0))

    # last zone
    if len(workouts_before) > 0:
        last_zone = zone_to_int.get(workouts_before.iloc[-1]['zone'], 0)
        last_date = workouts_before.iloc[-1]['date']
        days_since = (date - last_date).days
    else:
        last_zone = 0
        days_since = 7

    # week trimp
    week_ago = date - pd.Timedelta(days=7)
    two_weeks_ago = date - pd.Timedelta(days=14)

    wb = workouts_before
    week_trimp = wb[wb['date'] >= week_ago]['trimp_banister'].sum()
    prev_week_trimp = wb[
        (wb['date'] >= two_weeks_ago) & (wb['date'] < week_ago)
    ]['trimp_banister'].sum()

    # recent zones
    recent_workouts = wb.tail(7)
    recent_zones = [zone_to_int.get(z, 0) for z in recent_workouts['zone']]
    while len(recent_zones) < 7:
        recent_zones.insert(0, 0)

    return {
        'CTL': ctl,
        'ATL': atl,
        'TSB': tsb,
        'last_zone': last_zone,
        'week_trimp': week_trimp,
        'prev_week_trimp': prev_week_trimp,
        'days_since': min(days_since, 7),
        'recent_zones': recent_zones,
    }


def run_retrospective(processed_dir='data/cleaned'):
    pdir = Path(processed_dir)

    logger.info("Loading data …")
    workouts = pd.read_parquet(pdir / 'workouts_split.parquet')
    daily = pd.read_parquet(pdir / 'daily_load_split.parquet')
    user_split = pd.read_parquet(pdir / 'user_split.parquet')
    daily['date'] = pd.to_datetime(daily['date']).dt.normalize()
    workouts['date'] = pd.to_datetime(workouts['start_datetime']).dt.normalize()


    params = pd.read_parquet(pdir / 'banister_params.parquet')
    daily = recompute_ewma_states(daily, params)

    test_users = set(
        user_split[user_split['user_split'] == 'test']['user_id']
    )
    train_users = set(
        user_split[user_split['user_split'] == 'train']['user_id']
    )

    zone_to_int = {z: i for i, z in enumerate(ACTION_NAMES)}
    int_to_zone = {i: z for i, z in enumerate(ACTION_NAMES)}

    # ── Load trained agents ──────────────────────────────────
    logger.info("Loading trained agents …")

    # rebuild train env for user data lookup
    train_env = make_env(processed_dir, episode_length=90, user_filter=train_users)

    # Q-learning: retrain (fast) or load
    logger.info("  Training Q-learning on train users …")
    q_agent = QLearningAgent()
    q_agent.train(train_env)

    logger.info("  Training Policy Gradient on train users …")
    pg_agent = PolicyGradientAgent()
    pg_agent.train(train_env)

    # per-user avg trimp for heuristic
    user_avg_trimp = workouts.groupby('user_id')['trimp_banister'].mean().to_dict()

    # ── Build user_data for obs normalization ────────────────
    # use the env's precomputed user data if available, else defaults
    env_all = make_env(processed_dir, episode_length=90)
    user_env_data = env_all.users

    # ── Retrospective loop: test users, time-test workouts ───
    test_workouts = workouts[
        (workouts['user_id'].isin(test_users))
        & (workouts['time_split'] == 'test')
    ].sort_values(['user_id', 'date'])

    logger.info(f"Evaluating {len(test_workouts):,} test workouts "
                f"across {test_workouts['user_id'].nunique()} test users …")

    results = []
    users_done = 0
    user_norms = {}
    for uid in test_users:
        ud = daily[daily['user_id'] == uid]
        weekly = workouts[workouts['user_id'] == uid]['trimp_banister'].sum()
        n_weeks = max((ud['date'].max() - ud['date'].min()).days / 7, 1)
        avg_weekly = max(weekly / n_weeks, 50)
        elev_col = workouts[workouts['user_id'] == uid]['elevation_per_km']

        user_norms[uid] = {
            'max_ctl': max(avg_weekly * 1.5, 100),   # match env scaling
            'max_atl': max(avg_weekly * 0.5, 50),
            'avg_weekly': avg_weekly,
            'avg_elev_per_km': elev_col.mean() if len(elev_col) > 0 else 0,
        }

    # user_norms = {}
    # for uid in test_users:
    #     ud = daily[daily['user_id'] == uid]
    #     ctl_col = 'CTL_fitted' if 'CTL_fitted' in ud.columns else 'CTL'
    #     atl_col = 'ATL_fitted' if 'ATL_fitted' in ud.columns else 'ATL'
    #     weekly = workouts[workouts['user_id'] == uid]['trimp_banister'].sum()
    #     n_weeks = max((ud['date'].max() - ud['date'].min()).days / 7, 1)
    #     user_norms[uid] = {
    #         'max_ctl': max(ud[ctl_col].quantile(0.95), 1),
    #         'max_atl': max(ud[atl_col].quantile(0.95), 1),
    #         'avg_weekly': max(weekly / n_weeks, 50),
    #     }

    for uid, uw in test_workouts.groupby('user_id'):
        ud = daily[daily['user_id'] == uid].sort_values('date')
        uw_all = workouts[workouts['user_id'] == uid].sort_values('date')
        avg_t = user_avg_trimp.get(uid, 60.0)

        # u_data = user_env_data.get(uid, {
        #     'max_ctl': 150, 'max_atl': 75, 'avg_weekly': 300,
        # })
        u_data = user_norms.get(uid, {
            'max_ctl': 150, 'max_atl': 75, 'avg_weekly': 300,
            'avg_elev_per_km': 0,
        })
        for _, row in uw.iterrows():
            date = row['date']

            # workouts before this date
            wb = uw_all[uw_all['date'] < date].copy()

            # get daily row for this date
            daily_row = ud[ud['date'] == date]
            if len(daily_row) == 0:
                continue
            daily_row = daily_row.iloc[0]

            # build state
            state = build_state_from_daily(daily_row, wb, zone_to_int)
            obs = get_env_obs_for_state(state, u_data)

            # ── Q-learning prescription ──────────────────────
            q_key = discretize_obs(obs, Q_CONFIG['n_bins'])
            q_action = q_agent.select_action(q_key, greedy=True)
            q_zone = int_to_zone[q_action]

            # ── PG prescription ──────────────────────────────
            obs_t = torch.tensor(obs, dtype=torch.float32)
            pg_action = pg_agent.policy.get_action(obs_t, greedy=True)
            pg_zone = int_to_zone[pg_action]

            # ── Heuristic prescription ───────────────────────
            h_ctx = {
                'CTL': state['CTL'],
                'ATL': state['ATL'],
                'TSB': state['TSB'],
                'current_week_trimp': state['week_trimp'],
                'prev_week_trimp': state['prev_week_trimp'],
                'last_zone': int_to_zone[state['last_zone']],
                'days_since': state['days_since'],
                'hard_last3': sum(1 for z in state['recent_zones'][-3:] if z in [4, 5]),
            }
            fake_past = pd.DataFrame({
                'date': pd.date_range(end=date - pd.Timedelta(days=1),
                                      periods=len(wb), freq='D')
                        if len(wb) > 0 else pd.DatetimeIndex([]),
                'zone': list(wb['zone']) if len(wb) > 0 else [],
            })
            h_zone, h_trimp, h_rule = prescribe(h_ctx, avg_t, fake_past, date)

            results.append({
                'user_id': uid,
                'date': date,
                'actual_zone': row['zone'],
                'actual_trimp': row['trimp_banister'],
                'q_zone': q_zone,
                'pg_zone': pg_zone,
                'h_zone': h_zone,
                'CTL': state['CTL'],
                'ATL': state['ATL'],
                'TSB': state['TSB'],
            })

        users_done += 1
        if users_done % 10 == 0:
            logger.info(f"  {users_done}/{test_workouts['user_id'].nunique()} users done")

    results_df = pd.DataFrame(results)

    # ── Compute metrics ──────────────────────────────────────
    easy_set = {'easy', 'long_run', 'rest'}

    for method, col in [('Q-Learning', 'q_zone'),
                        ('PG', 'pg_zone'),
                        ('Heuristic', 'h_zone')]:
        exact = (results_df['actual_zone'] == results_df[col]).mean()
        actual_bucket = results_df['actual_zone'].isin(easy_set)
        pred_bucket = results_df[col].isin(easy_set)
        bucket = (actual_bucket == pred_bucket).mean()
        results_df[f'{col}_match'] = results_df['actual_zone'] == results_df[col]
        results_df[f'{col}_bucket'] = actual_bucket == pred_bucket

    # ── Summary ──────────────────────────────────────────────
    logger.info(f"\n{'='*60}")
    logger.info(f" RETROSPECTIVE EVALUATION (test users, time-test split)")
    logger.info(f"{'='*60}")
    logger.info(f" Total prescription points: {len(results_df):,}")
    logger.info(f" Test users: {results_df['user_id'].nunique()}")

    logger.info(f"\n ZONE AGREEMENT:")
    header = f"   {'Method':<14s} {'Exact':>8s} {'Easy/Hard':>10s}"
    logger.info(header)
    logger.info(f"   {'-'*34}")
    for method, col in [('Q-Learning', 'q_zone'),
                        ('PG', 'pg_zone'),
                        ('Heuristic', 'h_zone')]:
        exact = results_df[f'{col}_match'].mean()
        bucket = results_df[f'{col}_bucket'].mean()
        logger.info(f"   {method:<14s} {exact:>8.1%} {bucket:>10.1%}")

    logger.info(f"\n PRESCRIBED ZONE DISTRIBUTIONS:")
    header = f"   {'Zone':<12s} {'Actual':>8s} {'Q-Learn':>8s} {'PG':>8s} {'Heur':>8s}"
    logger.info(header)
    logger.info(f"   {'-'*48}")
    for zone in ACTION_NAMES:
        actual = (results_df['actual_zone'] == zone).mean()
        q = (results_df['q_zone'] == zone).mean()
        pg = (results_df['pg_zone'] == zone).mean()
        h = (results_df['h_zone'] == zone).mean()
        logger.info(f"   {zone:<12s} {actual:>8.1%} {q:>8.1%} {pg:>8.1%} {h:>8.1%}")

    # per-user agreement
    logger.info(f"\n PER-USER EXACT AGREEMENT (median across users):")
    for method, col in [('Q-Learning', 'q_zone'),
                        ('PG', 'pg_zone'),
                        ('Heuristic', 'h_zone')]:
        per_user = results_df.groupby('user_id')[f'{col}_match'].mean()
        logger.info(
            f"   {method:<14s}: median={per_user.median():.1%}, "
            f"mean={per_user.mean():.1%}, "
            f"best={per_user.max():.1%}, "
            f"worst={per_user.min():.1%}"
        )

    # save
    results_df.to_parquet(pdir / 'eval_retrospective.parquet', index=False)
    logger.info(f"\n Saved eval_retrospective.parquet")

    return results_df


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(name)s | %(levelname)s | %(message)s',
    )
    run_retrospective()