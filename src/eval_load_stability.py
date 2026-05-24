"""
src/eval_load_stability.py
Analyze training load stability for each method's prescriptions.
Computes ACWR, monotony, strain, weekly volume variance.
Flags dangerous load patterns.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

# ── Thresholds ────────────────────────────────────────────────
ACWR_LOW = 0.8           # undertraining
ACWR_HIGH = 1.3          # injury danger zone
ACWR_CRITICAL = 1.5      # very high risk
MONOTONY_HIGH = 2.0      # too repetitive
STRAIN_HIGH = 3000       # arbitrary but useful relative threshold


def compute_acwr_series(daily_trimp, acute_window=7, chronic_window=28):
    """Compute rolling ACWR (acute:chronic workload ratio)."""
    s = pd.Series(daily_trimp)
    acute = s.rolling(acute_window, min_periods=1).mean()
    chronic = s.rolling(chronic_window, min_periods=1).mean()
    acwr = acute / chronic.clip(lower=1.0)
    return acwr.values


def compute_weekly_monotony_strain(daily_trimp):
    """
    Monotony = mean(daily) / std(daily) over 7-day windows.
    Strain = weekly_sum * monotony.
    """
    s = pd.Series(daily_trimp)
    rolling_mean = s.rolling(7, min_periods=7).mean()
    rolling_std = s.rolling(7, min_periods=7).std().clip(lower=0.1)
    rolling_sum = s.rolling(7, min_periods=7).sum()

    monotony = rolling_mean / rolling_std
    strain = rolling_sum * monotony

    return monotony.values, strain.values


def analyze_load_sequence(daily_trimp):
    """Compute all load stability metrics for one sequence."""
    trimp = np.array(daily_trimp, dtype=np.float64)
    n = len(trimp)

    if n < 7:
        return None

    acwr = compute_acwr_series(trimp)
    monotony, strain = compute_weekly_monotony_strain(trimp)

    # weekly volumes
    n_weeks = n // 7
    weekly_vols = [trimp[i*7:(i+1)*7].sum() for i in range(n_weeks)]
    if len(weekly_vols) >= 2:
        weekly_changes = [
            (weekly_vols[i] - weekly_vols[i-1]) / max(weekly_vols[i-1], 1)
            for i in range(1, len(weekly_vols))
        ]
    else:
        weekly_changes = [0]

    # valid indices (skip warmup)
    valid = ~np.isnan(acwr) & ~np.isnan(monotony)

    return {
        # ACWR
        'acwr_mean': np.nanmean(acwr),
        'acwr_std': np.nanstd(acwr),
        'acwr_max': np.nanmax(acwr),
        'pct_acwr_safe': np.mean((acwr >= ACWR_LOW) & (acwr <= ACWR_HIGH)),
        'pct_acwr_high': np.mean(acwr > ACWR_HIGH),
        'pct_acwr_critical': np.mean(acwr > ACWR_CRITICAL),
        'pct_acwr_low': np.mean(acwr < ACWR_LOW),

        # Monotony
        'monotony_mean': np.nanmean(monotony),
        'monotony_max': np.nanmax(monotony),
        'pct_monotony_high': np.nanmean(monotony > MONOTONY_HIGH),

        # Strain
        'strain_mean': np.nanmean(strain),
        'strain_max': np.nanmax(strain),

        # Weekly volume
        'weekly_vol_mean': np.mean(weekly_vols) if weekly_vols else 0,
        'weekly_vol_std': np.std(weekly_vols) if len(weekly_vols) > 1 else 0,
        'weekly_vol_cv': (np.std(weekly_vols) / max(np.mean(weekly_vols), 1)
                          if len(weekly_vols) > 1 else 0),
        'max_weekly_increase': max(weekly_changes) if weekly_changes else 0,
        'pct_weeks_over_10pct': np.mean([c > 0.10 for c in weekly_changes]),

        # Rest days
        'pct_rest_days': np.mean(trimp == 0),
        'max_consecutive_load': max(
            (sum(1 for _ in g) for k, g in
             __import__('itertools').groupby(trimp > 0) if k),
            default=0
        ),
    }


# def build_method_daily_trimp(retro_df, method_col, user_daily, zone_trimp_map):
#     """
#     Build a daily TRIMP sequence for a method's prescriptions.
#     On workout days: use the TRIMP that zone typically produces.
#     On rest days: 0.
#     """
#     results = {}
#      # use elevation-adjusted if available
#     trimp_col = ('trimp_elevation_adjusted' 
#                 if 'trimp_elevation_adjusted' in workouts.columns 
#                 else 'trimp_banister')
    
#     for uid, grp in workouts.groupby('user_id'):
#         zone_means = grp.groupby('zone')[trimp_col].mean().to_dict()
#     #for uid, grp in retro_df.groupby('user_id'):
#         ud = user_daily[user_daily['user_id'] == uid].sort_values('date')
#         dates = ud['date'].values
#         trimp_seq = np.zeros(len(dates))

#         # build date→index map
#         date_idx = {d: i for i, d in enumerate(dates)}

#         # zone trimp lookup for this user
#         user_zones = zone_trimp_map.get(uid, {})

#         for _, row in grp.iterrows():
#             d = row['date']
#             if d in date_idx:
#                 zone = row[method_col]
#                 if zone == 'rest':
#                     trimp_seq[date_idx[d]] = 0
#                 else:
#                     trimp_seq[date_idx[d]] = user_zones.get(zone, row.get('actual_trimp', 50))

#         results[uid] = trimp_seq

#     return results
def build_method_daily_trimp(retro_df, method_col, user_daily, zone_trimp_map):
    results = {}

    for uid, grp in retro_df.groupby('user_id'):
        ud = user_daily[user_daily['user_id'] == uid].sort_values('date')
        dates = ud['date'].values
        trimp_seq = np.zeros(len(dates))

        date_idx = {d: i for i, d in enumerate(dates)}
        user_zones = zone_trimp_map.get(uid, {})

        for _, row in grp.iterrows():
            d = row['date']
            if d in date_idx:
                zone = row[method_col]
                if zone == 'rest':
                    trimp_seq[date_idx[d]] = 0
                else:
                    trimp_seq[date_idx[d]] = user_zones.get(zone, row.get('actual_trimp', 50))

        results[uid] = trimp_seq

    return results

def run_load_stability(processed_dir='data/cleaned'):
    pdir = Path(processed_dir)

    logger.info("Loading data …")
    retro = pd.read_parquet(pdir / 'eval_retrospective.parquet')
    daily = pd.read_parquet(pdir / 'daily_load_split.parquet')
    workouts = pd.read_parquet(pdir / 'workouts_split.parquet')
    user_split = pd.read_parquet(pdir / 'user_split.parquet')
    daily['date'] = pd.to_datetime(daily['date']).dt.normalize()
    retro['date'] = pd.to_datetime(retro['date']).dt.normalize()

    test_users = set(
        user_split[user_split['user_split'] == 'test']['user_id']
    )
    daily_test = daily[daily['user_id'].isin(test_users)]

    trimp_col = ('trimp_elevation_adjusted' 
                if 'trimp_elevation_adjusted' in workouts.columns 
                else 'trimp_banister')

    # per-user per-zone mean TRIMP
    zone_trimp_map = {}
    for uid, grp in workouts.groupby('user_id'):
        zone_means = grp.groupby('zone')['trimp_banister'].mean().to_dict()
        zone_trimp_map[uid] = zone_means

    # ── Build daily TRIMP for each method ────────────────────
    methods = {
        'Actual': 'actual_zone',
        'Q-Learning': 'q_zone',
        'PG': 'pg_zone',
        'Heuristic': 'h_zone',
    }

    all_results = []

    for method_name, col in methods.items():
        logger.info(f"Analyzing {method_name} …")

        user_seqs = build_method_daily_trimp(
            retro, col, daily_test, zone_trimp_map
        )

        for uid, trimp_seq in user_seqs.items():
            metrics = analyze_load_sequence(trimp_seq)
            if metrics is None:
                continue
            metrics['user_id'] = uid
            metrics['method'] = method_name
            all_results.append(metrics)

    results_df = pd.DataFrame(all_results)

    # ── Summary ──────────────────────────────────────────────
    logger.info(f"\n{'='*70}")
    logger.info(f" LOAD STABILITY ANALYSIS")
    logger.info(f"{'='*70}")

    # main comparison table
    summary_cols = [
        'acwr_mean', 'pct_acwr_safe', 'pct_acwr_high',
        'monotony_mean', 'pct_monotony_high',
        'weekly_vol_cv', 'pct_weeks_over_10pct',
        'pct_rest_days',
    ]

    logger.info(f"\n MEAN METRICS ACROSS USERS:")
    header = f"  {'Metric':<25s}" + "".join(
        f" {m:>12s}" for m in methods.keys()
    )
    logger.info(header)
    logger.info(f"  {'-'*75}")

    for metric in summary_cols:
        row = f"  {metric:<25s}"
        for method_name in methods.keys():
            vals = results_df[results_df['method'] == method_name][metric]
            row += f" {vals.mean():>12.3f}"
        logger.info(row)

    # safety assessment
    logger.info(f"\n SAFETY ASSESSMENT:")
    for method_name in methods.keys():
        m = results_df[results_df['method'] == method_name]
        safe = m['pct_acwr_safe'].mean()
        high = m['pct_acwr_high'].mean()
        crit = m['pct_acwr_critical'].mean()
        mono = m['pct_monotony_high'].mean()

        if high < 0.05 and mono < 0.10:
            grade = "✅ SAFE"
        elif high < 0.15 and mono < 0.20:
            grade = "⚠️  MODERATE RISK"
        else:
            grade = "❌ HIGH RISK"

        logger.info(
            f"  {method_name:<14s}: {grade}  "
            f"(ACWR>1.3: {high:.1%}, critical: {crit:.1%}, "
            f"high monotony: {mono:.1%})"
        )

    # best method per metric
    logger.info(f"\n BEST METHOD PER METRIC:")
    for metric in summary_cols:
        # lower is better for risk metrics, context-dependent
        best_low = ['pct_acwr_high', 'pct_monotony_high',
                     'weekly_vol_cv', 'pct_weeks_over_10pct']
        means = results_df.groupby('method')[metric].mean()
        if metric in best_low:
            best = means.idxmin()
            val = means.min()
        else:
            best = means.idxmax()
            val = means.max()
        logger.info(f"  {metric:<25s}: {best} ({val:.3f})")

    # save
    results_df.to_parquet(pdir / 'eval_load_stability.parquet', index=False)
    logger.info(f"\n Saved eval_load_stability.parquet")

    return results_df


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(name)s | %(levelname)s | %(message)s',
    )
    run_load_stability()