"""
src/heuristic_validation.py
Substep 4: Validate heuristic prescriptions against actual runner behavior.
Measures agreement, load deviation, and whether rule violations correlate
with injury-like training gaps.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

GAP_THRESHOLD_DAYS = 14  # gap ≥ 14 days = "injury-like" break


def compute_agreement_metrics(rx_df):
    """Zone agreement and TRIMP deviation stats."""
    rx = rx_df.copy()

    # exact zone match
    rx['zone_match'] = rx['actual_zone'] == rx['prescribed_zone']

    # "soft" match: group into easy-ish (easy/long_run) vs hard-ish (tempo/threshold/interval)
    easy_set = {'easy', 'long_run'}
    rx['actual_bucket'] = rx['actual_zone'].apply(lambda z: 'easy' if z in easy_set else 'hard')
    rx['prescribed_bucket'] = rx['prescribed_zone'].apply(lambda z: 'easy' if z in easy_set else 'hard')
    rx['bucket_match'] = rx['actual_bucket'] == rx['prescribed_bucket']

    # TRIMP deviation
    rx['trimp_diff'] = rx['actual_trimp'] - rx['prescribed_trimp']
    rx['trimp_abs_diff'] = rx['trimp_diff'].abs()
    rx['trimp_pct_diff'] = rx['trimp_diff'] / rx['prescribed_trimp'].clip(lower=1)

    return rx


def recompute_ewma_states(daily_df, params_df):
    """Recompute CTL/ATL using EWMA (matching env formula) from real TRIMP."""
    result_frames = []
    params_dict = params_df.set_index('user_id').to_dict('index')
    
    for uid, ud in daily_df.groupby('user_id'):
        ud = ud.sort_values('date').copy()
        p = params_dict.get(uid, {})
        tau1 = p.get('tau1', 42.0)
        tau2 = p.get('tau2', 7.0)
        
        trimp = ud['daily_trimp'].values
        ctl = np.zeros(len(trimp))
        atl = np.zeros(len(trimp))
        
        for t in range(len(trimp)):
            prev_ctl = ctl[t-1] if t > 0 else 0.0
            prev_atl = atl[t-1] if t > 0 else 0.0
            ctl[t] = prev_ctl + (trimp[t] - prev_ctl) / tau1
            atl[t] = prev_atl + (trimp[t] - prev_atl) / tau2
        
        ud['CTL_ewma'] = ctl
        ud['ATL_ewma'] = atl
        ud['TSB_ewma'] = ctl - atl
        result_frames.append(ud)
    
    return pd.concat(result_frames, ignore_index=True)

def detect_gaps(daily_df):
    """Find injury-like gaps (≥ GAP_THRESHOLD_DAYS with zero training)."""
    gaps = []
    for uid, ud in daily_df.groupby('user_id'):
        workout_days = ud[ud['daily_trimp'] > 0].sort_values('date')
        if len(workout_days) < 2:
            continue
        dates = workout_days['date'].values
        for i in range(1, len(dates)):
            delta = (dates[i] - dates[i - 1]) / np.timedelta64(1, 'D')
            if delta >= GAP_THRESHOLD_DAYS:
                gaps.append(dict(
                    user_id=uid,
                    gap_start=dates[i - 1],
                    gap_end=dates[i],
                    gap_days=delta,
                ))
    return pd.DataFrame(gaps)


def label_violations(rx_df):
    """
    Label each prescription as 'followed' or 'violated'.
    Violation = runner did a harder zone than prescribed, 
                OR exceeded prescribed TRIMP by > 50%.
    """
    zone_order = {'easy': 0, 'long_run': 1, 'tempo': 2, 'threshold': 3, 'interval': 4}
    rx = rx_df.copy()
    rx['actual_rank'] = rx['actual_zone'].map(zone_order)
    rx['prescribed_rank'] = rx['prescribed_zone'].map(zone_order)

    rx['went_harder'] = rx['actual_rank'] > rx['prescribed_rank']
    rx['overloaded'] = rx['actual_trimp'] > rx['prescribed_trimp'] * 1.5
    rx['violation'] = rx['went_harder'] | rx['overloaded']

    return rx


def check_violation_gap_correlation(rx_df, gaps_df):
    """
    For each gap, look at the 14 days before gap_start:
    compute violation rate. Compare to overall violation rate.
    """
    if len(gaps_df) == 0:
        return None, None

    pre_gap_rates = []
    for _, gap in gaps_df.iterrows():
        window_start = gap['gap_start'] - pd.Timedelta(days=14)
        window = rx_df[
            (rx_df['user_id'] == gap['user_id'])
            & (rx_df['date'] >= window_start)
            & (rx_df['date'] <= gap['gap_start'])
        ]
        if len(window) >= 3:
            pre_gap_rates.append(window['violation'].mean())

    overall_rate = rx_df['violation'].mean()
    pre_gap_rate = np.mean(pre_gap_rates) if pre_gap_rates else np.nan

    return overall_rate, pre_gap_rate


def run_validation(processed_dir='data/cleaned'):
    pdir = Path(processed_dir)

    logger.info("Loading data …")
    rx_df = pd.read_parquet(pdir / 'heuristic_prescriptions.parquet')
    daily = pd.read_parquet(pdir / 'daily_load_fitted.parquet')
    daily['date'] = pd.to_datetime(daily['date']).dt.normalize()
    rx_df['date'] = pd.to_datetime(rx_df['date']).dt.normalize()

    # ── 1. Agreement metrics ─────────────────────────────────
    rx_df = compute_agreement_metrics(rx_df)

    zone_agree = rx_df['zone_match'].mean()
    bucket_agree = rx_df['bucket_match'].mean()
    trimp_mae = rx_df['trimp_abs_diff'].mean()
    trimp_median = rx_df['trimp_abs_diff'].median()
    trimp_pct_mean = rx_df['trimp_pct_diff'].mean()

    logger.info(f"\n{'='*55}")
    logger.info(f" VALIDATION RESULTS")
    logger.info(f"{'='*55}")
    logger.info(f"\n 1. AGREEMENT")
    logger.info(f"   Exact zone match:     {zone_agree:.1%}")
    logger.info(f"   Easy/Hard bucket:     {bucket_agree:.1%}")
    logger.info(f"   TRIMP MAE:            {trimp_mae:.1f}")
    logger.info(f"   TRIMP median error:   {trimp_median:.1f}")
    logger.info(f"   TRIMP mean % diff:    {trimp_pct_mean:+.1%}")

    # per-zone agreement
    logger.info(f"\n   Per-zone agreement:")
    for zone in ['easy', 'long_run', 'tempo', 'threshold', 'interval']:
        mask = rx_df['prescribed_zone'] == zone
        if mask.sum() > 0:
            acc = rx_df.loc[mask, 'zone_match'].mean()
            n = mask.sum()
            logger.info(f"     {zone:<12s}: {acc:.1%}  (n={n:,})")

    # confusion-style: when we prescribe X, what did they actually do?
    logger.info(f"\n   When prescribed → what runner actually did:")
    for zone in ['easy', 'long_run', 'tempo', 'threshold', 'interval']:
        mask = rx_df['prescribed_zone'] == zone
        if mask.sum() > 0:
            dist = rx_df.loc[mask, 'actual_zone'].value_counts(normalize=True)
            top3 = ', '.join(f"{z}={p:.0%}" for z, p in dist.head(3).items())
            logger.info(f"     {zone:<12s} → {top3}")

    # ── 2. Violations ────────────────────────────────────────
    rx_df = label_violations(rx_df)
    violation_rate = rx_df['violation'].mean()
    harder_rate = rx_df['went_harder'].mean()
    overload_rate = rx_df['overloaded'].mean()

    logger.info(f"\n 2. RULE VIOLATIONS")
    logger.info(f"   Total violation rate:  {violation_rate:.1%}")
    logger.info(f"   Went harder than Rx:   {harder_rate:.1%}")
    logger.info(f"   Overloaded (>150% Rx): {overload_rate:.1%}")

    # per-rule violation rate
    logger.info(f"\n   Violation rate by rule:")
    for rule, grp in rx_df.groupby('rule_used'):
        vr = grp['violation'].mean()
        n = len(grp)
        logger.info(f"     {rule:<20s}: {vr:.1%}  (n={n:,})")

    # ── 3. Gap / injury correlation ──────────────────────────
    gaps_df = detect_gaps(daily)
    logger.info(f"\n 3. INJURY-LIKE GAPS (≥{GAP_THRESHOLD_DAYS} days)")
    logger.info(f"   Total gaps found:     {len(gaps_df)}")

    if len(gaps_df) > 0:
        logger.info(f"   Affected users:       {gaps_df['user_id'].nunique()}")
        logger.info(f"   Mean gap length:      {gaps_df['gap_days'].mean():.1f} days")
        logger.info(f"   Median gap length:    {gaps_df['gap_days'].median():.1f} days")

        overall_vr, pre_gap_vr = check_violation_gap_correlation(rx_df, gaps_df)
        logger.info(f"\n   Violation rate overall:     {overall_vr:.1%}")
        logger.info(f"   Violation rate pre-gap:     {pre_gap_vr:.1%}")

        if pre_gap_vr > overall_vr:
            lift = pre_gap_vr / overall_vr if overall_vr > 0 else float('inf')
            logger.info(f"   ⚠ Pre-gap violations {lift:.1f}× higher → "
                        f"rule violations may predict injury risk")
        else:
            logger.info(f"   ✓ No elevated violation rate before gaps")

    # ── Save enriched data ───────────────────────────────────
    rx_df.to_parquet(pdir / 'heuristic_validated.parquet', index=False)
    if len(gaps_df) > 0:
        gaps_df.to_parquet(pdir / 'training_gaps.parquet', index=False)

    logger.info(f"\n Saved heuristic_validated.parquet")
    logger.info(f" Saved training_gaps.parquet")

    return rx_df, gaps_df


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(name)s | %(levelname)s | %(message)s',
    )
    run_validation()