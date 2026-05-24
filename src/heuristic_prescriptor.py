"""
src/heuristic_prescriptor.py
Rule-based coach: prescribes next workout zone + target TRIMP
given current ATL/CTL/TSB and recent workout history.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

# ── Coaching rule thresholds ──────────────────────────────────
TSB_FATIGUE_THRESHOLD = -20    # too fatigued → prescribe easy
TSB_FRESH_THRESHOLD = 40. # 25       # very fresh → can go hard
WEEKLY_VOLUME_CAP = 1.10       # max 10% weekly TRIMP increase
MIN_EASY_AFTER_HARD = True     # hard-easy alternation


def get_recent_context(user_daily, user_workouts_zoned, current_date):
    """
    Pull context for prescription:
    - today's CTL/ATL/TSB
    - last 7-day TRIMP total
    - previous 7-day TRIMP total (week before)
    - yesterday's zone
    - days since last workout
    """
    past = user_daily[user_daily['date'] < current_date].sort_values('date')
    if len(past) == 0:
        return None

    latest = past.iloc[-1]

    # weekly volumes
    week_mask = past['date'] >= (current_date - pd.Timedelta(days=7))
    prev_week_mask = (
        (past['date'] >= (current_date - pd.Timedelta(days=14)))
        & (past['date'] < (current_date - pd.Timedelta(days=7)))
    )
    current_week_trimp = past.loc[week_mask, 'daily_trimp'].sum()
    prev_week_trimp = past.loc[prev_week_mask, 'daily_trimp'].sum()

    # last workout zone
    past_workouts = user_workouts_zoned[
        user_workouts_zoned['date'] < current_date
    ].sort_values('date')
    last_zone = past_workouts.iloc[-1]['zone'] if len(past_workouts) > 0 else 'easy'
    days_since = (current_date - past_workouts.iloc[-1]['date']).days if len(past_workouts) > 0 else 7

    # how many hard days in last 3 days
    last3 = past_workouts[past_workouts['date'] >= (current_date - pd.Timedelta(days=3))]
    hard_last3 = last3['zone'].isin(['threshold', 'interval']).sum()

    return dict(
        CTL=latest.get('CTL_fitted', latest.get('CTL', 0)),
        ATL=latest.get('ATL_fitted', latest.get('ATL', 0)),
        TSB=latest.get('TSB_fitted', latest.get('TSB', 0)),
        current_week_trimp=current_week_trimp,
        prev_week_trimp=prev_week_trimp,
        last_zone=last_zone,
        days_since=days_since,
        hard_last3=hard_last3,
    )


def prescribe(ctx, user_avg_trimp, past_workouts, current_date):
    """
    Given context dict, return (zone, target_trimp, rule_used).
    user_avg_trimp = that user's average daily TRIMP on workout days.
    """
    if ctx is None:
        return 'easy', user_avg_trimp * 0.6, 'no_history'

    tsb = ctx['TSB']
    last_zone = ctx['last_zone']
    hard_last3 = ctx['hard_last3']
    cur_week = ctx['current_week_trimp']
    prev_week = ctx['prev_week_trimp']

    # Rule 1: fatigued → easy
    if tsb < TSB_FATIGUE_THRESHOLD:
        return 'easy', user_avg_trimp * 0.5, 'fatigue_rest'

    # Rule 2: returning from break → easy
    if ctx['days_since'] >= 8:
        return 'easy', user_avg_trimp * 0.6, 'return_from_break'

    # Rule 3: 10% cap — if current week already exceeds prev_week * 1.1, go easy
    # if prev_week > 0 and cur_week >= prev_week * WEEKLY_VOLUME_CAP:
    #     return 'easy', user_avg_trimp * 0.5, 'weekly_cap'
    if prev_week > 0:
        ratio = cur_week / prev_week
        if ratio >= 1.10:
            return 'easy', user_avg_trimp * 0.5, 'weekly_cap_hard'
        if ratio >= 0.95:
            return 'tempo', user_avg_trimp * 0.8, 'weekly_cap_tempo'

    # Rule 4: hard-easy alternation
    if last_zone in ['threshold', 'interval'] and MIN_EASY_AFTER_HARD:
        return 'easy', user_avg_trimp * 0.6, 'hard_easy_alt'

    # Rule 5: no more than 2 hard days in last 3 days
    if hard_last3 >= 2:
        return 'easy', user_avg_trimp * 0.6, 'hard_limit'

    # # Rule 6: fresh enough for quality work
    # # if tsb > TSB_FRESH_THRESHOLD + 10 and last_zone == 'easy':
    # #         return 'threshold', user_avg_trimp * 1.2, 'fresh_hard'
    # long_runs_recent = past_workouts[
    #     (past_workouts['date'] >= (current_date - pd.Timedelta(days=10)))
    #     & (past_workouts['zone'] == 'long_run')
    # ]
    # if len(long_runs_recent) == 0 and last_zone in ['easy', 'tempo'] and tsb > -10:
    #     return 'long_run', user_avg_trimp * 1.1, 'weekly_long_run'
    # # Rule 7: moderate freshness → tempo
    # # if tsb > 0:
    # #     return 'tempo', user_avg_trimp * 1.0, 'moderate_tempo'
    # if tsb > TSB_FRESH_THRESHOLD:
    #     if last_zone in ['easy', 'long_run']:
    #         return 'interval', user_avg_trimp * 1.3, 'fresh_interval'
    #     return 'threshold', user_avg_trimp * 1.2, 'fresh_hard'

    # # Rule 8: slightly tired but ok → long run (once per ~7 days logic simplified)
    # if ctx['days_since'] <= 2:
    #     return 'long_run', user_avg_trimp * 1.1, 'long_run_slot'
    # long_runs_last14 = past_workouts[
    #     (past_workouts['date'] >= (current_date - pd.Timedelta(days=14)))
    #     & (past_workouts['zone'] == 'long_run')
    # ]
    # if len(long_runs_last14) == 0 and ctx['days_since'] <= 2:
    #     return 'long_run', user_avg_trimp * 1.1, 'weekly_long_run'
    
    # Rule 6: tighten long run — only on weekends or if very due (14 days)
    long_runs_recent = past_workouts[
        (past_workouts['date'] >= (current_date - pd.Timedelta(days=14)))
        & (past_workouts['zone'] == 'long_run')
    ]
    is_weekend = current_date.dayofweek >= 5  # Sat/Sun
    if len(long_runs_recent) == 0 and is_weekend and tsb > -10:
        return 'long_run', user_avg_trimp * 1.1, 'weekly_long_run'

    # # Rule 7: fresh → threshold or interval
    # if tsb > TSB_FRESH_THRESHOLD:
    #     if last_zone in ['easy', 'long_run']:
    #         return 'interval', user_avg_trimp * 1.3, 'fresh_interval'
    #     return 'threshold', user_avg_trimp * 1.2, 'fresh_hard'

    # # Rule 8: moderate → tempo  (this was being blocked before)
    # if tsb > 0:
    #     return 'tempo', user_avg_trimp * 1.0, 'moderate_tempo'
    # Rule 7: fresh → interval ONLY if none in last 7 days
    # if tsb > TSB_FRESH_THRESHOLD:
    #     intervals_last7 = past_workouts[
    #         (past_workouts['date'] >= (current_date - pd.Timedelta(days=7)))
    #         & (past_workouts['zone'] == 'interval')
    #     ]
    #     if len(intervals_last7) == 0 and last_zone in ['easy', 'long_run']:
    #         return 'interval', user_avg_trimp * 1.3, 'fresh_interval'
    #     return 'threshold', user_avg_trimp * 1.2, 'fresh_hard'

    # # Rule 8: moderate (TSB 0–25) → tempo
    # if tsb > -5:
    #     return 'tempo', user_avg_trimp * 1.0, 'moderate_tempo'
       # Rule 7: fresh → mostly threshold, interval rare
    # if tsb > TSB_FRESH_THRESHOLD:
    #     # interval: only Tue/Thu AND very fresh
    #     if tsb > 45 and current_date.dayofweek in [1, 3]:
    #         return 'interval', user_avg_trimp * 1.3, 'fresh_interval'
    #     return 'threshold', user_avg_trimp * 1.2, 'fresh_hard'

    # # Rule 8: moderate → tempo (wide range now)
    # if tsb > -10:
    #     return 'tempo', user_avg_trimp * 1.0, 'moderate_tempo'
    # if tsb > TSB_FRESH_THRESHOLD:
    #     if tsb > 55 and current_date.dayofweek in [2, 4]:  # Wed/Fri only
    #         return 'interval', user_avg_trimp * 1.3, 'fresh_interval'
    #     return 'threshold', user_avg_trimp * 1.2, 'fresh_hard'

    # # Rule 8: moderate (TSB -10 to 40) → tempo
    # if tsb > -10:
    #     return 'tempo', user_avg_trimp * 1.0, 'moderate_tempo'
    if tsb > TSB_FRESH_THRESHOLD:
        if tsb > 55 and current_date.dayofweek in [2, 4]:
            return 'interval', user_avg_trimp * 1.3, 'fresh_interval'
        if current_date.dayofweek in [1, 3, 5]:  # Tue/Thu/Sat
            return 'threshold', user_avg_trimp * 1.2, 'fresh_hard'
        return 'tempo', user_avg_trimp * 1.0, 'fresh_tempo'

    # Rule 8: moderate
    if tsb > -10:
        return 'tempo', user_avg_trimp * 1.0, 'moderate_tempo'
    # Default
    return 'easy', user_avg_trimp * 0.7, 'default_easy'


def run_heuristic_prescriptor(processed_dir='data/cleaned'):
    pdir = Path(processed_dir)

    logger.info("Loading data …")
    daily = pd.read_parquet(pdir / 'daily_load_fitted.parquet')
    workouts = pd.read_parquet(pdir / 'workouts_zoned.parquet')
    daily['date'] = pd.to_datetime(daily['date']).dt.normalize()
    workouts['date'] = pd.to_datetime(workouts['start_datetime']).dt.normalize()

    # per-user average trimp on workout days
     # use elevation-adjusted TRIMP if available
    trimp_col = ('trimp_elevation_adjusted' 
                if 'trimp_elevation_adjusted' in workouts.columns 
                else 'trimp_banister')
    
    user_avg_trimp = workouts.groupby('user_id')[trimp_col].mean().rename('avg_trimp')
    
    
    # user_avg_trimp = (
    #     workouts.groupby('user_id')['trimp_banister']
    #     .mean()
    #     .rename('avg_trimp')
    # )

    users = sorted(workouts['user_id'].unique())
    logger.info(f"Prescribing for {len(users)} users …")

    all_prescriptions = []

    for i, uid in enumerate(users):
        ud = daily[daily['user_id'] == uid]
        uw = workouts[workouts['user_id'] == uid].sort_values('date')
        avg_t = user_avg_trimp.get(uid, 50.0)

        # prescribe on every actual workout day
        # for _, row in uw.iterrows():
        #     ctx = get_recent_context(ud, uw, row['date'])
        #     zone_rx, trimp_rx, rule = prescribe(ctx, avg_t)
        for _, row in uw.iterrows():
            ctx = get_recent_context(ud, uw, row['date'])
            past_w = uw[uw['date'] < row['date']]
            zone_rx, trimp_rx, rule = prescribe(ctx, avg_t, past_w,row['date'])
            all_prescriptions.append(dict(
                user_id=uid,
                date=row['date'],
                actual_zone=row['zone'],
                actual_trimp=row['trimp_banister'],
                prescribed_zone=zone_rx,
                prescribed_trimp=round(trimp_rx, 1),
                rule_used=rule,
            ))

        if (i + 1) % 25 == 0:
            logger.info(f"  {i+1}/{len(users)} users done")

    rx_df = pd.DataFrame(all_prescriptions)
    rx_df.to_parquet(pdir / 'heuristic_prescriptions.parquet', index=False)

    # ── Summary ──────────────────────────────────────────────
    agreement = (rx_df['actual_zone'] == rx_df['prescribed_zone']).mean()
    trimp_diff = (rx_df['actual_trimp'] - rx_df['prescribed_trimp']).abs()

    logger.info(f"\n{'='*50}")
    logger.info(f" HEURISTIC PRESCRIPTOR SUMMARY")
    logger.info(f"{'='*50}")
    logger.info(f" Total prescriptions: {len(rx_df):,}")
    logger.info(f" Zone agreement:      {agreement:.1%}")
    logger.info(f" TRIMP MAE:           {trimp_diff.mean():.1f}")
    logger.info(f" TRIMP median error:  {trimp_diff.median():.1f}")

    logger.info(f"\n Rule usage:")
    rule_counts = rx_df['rule_used'].value_counts()
    for rule, cnt in rule_counts.items():
        logger.info(f"   {rule:<20s}: {cnt:>6,}  ({cnt/len(rx_df)*100:.1f}%)")

    logger.info(f"\n Prescribed vs Actual zone distribution:")
    for zone in ['easy', 'long_run', 'tempo', 'threshold', 'interval']:
        act = (rx_df['actual_zone'] == zone).sum()
        pre = (rx_df['prescribed_zone'] == zone).sum()
        logger.info(f"   {zone:<12s}: actual={act:>6,}  prescribed={pre:>6,}")

    return rx_df


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(name)s | %(levelname)s | %(message)s',
    )
    run_heuristic_prescriptor()