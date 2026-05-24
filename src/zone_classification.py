"""
src/zone_classification.py
Classify each workout into a training zone (discrete action space for RL).
Zones: easy / long_run / tempo / threshold / interval
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


def classify_zones(workouts_df):
    """
    Classify each workout using %HRmax + duration heuristics.
    Returns workouts_df with 'zone' column added.
    """
    w = workouts_df.copy()

    # %HRmax
    w['hr_pct'] = w['hr_mean'] / w['estimated_hr_max']

    # per-user median distance (to detect "long" relative to user)
    user_med_dist = w.groupby('user_id')['distance_km'].median().rename('user_med_dist')
    w = w.merge(user_med_dist, on='user_id', how='left')

    # classification logic (order matters — check top-down)
    conditions = [
        # INTERVAL: high HR, shorter duration
        (w['hr_pct'] >= 0.90) & (w['duration_min'] <= 60),
        # THRESHOLD: ~85-90% HRmax
        (w['hr_pct'] >= 0.85) & (w['hr_pct'] < 0.90),
        # TEMPO: ~80-85% HRmax
        (w['hr_pct'] >= 0.80) & (w['hr_pct'] < 0.85),
        # LONG RUN: easy HR but distance ≥ 1.5× user median
        (w['hr_pct'] < 0.80) & (w['distance_km'] >= 1.5 * w['user_med_dist']),
    ]
    choices = ['interval', 'threshold', 'tempo', 'long_run']

    w['zone'] = np.select(conditions, choices, default='easy')

    # ── summary ──────────────────────────────────────────────
    counts = w['zone'].value_counts()
    pcts = (counts / len(w) * 100).round(1)
    logger.info(f"\n{'='*45}")
    logger.info(f" ZONE CLASSIFICATION SUMMARY")
    logger.info(f"{'='*45}")
    for zone in ['easy', 'long_run', 'tempo', 'threshold', 'interval']:
        c = counts.get(zone, 0)
        p = pcts.get(zone, 0)
        logger.info(f"  {zone:<12s}: {c:>6,}  ({p}%)")
    logger.info(f"  {'TOTAL':<12s}: {len(w):>6,}")

    # sanity: typical 80/20 polarization check
    easy_pct = (counts.get('easy', 0) + counts.get('long_run', 0)) / len(w) * 100
    logger.info(f"\n  Easy+Long: {easy_pct:.1f}%  |  Hard: {100-easy_pct:.1f}%")
    logger.info(f"  (expect ~70-80% easy for recreational runners)")

    w.drop(columns=['user_med_dist'], inplace=True)

    return w


def run_zone_classification(processed_dir='data/cleaned'):
    pdir = Path(processed_dir)

    workouts = pd.read_parquet(pdir / 'workouts_clean.parquet')
    logger.info(f"Loaded {len(workouts):,} workouts")

    workouts = classify_zones(workouts)
    workouts.to_parquet(pdir / 'workouts_zoned.parquet', index=False)
    logger.info(f"Saved workouts_zoned.parquet")

    return workouts


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(name)s | %(levelname)s | %(message)s',
    )
    run_zone_classification()