"""
src/eval_splits.py
Create train/test splits:
  - User split: 150 train / 51 test users
  - Time split: per user, first 70% workouts = train, last 30% = test
Save split labels so all downstream evaluation is consistent.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

SPLIT_CONFIG = dict(
    user_test_ratio=0.25,       # ~51 out of 201
    time_train_ratio=0.70,      # first 70% of each user's workouts
    random_seed=42,
)


def create_user_split(user_ids, config=None):
    """Split users into train/test groups."""
    cfg = config or SPLIT_CONFIG
    rng = np.random.RandomState(cfg['random_seed'])

    ids = np.array(sorted(user_ids))
    rng.shuffle(ids)

    n_test = int(len(ids) * cfg['user_test_ratio'])
    test_ids = set(ids[:n_test])
    train_ids = set(ids[n_test:])

    return train_ids, test_ids


def create_time_split(workouts_df, config=None):
    """Per user, label first 70% of workouts as train, rest as test."""
    cfg = config or SPLIT_CONFIG
    ratio = cfg['time_train_ratio']

    labels = []
    for uid, grp in workouts_df.groupby('user_id'):
        grp_sorted = grp.sort_values('start_datetime').reset_index()
        n_train = int(len(grp_sorted) * ratio)

        for i, row in grp_sorted.iterrows():
            labels.append({
                'workout_id': row['workout_id'],
                'user_id': uid,
                'time_split': 'train' if i < n_train else 'test',
            })

    return pd.DataFrame(labels)


def run_splits(processed_dir='data/cleaned'):
    pdir = Path(processed_dir)

    logger.info("Loading data …")
    workouts = pd.read_parquet(pdir / 'workouts_zoned.parquet')
    daily = pd.read_parquet(pdir / 'daily_load_fitted.parquet')

    user_ids = workouts['user_id'].unique()
    logger.info(f"Total users: {len(user_ids)}")

    # ── 1. User split ────────────────────────────────────────
    train_users, test_users = create_user_split(user_ids)

    user_split = pd.DataFrame({
        'user_id': sorted(user_ids),
    })
    user_split['user_split'] = user_split['user_id'].apply(
        lambda x: 'train' if x in train_users else 'test'
    )

    # ── 2. Time split ────────────────────────────────────────
    time_split = create_time_split(workouts)

    # ── 3. Merge into workouts ───────────────────────────────
    workouts = workouts.merge(
        user_split[['user_id', 'user_split']], on='user_id', how='left'
    )
    workouts = workouts.merge(
        time_split[['workout_id', 'time_split']], on='workout_id', how='left'
    )

    # combined label
    workouts['split'] = workouts['user_split'] + '_' + workouts['time_split']

    # ── 4. Label daily load too ──────────────────────────────
    daily['date'] = pd.to_datetime(daily['date']).dt.normalize()
    daily = daily.merge(
        user_split[['user_id', 'user_split']], on='user_id', how='left'
    )

    # for daily: find the time-split cutoff date per user
    cutoff_dates = (
        workouts[workouts['time_split'] == 'train']
        .groupby('user_id')['start_datetime']
        .max()
        .rename('cutoff_date')
    )
    cutoff_dates = pd.to_datetime(cutoff_dates).dt.normalize()
    daily = daily.merge(cutoff_dates, on='user_id', how='left')
    daily['time_split'] = np.where(
        daily['date'] <= daily['cutoff_date'], 'train', 'test'
    )
    daily['split'] = daily['user_split'] + '_' + daily['time_split']
    daily.drop(columns=['cutoff_date'], inplace=True)

    # ── 5. Save ──────────────────────────────────────────────
    user_split.to_parquet(pdir / 'user_split.parquet', index=False)
    workouts.to_parquet(pdir / 'workouts_split.parquet', index=False)
    daily.to_parquet(pdir / 'daily_load_split.parquet', index=False)

    # ── 6. Summary ───────────────────────────────────────────
    logger.info(f"\n{'='*55}")
    logger.info(f" SPLIT SUMMARY")
    logger.info(f"{'='*55}")

    logger.info(f"\n USER SPLIT:")
    logger.info(f"   Train users: {len(train_users)}")
    logger.info(f"   Test users:  {len(test_users)}")

    # workout counts per split
    split_counts = workouts['split'].value_counts().sort_index()
    logger.info(f"\n WORKOUT COUNTS (user × time):")
    for split, cnt in split_counts.items():
        logger.info(f"   {split:<20s}: {cnt:>6,}")

    # daily counts
    daily_counts = daily['split'].value_counts().sort_index()
    logger.info(f"\n DAILY LOAD COUNTS (user × time):")
    for split, cnt in daily_counts.items():
        logger.info(f"   {split:<20s}: {cnt:>6,}")

    # per-split stats
    logger.info(f"\n PER-SPLIT WORKOUT STATS:")
    for split in sorted(workouts['split'].unique()):
        w = workouts[workouts['split'] == split]
        logger.info(
            f"   {split:<20s}: "
            f"{len(w):>5,} workouts, "
            f"{w['user_id'].nunique():>3} users, "
            f"avg TRIMP={w['trimp_banister'].mean():.1f}"
        )

    # check time split makes sense
    logger.info(f"\n TIME SPLIT COVERAGE:")
    for uid in sorted(test_users)[:5]:
        uw = workouts[workouts['user_id'] == uid]
        n_train = (uw['time_split'] == 'train').sum()
        n_test = (uw['time_split'] == 'test').sum()
        logger.info(f"   User {uid}: {n_train} train / {n_test} test")

    return user_split, workouts, daily


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(name)s | %(levelname)s | %(message)s',
    )
    run_splits()