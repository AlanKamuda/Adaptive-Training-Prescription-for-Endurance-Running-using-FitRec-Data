"""
Module 5: Main Pipeline
Orchestrates the full data processing workflow.
"""
import logging
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from config import CONFIG
from src.data_loading import load_fitrec_to_dataframe, extract_workout_summary
from src.data_cleaning import clean_workout_timeseries, filter_workouts_by_quality
from src.user_filtering import compute_user_profiles, filter_reference_users
from src.feature_engineering import (
    compute_training_load_features,
    compute_rolling_training_load
)

logger = logging.getLogger(__name__)


def setup_logging(log_level: str = 'INFO'):
    """Configure logging for the pipeline."""
    logging.basicConfig(
        level=getattr(logging, log_level),
        format='%(asctime)s | %(name)s | %(levelname)s | %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler('pipeline.log', mode='w')
        ]
    )


# def run_pipeline(max_records: int = None):
#     """
#     Execute the full data processing pipeline.
    
#     Steps:
#         1. Load raw FitRec data (filtered to running only)
#         2. Compute workout summaries
#         3. Clean time-series data
#         4. Filter workouts by quality
#         5. Compute user profiles
#         6. Filter for reference user group
#         7. Compute training load features (TRIMP, ATL/CTL/TSB)
#         8. Save processed data
#     """
#     setup_logging()
#     config = CONFIG
    
#     logger.info("=" * 60)
#     logger.info("ENDURANCE TRAINING ANALYSIS — DATA PIPELINE")
#     logger.info("=" * 60)
    
#     # # ================================================================
#     # # STEP 1: Load raw data
#     # # ================================================================
#     # logger.info("\n>>> STEP 1: Loading raw FitRec data...")
    
#     # df_raw = load_fitrec_to_dataframe(
#     #     filepath=config.paths.raw_fitrec_file,
#     #     sport_filter=config.sport_filter.target_sports,
#     #     max_records=max_records
#     # )
    
#     # if df_raw.empty:
#     #     logger.error("No data loaded. Check file path and contents.")
#     #     return
    
#     # logger.info(f"Loaded {len(df_raw)} running workouts from {df_raw['user_id'].nunique()} users")
    
#     # ================================================================
#     # STEP 1: Load raw data
#     # ================================================================
#     logger.info("\n>>> STEP 1: Loading raw FitRec data...")

#     from src.data_loading import load_fitrec_to_dataframe, extract_workout_summary

#     df_raw = load_fitrec_to_dataframe(
#         filepath=config.paths.raw_fitrec_file,
#         sport_filter=config.sport_filter.target_sports,
#         max_records=max_records
#     )

#     if df_raw.empty:
#         logger.error("No data loaded. Check file path and format.")
#         return

#     logger.info(f"Loaded {len(df_raw)} running workouts from {df_raw['user_id'].nunique()} users")

#     # ================================================================
#     # STEP 2: Compute workout summaries
#     # ================================================================
#     logger.info("\n>>> STEP 2: Computing workout summaries...")

#     df_summary = extract_workout_summary(df_raw)

#     # # ================================================================
#     # # STEP 2: Compute workout summaries
#     # # ================================================================
#     # logger.info("\n>>> STEP 2: Computing workout summaries...")
    
#     # df_summary = extract_workout_summary(df_raw)
    
#     logger.info(f"Summary statistics computed for {len(df_summary)} workouts")
#     logger.info(f"\nKey columns stats:")
#     for col in ['duration_seconds', 'distance_meters', 'pace_min_per_km', 'hr_mean']:
#         if col in df_summary.columns:
#             logger.info(f"  {col}: mean={df_summary[col].mean():.2f}, "
#                        f"median={df_summary[col].median():.2f}, "
#                        f"null={df_summary[col].isna().sum()}")
    
#     # ================================================================
#     # STEP 3: Clean time-series data
#     # ================================================================
#     logger.info("\n>>> STEP 3: Cleaning time-series data...")
    
#     df_cleaned_ts = clean_workout_timeseries(df_raw)
    
#     # Update summaries with post-cleaning metrics
#     # (Re-extract summaries from cleaned data)
#     df_summary_clean = extract_workout_summary(df_cleaned_ts)
    
#     # ================================================================
#     # STEP 4: Filter workouts by quality
#     # ================================================================
#     logger.info("\n>>> STEP 4: Filtering workouts by quality...")
    
#     df_passed, df_rejected = filter_workouts_by_quality(df_summary_clean)
    
#     logger.info(f"Quality filter: {len(df_passed)} passed, {len(df_rejected)} rejected")
#     # In run_pipeline(), add checks after STEP 4 and STEP 5:

#     # After STEP 4 (after df_passed, df_rejected = ...)
#     if df_passed.empty:
#         logger.warning("All workouts rejected by quality filter! Relaxing criteria...")
#         df_passed = df_summary_clean.copy()
#         logger.info(f"Proceeding with all {len(df_passed)} workouts for exploration")

#     # After STEP 5 (after user_profiles = compute_user_profiles(...))
#     if user_profiles.empty:
#         logger.error("No user profiles generated. Check data content.")
#         logger.info(f"df_passed columns: {list(df_passed.columns)}")
#         logger.info(f"df_passed shape: {df_passed.shape}")
#         logger.info(f"df_passed user_id nunique: {df_passed['user_id'].nunique() if 'user_id' in df_passed.columns else 'MISSING'}")
#         return
#     # ================================================================
#     # STEP 5: Compute user profiles
#     # ================================================================
#     logger.info("\n>>> STEP 5: Computing user profiles...")
    
#     user_profiles = compute_user_profiles(df_passed)
    
#     logger.info(f"Profiles computed for {len(user_profiles)} users")
#     logger.info(f"\nUser profile distributions:")
#     for col in ['n_workouts', 'history_days', 'avg_workouts_per_week', 
#                 'avg_pace_min_km', 'total_distance_km']:
#         if col in user_profiles.columns:
#             logger.info(f"  {col}: mean={user_profiles[col].mean():.2f}, "
#                        f"median={user_profiles[col].median():.2f}")
    
#     # ================================================================
#     # STEP 6: Filter for reference user group
#     # ================================================================
#     logger.info("\n>>> STEP 6: Selecting reference user group...")
    
#     ref_users, rejected_users = filter_reference_users(user_profiles)
    
    
#     if ref_users.empty or 'user_id' not in ref_users.columns:
#         logger.warning("No users passed reference filters. Using ALL users instead.")
#         ref_users = user_profiles.copy()
    
#     ref_user_ids = set(ref_users['user_id'])

#     logger.info(f"Reference group: {len(ref_users)} users")
    
#     if len(ref_users) == 0:
#         logger.warning("No users passed all filters! Consider relaxing criteria in config.py")
#         logger.info("Saving intermediate results and proceeding with ALL users for exploration...")
#         ref_users = user_profiles.copy()
    
#     # Filter workouts to reference users only
#     ref_user_ids = set(ref_users['user_id'])
#     df_ref_workouts = df_passed[df_passed['user_id'].isin(ref_user_ids)].copy()
    
#     logger.info(f"Reference workouts: {len(df_ref_workouts)}")
    
#     # ================================================================
#     # STEP 7: Compute training load features
#     # ================================================================
#     logger.info("\n>>> STEP 7: Computing training load features...")
    
#     # Merge time-series data back for TRIMP computation
#     # We need the HR arrays from the cleaned time-series DataFrame
#     ts_cols = ['workout_id', 'heart_rate', 'speed']
#     df_ref_with_ts = df_ref_workouts.merge(
#         df_cleaned_ts[ts_cols].rename(columns={
#             'heart_rate': 'heart_rate',
#             'speed': 'speed'
#         }),
#         on='workout_id',
#         how='left',
#         suffixes=('', '_ts')
#     )
    
#     df_ref_features = compute_training_load_features(df_ref_with_ts, ref_users)
    
#     # Compute rolling training load for each reference user
#     logger.info("Computing rolling training load (ATL/CTL/TSB)...")
    
#     all_daily_loads = []
#     for user_id in tqdm(ref_user_ids, desc="Computing rolling load"):
#         user_wkts = df_ref_features[df_ref_features['user_id'] == user_id]
#         if len(user_wkts) > 0:
#             daily_load = compute_rolling_training_load(user_wkts)
#             all_daily_loads.append(daily_load)
    
#     if all_daily_loads:
#         df_daily_load = pd.concat(all_daily_loads, ignore_index=True)
#         logger.info(f"Daily load computed: {len(df_daily_load)} day-records for "
#                     f"{df_daily_load['user_id'].nunique()} users")
#     else:
#         df_daily_load = pd.DataFrame()
    
#     # ================================================================
#     # STEP 8: Save processed data
#     # ================================================================
#     logger.info("\n>>> STEP 8: Saving processed data...")
    
#     # Save workout-level data (without raw arrays to save space)
#     save_cols = [c for c in df_ref_features.columns 
#                  if c not in ['heart_rate', 'speed', 'latitude', 'longitude', 
#                              'altitude', 'timestamp',
#                              'heart_rate_ts', 'speed_ts']]
    
#     df_ref_features[save_cols].to_parquet(
#         config.paths.workouts_clean_parquet, index=False
#     )
#     logger.info(f"Saved clean workouts to {config.paths.workouts_clean_parquet}")
    
#     # Save user profiles
#     ref_users.to_parquet(config.paths.user_profiles_parquet, index=False)
#     logger.info(f"Saved user profiles to {config.paths.user_profiles_parquet}")
    
#     # Save daily training load
#     if not df_daily_load.empty:
#         daily_load_path = config.paths.cleaned_data_dir / "daily_training_load.parquet"
#         df_daily_load.to_parquet(daily_load_path, index=False)
#         logger.info(f"Saved daily training load to {daily_load_path}")
    
#     # Save a CSV summary for quick inspection
#     summary_path = config.paths.cleaned_data_dir / "pipeline_summary.csv"
#     summary_stats = {
#         'total_raw_workouts': len(df_raw),
#         'total_raw_users': df_raw['user_id'].nunique(),
#         'workouts_after_cleaning': len(df_passed),
#         'users_after_cleaning': df_passed['user_id'].nunique(),
#         'reference_users': len(ref_users),
#         'reference_workouts': len(df_ref_workouts),
#         'avg_workouts_per_ref_user': len(df_ref_workouts) / max(len(ref_users), 1),
#     }
#     pd.DataFrame([summary_stats]).to_csv(summary_path, index=False)
    
#     logger.info("\n" + "=" * 60)
#     logger.info("PIPELINE COMPLETE")
#     logger.info("=" * 60)
#     logger.info(f"\nFinal dataset summary:")
#     for k, v in summary_stats.items():
#         logger.info(f"  {k}: {v}")
    
#     return {
#         'workouts': df_ref_features,
#         'user_profiles': ref_users,
#         'daily_load': df_daily_load,
#     }

def run_pipeline(max_records: int = None):
    """
    Execute the full data processing pipeline.
    """
    setup_logging()
    config = CONFIG
    
    logger.info("=" * 60)
    logger.info("ENDURANCE TRAINING ANALYSIS — DATA PIPELINE")
    logger.info("=" * 60)
    
    # ================================================================
    # STEP 1: Load raw data
    # ================================================================
    logger.info("\n>>> STEP 1: Loading raw FitRec data...")
    
    df_raw = load_fitrec_to_dataframe(
        filepath=config.paths.raw_fitrec_file,
        sport_filter=config.sport_filter.target_sports,
        max_records=max_records
    )
    
    if df_raw.empty:
        logger.error("No data loaded. Check file path and format.")
        return None
    
    logger.info(f"Loaded {len(df_raw)} running workouts from {df_raw['user_id'].nunique()} users")
    
    # Add this diagnostic right after loading in pipeline.py, after STEP 1:

    logger.info(f"Columns in df_raw: {list(df_raw.columns)}")
    logger.info(f"Sample heart_rate value: {df_raw['heart_rate'].iloc[0][:5] if 'heart_rate' in df_raw.columns else 'MISSING'}")
    
    # In src/pipeline.py, add this diagnostic after STEP 1:

    # Diagnostic: check what columns actually have data
    logger.info("=== DATA DIAGNOSTIC ===")
    sample_row = df_raw.iloc[0]
    for col in ['heart_rate', 'tar_heart_rate', 'speed', 'tar_derived_speed']:
        if col in df_raw.columns:
            val = sample_row[col]
            if isinstance(val, list) and len(val) > 0:
                logger.info(f"  {col}: {len(val)} points, first 5: {val[:5]}")
            else:
                logger.info(f"  {col}: empty or not a list")
        else:
            logger.info(f"  {col}: COLUMN MISSING")

    # ================================================================
    # STEP 2: Compute workout summaries
    # ================================================================
    logger.info("\n>>> STEP 2: Computing workout summaries...")
    
    df_summary = extract_workout_summary(df_raw)
    
    logger.info(f"Summary statistics computed for {len(df_summary)} workouts")
    logger.info(f"\nKey columns stats:")
    for col in ['duration_seconds', 'distance_meters', 'pace_min_per_km', 'hr_mean']:
        if col in df_summary.columns:
            logger.info(f"  {col}: mean={df_summary[col].mean():.2f}, "
                       f"median={df_summary[col].median():.2f}, "
                       f"null={df_summary[col].isna().sum()}")
    
    # ================================================================
    # STEP 3: Clean time-series data
    # ================================================================
    logger.info("\n>>> STEP 3: Cleaning time-series data...")
    
    df_cleaned_ts = clean_workout_timeseries(df_raw)
    
    # Re-extract summaries from cleaned data
    df_summary_clean = extract_workout_summary(df_cleaned_ts)
    
    # ================================================================
    # STEP 4: Filter workouts by quality
    # ================================================================
    logger.info("\n>>> STEP 4: Filtering workouts by quality...")
    
    df_passed, df_rejected = filter_workouts_by_quality(df_summary_clean)
    
    logger.info(f"Quality filter: {len(df_passed)} passed, {len(df_rejected)} rejected")
    
    # Safety check
    if df_passed.empty:
        logger.warning("All workouts rejected! Using unfiltered data.")
        df_passed = df_summary_clean.copy()
    
    # ================================================================
    # STEP 5: Compute user profiles
    # ================================================================
    logger.info("\n>>> STEP 5: Computing user profiles...")
    
    user_profiles = compute_user_profiles(df_passed)
    
    if user_profiles.empty:
        logger.error("No user profiles generated!")
        logger.info(f"df_passed shape: {df_passed.shape}")
        logger.info(f"df_passed columns: {list(df_passed.columns)}")
        return None
    
    logger.info(f"Profiles computed for {len(user_profiles)} users")
    
    # ================================================================
    # STEP 6: Filter for reference user group
    # ================================================================
    logger.info("\n>>> STEP 6: Selecting reference user group...")
    
    ref_users, rejected_users = filter_reference_users(user_profiles)
    
    if ref_users.empty or 'user_id' not in ref_users.columns:
        logger.warning("No users passed reference filters. Using ALL users.")
        ref_users = user_profiles.copy()
    
    logger.info(f"Reference group: {len(ref_users)} users")
    
    # Filter workouts to reference users only
    ref_user_ids = set(ref_users['user_id'])
    df_ref_workouts = df_passed[df_passed['user_id'].isin(ref_user_ids)].copy()
    
    logger.info(f"Reference workouts: {len(df_ref_workouts)}")
    
    # ================================================================
    # STEP 7: Compute training load features
    # ================================================================
    logger.info("\n>>> STEP 7: Computing training load features...")
    
    # Merge time-series data back for TRIMP computation
    ts_cols = ['workout_id', 'heart_rate', 'speed']
    available_ts_cols = [c for c in ts_cols if c in df_cleaned_ts.columns]
    
    if 'workout_id' in df_ref_workouts.columns and 'workout_id' in df_cleaned_ts.columns:
        df_ref_with_ts = df_ref_workouts.merge(
            df_cleaned_ts[available_ts_cols],
            on='workout_id',
            how='left',
            suffixes=('', '_ts')
        )
    else:
        df_ref_with_ts = df_ref_workouts.copy()
    
    df_ref_features = compute_training_load_features(df_ref_with_ts, ref_users)
    
    # Compute rolling training load for each reference user
    logger.info("Computing rolling training load (ATL/CTL/TSB)...")
    
    all_daily_loads = []
    for user_id in tqdm(ref_user_ids, desc="Computing rolling load"):
        user_wkts = df_ref_features[df_ref_features['user_id'] == user_id]
        if len(user_wkts) > 0:
            daily_load = compute_rolling_training_load(user_wkts)
            if not daily_load.empty:
                all_daily_loads.append(daily_load)
    
    if all_daily_loads:
        df_daily_load = pd.concat(all_daily_loads, ignore_index=True)
        logger.info(f"Daily load computed: {len(df_daily_load)} day-records")
    else:
        df_daily_load = pd.DataFrame()
        logger.warning("No daily load data generated")
    
    # ================================================================
    # STEP 8: Save processed data
    # ================================================================
    logger.info("\n>>> STEP 8: Saving processed data...")
    
    # Save workout-level data (without raw arrays)
    exclude_cols = ['heart_rate', 'speed', 'latitude', 'longitude', 
                    'altitude', 'timestamp', 'heart_rate_ts', 'speed_ts',
                    'heart_rate_residual', 'derived_speed_residual', 'distance_residual',
                    'since_begin', 'since_last', 'time_elapsed']
    save_cols = [c for c in df_ref_features.columns if c not in exclude_cols]
    
    df_ref_features[save_cols].to_parquet(config.paths.workouts_clean_parquet, index=False)
    logger.info(f"Saved clean workouts to {config.paths.workouts_clean_parquet}")
    
    # Save user profiles
    ref_users.to_parquet(config.paths.user_profiles_parquet, index=False)
    logger.info(f"Saved user profiles to {config.paths.user_profiles_parquet}")
    
    # Save daily training load
    if not df_daily_load.empty:
        daily_load_path = config.paths.cleaned_data_dir / "daily_training_load.parquet"
        df_daily_load.to_parquet(daily_load_path, index=False)
        logger.info(f"Saved daily training load to {daily_load_path}")
    
    # Summary CSV
    summary_path = config.paths.cleaned_data_dir / "pipeline_summary.csv"
    summary_stats = {
        'total_raw_workouts': len(df_raw),
        'total_raw_users': df_raw['user_id'].nunique(),
        'workouts_after_cleaning': len(df_passed),
        'users_after_cleaning': df_passed['user_id'].nunique(),
        'reference_users': len(ref_users),
        'reference_workouts': len(df_ref_workouts),
    }
    pd.DataFrame([summary_stats]).to_csv(summary_path, index=False)
    
    logger.info("\n" + "=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 60)
    
    return {
        'workouts': df_ref_features,
        'user_profiles': ref_users,
        'daily_load': df_daily_load,
    }


