"""
Module 3: User Filtering
Identifies 'regular advanced amateur' runners from the dataset.
These users form the reference cohort for training pattern analysis.
"""
import logging
from typing import Tuple, List

import numpy as np
import pandas as pd

from config import CONFIG, UserFilterConfig

logger = logging.getLogger(__name__)


def compute_user_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-user aggregate statistics and training regularity metrics.
    
    Args:
        df: Clean workout-level DataFrame with columns:
            user_id, start_datetime, duration_seconds, distance_meters,
            pace_min_per_km, hr_mean, elevation_gain, etc.
    
    Returns:
        DataFrame with one row per user and their computed profile.
    """
    logger.info("Computing user profiles...")
    
    profiles = []
    
    for user_id, user_df in df.groupby('user_id'):
        user_df = user_df.sort_values('start_datetime').copy()
        n_workouts = len(user_df)
        
        if n_workouts == 0:
            continue
        
        # --- Temporal analysis ---
        dates = user_df['start_datetime'].dropna()
        if len(dates) < 2:
            first_date = dates.iloc[0] if len(dates) > 0 else pd.NaT
            last_date = first_date
            history_days = 0
        else:
            first_date = dates.min()
            last_date = dates.max()
            history_days = (last_date - first_date).days
        
        # Weekly analysis
        if history_days > 0:
            user_df['week'] = user_df['start_datetime'].dt.isocalendar().week.astype(int)
            user_df['year_week'] = (
                user_df['start_datetime'].dt.year.astype(str) + '_' + 
                user_df['week'].astype(str).str.zfill(2)
            )
            n_active_weeks = user_df['year_week'].nunique()
            total_weeks_in_span = max(history_days / 7.0, 1)
            week_coverage = n_active_weeks / total_weeks_in_span
            avg_workouts_per_week = n_workouts / total_weeks_in_span
            
            # Workouts per active week
            workouts_per_active_week = (
                user_df.groupby('year_week').size()
            )
            avg_workouts_per_active_week = workouts_per_active_week.mean()
            std_workouts_per_active_week = workouts_per_active_week.std()
        else:
            n_active_weeks = 1 if n_workouts > 0 else 0
            week_coverage = 0
            avg_workouts_per_week = 0
            avg_workouts_per_active_week = n_workouts
            std_workouts_per_active_week = 0
        
        # Gap analysis
        if len(dates) > 1:
            sorted_dates = dates.sort_values()
            gaps = sorted_dates.diff().dropna()
            gaps_days = gaps.dt.total_seconds() / 86400.0
            max_gap_days = gaps_days.max()
            mean_gap_days = gaps_days.mean()
            median_gap_days = gaps_days.median()
        else:
            max_gap_days = 0
            mean_gap_days = 0
            median_gap_days = 0
        
        # --- Performance metrics ---
        distances = user_df['distance_meters'].dropna()
        paces = user_df['pace_min_per_km'].dropna()
        durations = user_df['duration_seconds'].dropna()
        hr_means = user_df['hr_mean'].dropna()
        
        total_distance_km = distances.sum() / 1000.0 if len(distances) > 0 else 0
        avg_distance_m = distances.mean() if len(distances) > 0 else 0
        std_distance_m = distances.std() if len(distances) > 1 else 0
        
        avg_pace = paces.mean() if len(paces) > 0 else np.nan
        std_pace = paces.std() if len(paces) > 1 else np.nan
        best_pace = paces.min() if len(paces) > 0 else np.nan
        
        avg_duration = durations.mean() if len(durations) > 0 else 0
        avg_hr = hr_means.mean() if len(hr_means) > 0 else np.nan
        
        # Elevation
        elev_gains = user_df['elevation_gain'].dropna()
        total_elevation = elev_gains.sum() if len(elev_gains) > 0 else 0
        
        profile = {
            'user_id': user_id,
            'n_workouts': n_workouts,
            'first_workout': first_date,
            'last_workout': last_date,
            'history_days': history_days,
            'n_active_weeks': n_active_weeks,
            'week_coverage': week_coverage,
            'avg_workouts_per_week': avg_workouts_per_week,
            'avg_workouts_per_active_week': avg_workouts_per_active_week,
            'std_workouts_per_active_week': std_workouts_per_active_week,
            'max_gap_days': max_gap_days,
            'mean_gap_days': mean_gap_days,
            'median_gap_days': median_gap_days,
            'total_distance_km': total_distance_km,
            'avg_distance_m': avg_distance_m,
            'std_distance_m': std_distance_m,
            'avg_pace_min_km': avg_pace,
            'std_pace_min_km': std_pace,
            'best_pace_min_km': best_pace,
            'avg_duration_s': avg_duration,
            'avg_hr_mean': avg_hr,
            'total_elevation_gain': total_elevation,
            'gender': user_df['gender'].mode().iloc[0] if len(user_df['gender'].mode()) > 0 else 'unknown',
            'has_hr_data': user_df['has_hr'].mean(),  # fraction of workouts with HR
        }
        
        profiles.append(profile)
    
    profiles_df = pd.DataFrame(profiles)
    logger.info(f"Computed profiles for {len(profiles_df)} users")
    
    return profiles_df



# Replace the guard at the start of filter_reference_users():

def filter_reference_users(
    profiles_df: pd.DataFrame,
    config: UserFilterConfig = CONFIG.user_filter
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    
    logger.info("=== Filtering for Reference User Group ===")
    
    if profiles_df.empty:
        logger.warning("Empty profiles_df received")
        return pd.DataFrame(columns=['user_id']), pd.DataFrame(columns=['user_id'])
    
    if 'n_workouts' not in profiles_df.columns:
        logger.warning(f"Malformed profiles_df. Columns: {list(profiles_df.columns)}")
        # Return all users as "selected" if we can't filter
        return profiles_df.copy(), pd.DataFrame(columns=profiles_df.columns)
    

    df = profiles_df.copy()
    initial_count = len(df)
    
    steps = []
    
    # Step 1: Minimum workout count
    mask = df['n_workouts'] >= config.min_total_workouts
    removed = (~mask).sum()
    df = df[mask]
    steps.append(('min_total_workouts', config.min_total_workouts, removed, len(df)))
    logger.info(f"After min_total_workouts >= {config.min_total_workouts}: "
                f"{len(df)} users remain (-{removed})")
    
    # Step 2: Minimum history length
    mask = df['history_days'] >= config.min_history_days
    removed = (~mask).sum()
    df = df[mask]
    steps.append(('min_history_days', config.min_history_days, removed, len(df)))
    logger.info(f"After min_history_days >= {config.min_history_days}: "
                f"{len(df)} users remain (-{removed})")
    
    # Step 3: Minimum active weeks
    mask = df['n_active_weeks'] >= config.min_active_weeks
    removed = (~mask).sum()
    df = df[mask]
    steps.append(('min_active_weeks', config.min_active_weeks, removed, len(df)))
    logger.info(f"After min_active_weeks >= {config.min_active_weeks}: "
                f"{len(df)} users remain (-{removed})")
    
    # Step 4: Week coverage (regularity)
    mask = df['week_coverage'] >= config.min_week_coverage
    removed = (~mask).sum()
    df = df[mask]
    steps.append(('min_week_coverage', config.min_week_coverage, removed, len(df)))
    logger.info(f"After min_week_coverage >= {config.min_week_coverage}: "
                f"{len(df)} users remain (-{removed})")
    
    # Step 5: Average workouts per week
    mask = df['avg_workouts_per_week'] >= config.min_avg_workouts_per_week
    removed = (~mask).sum()
    df = df[mask]
    steps.append(('min_avg_workouts_per_week', config.min_avg_workouts_per_week, removed, len(df)))
    logger.info(f"After min_avg_workouts_per_week >= {config.min_avg_workouts_per_week}: "
                f"{len(df)} users remain (-{removed})")
    
    # Step 6: Maximum training gap
    mask = df['max_gap_days'] <= config.max_gap_days
    removed = (~mask).sum()
    df = df[mask]
    steps.append(('max_gap_days', config.max_gap_days, removed, len(df)))
    logger.info(f"After max_gap_days <= {config.max_gap_days}: "
                f"{len(df)} users remain (-{removed})")
    
    # Step 7: Pace range (advanced amateur)
    mask = (df['avg_pace_min_km'] >= config.min_avg_pace) & (df['avg_pace_min_km'] <= config.max_avg_pace)
    removed = (~mask).sum()
    df = df[mask]
    steps.append(('pace_range', f"{config.min_avg_pace}-{config.max_avg_pace}", removed, len(df)))
    logger.info(f"After pace in [{config.min_avg_pace}, {config.max_avg_pace}] min/km: "
                f"{len(df)} users remain (-{removed})")
    
    # Step 8: Minimum average distance
    mask = df['avg_distance_m'] >= config.min_avg_distance
    removed = (~mask).sum()
    df = df[mask]
    steps.append(('min_avg_distance', config.min_avg_distance, removed, len(df)))
    logger.info(f"After min_avg_distance >= {config.min_avg_distance}m: "
                f"{len(df)} users remain (-{removed})")
    
    # Step 9: Minimum total distance
    mask = df['total_distance_km'] >= config.min_total_distance_km
    removed = (~mask).sum()
    df = df[mask]
    steps.append(('min_total_distance_km', config.min_total_distance_km, removed, len(df)))
    logger.info(f"After min_total_distance_km >= {config.min_total_distance_km}: "
                f"{len(df)} users remain (-{removed})")
    
    # Summary
    logger.info(f"\n=== SELECTION SUMMARY ===")
    logger.info(f"Initial users: {initial_count}")
    logger.info(f"Selected users: {len(df)} ({100*len(df)/initial_count:.1f}%)")
    
    filtering_report = pd.DataFrame(steps, columns=['criterion', 'threshold', 'removed', 'remaining'])
    logger.info(f"\nFiltering report:\n{filtering_report.to_string(index=False)}")
    
    selected_ids = set(df['user_id'])
    rejected = profiles_df[~profiles_df['user_id'].isin(selected_ids)]
    
    return df, rejected