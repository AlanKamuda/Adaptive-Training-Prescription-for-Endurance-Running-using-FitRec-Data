"""
Module 4: Feature Engineering
Computes training load metrics (TRIMP, EWMA, TSB) for use in 
Banister impulse-response models and RL environments.
"""
import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_trimp(
    hr_series: np.ndarray,
    duration_minutes: float,
    hr_rest: float = 60.0,
    hr_max: float = 190.0,
    gender: str = 'male'
) -> float:
    """
    Compute Banister's TRIMP (Training Impulse).
    
    TRIMP = duration * delta_HR_ratio * exp(b * delta_HR_ratio)
    
    where:
        delta_HR_ratio = (HR_avg - HR_rest) / (HR_max - HR_rest)
        b = 1.92 for males, 1.67 for females
    
    Args:
        hr_series: Array of heart rate values during exercise
        duration_minutes: Workout duration in minutes
        hr_rest: Resting heart rate (default 60)
        hr_max: Maximum heart rate (default 190)
        gender: 'male' or 'female'
    
    Returns:
        TRIMP value (arbitrary units)
    """
    if len(hr_series) == 0 or duration_minutes <= 0:
        return 0.0
    
    hr_valid = hr_series[np.isfinite(hr_series)]
    if len(hr_valid) == 0:
        return 0.0
    
    hr_avg = np.mean(hr_valid)
    
    if hr_max <= hr_rest:
        return 0.0
    
    delta_hr_ratio = (hr_avg - hr_rest) / (hr_max - hr_rest)
    delta_hr_ratio = np.clip(delta_hr_ratio, 0, 1)
    
    b = 1.92 if gender == 'male' else 1.67
    
    trimp = duration_minutes * delta_hr_ratio * np.exp(b * delta_hr_ratio)
    
    return float(trimp)


def compute_edward_trimp(
    hr_series: np.ndarray,
    hr_max: float = 190.0,
    time_interval_seconds: float = 5.0
) -> float:
    """
    Edward's TRIMP: time-in-zone based training impulse.
    
    Zones (fraction of HRmax):
        Zone 1: 50-60% — weight 1
        Zone 2: 60-70% — weight 2  
        Zone 3: 70-80% — weight 3
        Zone 4: 80-90% — weight 4
        Zone 5: 90-100% — weight 5
    """
    if len(hr_series) == 0:
        return 0.0
    
    hr_valid = hr_series[np.isfinite(hr_series)]
    if len(hr_valid) == 0:
        return 0.0
    
    hr_frac = hr_valid / hr_max
    
    zone_weights = [
        (0.5, 0.6, 1),
        (0.6, 0.7, 2),
        (0.7, 0.8, 3),
        (0.8, 0.9, 4),
        (0.9, 1.0, 5),
    ]
    
    trimp = 0.0
    interval_minutes = time_interval_seconds / 60.0
    
    for lower, upper, weight in zone_weights:
        n_points = np.sum((hr_frac >= lower) & (hr_frac < upper))
        trimp += n_points * interval_minutes * weight
    
    # Zone 5+ (above 100% HRmax — can happen)
    n_above = np.sum(hr_frac >= 1.0)
    trimp += n_above * interval_minutes * 5
    
    return float(trimp)


def compute_training_load_features(
    workouts_df: pd.DataFrame,
    user_profiles: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    """
    Compute training load features for each workout.
    
    Features computed:
        - trimp_banister: Banister TRIMP
        - trimp_edwards: Edwards time-in-zone TRIMP
        - hr_zone_distribution: time in each HR zone (5 zones)
        - distance_km: workout distance
        - duration_min: workout duration
        - avg_pace: average pace in min/km
        - intensity_factor: ratio of avg HR to estimated max HR
    
    Args:
        workouts_df: Clean workout DataFrame  
        user_profiles: Optional user profiles with HR data
    
    Returns:
        DataFrame with added training load columns
    """
    logger.info("Computing training load features...")
    
    df = workouts_df.copy()
    
    # Estimate user-level HR max from data if not provided
    user_hr_max = {}
    user_hr_rest = {}
    
    for user_id, user_wkts in df.groupby('user_id'):
        hr_maxes = user_wkts['hr_max'].dropna()
        hr_mins = user_wkts['hr_min'].dropna()
        
        if len(hr_maxes) > 0:
            # Use 95th percentile of observed max HRs as estimated HRmax
            user_hr_max[user_id] = np.percentile(hr_maxes, 95)
        else:
            user_hr_max[user_id] = 190.0  # default
        
        if len(hr_mins) > 0:
            # Use 5th percentile of observed min HRs as estimated resting HR
            user_hr_rest[user_id] = np.percentile(hr_mins, 5)
        else:
            user_hr_rest[user_id] = 60.0  # default
    
    # Compute TRIMP for each workout
    trimp_values = []
    trimp_edwards_values = []
    intensity_factors = []
    
    for idx, row in df.iterrows():
        uid = row['user_id']
        hr_max = user_hr_max.get(uid, 190.0)
        hr_rest = user_hr_rest.get(uid, 60.0)
        gender = row.get('gender', 'male')
        duration_min = row.get('duration_seconds', 0) / 60.0
        
        # Get HR series
        hr = row.get('heart_rate', [])
        if isinstance(hr, list) and len(hr) > 0:
            hr_arr = np.array(hr, dtype=float)
        elif row.get('hr_mean') and not pd.isna(row['hr_mean']):
            # Fallback: use mean HR to create synthetic series
            hr_arr = np.array([row['hr_mean']])
        else:
            hr_arr = np.array([])
        
        # Banister TRIMP
        trimp = compute_trimp(hr_arr, duration_min, hr_rest, hr_max, gender)
        trimp_values.append(trimp)
        
        # Edwards TRIMP
        trimp_e = compute_edward_trimp(hr_arr, hr_max)
        trimp_edwards_values.append(trimp_e)
        
        # Intensity factor
        if not pd.isna(row.get('hr_mean', np.nan)) and hr_max > 0:
            intensity_factors.append(row['hr_mean'] / hr_max)
        else:
            intensity_factors.append(np.nan)
    
    df['trimp_banister'] = trimp_values
    df['trimp_edwards'] = trimp_edwards_values
    df['intensity_factor'] = intensity_factors
    df['distance_km'] = df['distance_meters'] / 1000.0
    df['duration_min'] = df['duration_seconds'] / 60.0
    
    # Store estimated user HR params
    df['estimated_hr_max'] = df['user_id'].map(user_hr_max)
    df['estimated_hr_rest'] = df['user_id'].map(user_hr_rest)
    
    logger.info(f"Training load features computed for {len(df)} workouts")
    logger.info(f"TRIMP stats: mean={df['trimp_banister'].mean():.1f}, "
                f"median={df['trimp_banister'].median():.1f}, "
                f"max={df['trimp_banister'].max():.1f}")
    
    return df


def compute_rolling_training_load(
    user_workouts: pd.DataFrame,
    acute_window: int = 7,
    chronic_window: int = 42
) -> pd.DataFrame:
    """
    Compute Acute Training Load (ATL), Chronic Training Load (CTL), 
    and Training Stress Balance (TSB) for a single user's workout history.
    
    This implements the Banister impulse-response model:
        ATL = EWMA of daily TRIMP over acute_window days
        CTL = EWMA of daily TRIMP over chronic_window days
        TSB = CTL - ATL  (positive = fresh, negative = fatigued)
    
    Args:
        user_workouts: DataFrame of one user's workouts, sorted by date
        acute_window: ATL window in days (default 7)
        chronic_window: CTL window in days (default 42)
    
    Returns:
        DataFrame with daily ATL, CTL, TSB values
    """
    if len(user_workouts) == 0:
        return pd.DataFrame()
    
    df = user_workouts.sort_values('start_datetime').copy()
    
    # Create daily TRIMP aggregation
    df['date'] = df['start_datetime'].dt.date
    daily_trimp = df.groupby('date')['trimp_banister'].sum().reset_index()
    daily_trimp.columns = ['date', 'daily_trimp']
    daily_trimp['date'] = pd.to_datetime(daily_trimp['date'])
    
    # Create continuous date range
    date_range = pd.date_range(
        start=daily_trimp['date'].min(),
        end=daily_trimp['date'].max(),
        freq='D'
    )
    
    daily_full = pd.DataFrame({'date': date_range})
    daily_full = daily_full.merge(daily_trimp, on='date', how='left')
    daily_full['daily_trimp'] = daily_full['daily_trimp'].fillna(0)
    
    # Compute EWMA
    # EWMA decay factor: alpha = 2 / (window + 1)
    daily_full['ATL'] = daily_full['daily_trimp'].ewm(span=acute_window, adjust=False).mean()
    daily_full['CTL'] = daily_full['daily_trimp'].ewm(span=chronic_window, adjust=False).mean()
    daily_full['TSB'] = daily_full['CTL'] - daily_full['ATL']
    
    # Monotony and strain (Foster)
    daily_full['weekly_monotony'] = (
        daily_full['daily_trimp']
        .rolling(window=7, min_periods=7)
        .apply(lambda x: x.mean() / x.std() if x.std() > 0 else 0)
    )
    daily_full['weekly_strain'] = (
        daily_full['daily_trimp'].rolling(window=7, min_periods=7).sum() * 
        daily_full['weekly_monotony']
    )
    
    daily_full['user_id'] = df['user_id'].iloc[0]
    
    return daily_full