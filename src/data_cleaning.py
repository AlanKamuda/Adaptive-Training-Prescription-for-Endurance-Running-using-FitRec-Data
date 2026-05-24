# """
# Module 2: Data Cleaning
# Handles removal of physiologically implausible values, 
# GPS artifacts, and corrupt workouts.
# """
# import logging
# from typing import Tuple, Dict, Any

# import numpy as np
# import pandas as pd
# from tqdm import tqdm

# from config import CONFIG, PhysiologicalLimits, WorkoutQualityConfig

# logger = logging.getLogger(__name__)


# class WorkoutCleaner:
#     """
#     Cleans individual workout time-series data.
#     Applies physiological plausibility checks and artifact removal.
#     """
    
#     def __init__(
#         self, 
#         physio: PhysiologicalLimits = CONFIG.physio,
#         quality: WorkoutQualityConfig = CONFIG.workout_quality
#     ):
#         self.physio = physio
#         self.quality = quality
#         self.cleaning_stats: Dict[str, int] = {
#             'total_processed': 0,
#             'removed_too_short': 0,
#             'removed_no_timestamp': 0,
#             'removed_duration_bounds': 0,
#             'removed_low_hr_coverage': 0,
#             'removed_low_speed_coverage': 0,
#             'removed_gps_frozen': 0,
#             'removed_physiologically_implausible': 0,
#             'passed': 0,
#         }
    
#     def clean_heart_rate_series(self, hr: np.ndarray) -> Tuple[np.ndarray, float]:
#         """
#         Clean a heart rate time series.
        
#         Steps:
#             1. Replace values outside [hr_min, hr_max] with NaN
#             2. Replace sudden jumps (> max_hr_jump between consecutive) with NaN  
#             3. Forward-fill small gaps, leave large gaps as NaN
#             4. Report fraction of valid data
        
#         Args:
#             hr: Raw heart rate array
            
#         Returns:
#             Tuple of (cleaned HR array, fraction of valid readings)
#         """
#         if len(hr) == 0:
#             return hr, 0.0
        
#         hr_clean = hr.astype(float).copy()
        
#         # Step 1: Bounds check
#         out_of_bounds = (hr_clean < self.physio.hr_min) | (hr_clean > self.physio.hr_max)
#         hr_clean[out_of_bounds] = np.nan
        
#         # Step 2: Spike detection — sudden jumps
#         if len(hr_clean) > 1:
#             diffs = np.abs(np.diff(hr_clean))
#             spike_indices = np.where(diffs > self.physio.max_hr_jump)[0] + 1
#             hr_clean[spike_indices] = np.nan
        
#         # Step 3: Forward-fill gaps up to 5 consecutive NaNs
#         hr_series = pd.Series(hr_clean)
#         hr_clean = hr_series.ffill(limit=5).to_numpy()
        
#         # Compute valid fraction
#         valid_frac = np.sum(np.isfinite(hr_clean)) / len(hr_clean)
        
#         return hr_clean, valid_frac
    
#     def clean_speed_series(self, speed: np.ndarray) -> Tuple[np.ndarray, float]:
#         """
#         Clean a speed time series.
        
#         Steps:
#             1. Replace negative values with 0
#             2. Replace values above speed_max with NaN (GPS artifact)
#             3. Apply median filter for spike removal
#             4. Report fraction of valid data
        
#         Note: FitRec speed may be in m/s or km/h. We detect and normalize to m/s.
#         """
#         if len(speed) == 0:
#             return speed, 0.0
        
#         spd_clean = speed.astype(float).copy()
        
#         # Step 0: Auto-detect units
#         # If median speed > 15, likely km/h → convert to m/s
#         median_spd = np.nanmedian(spd_clean[spd_clean > 0]) if np.any(spd_clean > 0) else 0
#         if median_spd > 15:
#             logger.debug("Speed appears to be in km/h, converting to m/s")
#             spd_clean = spd_clean / 3.6
        
#         # Step 1: Replace negatives
#         spd_clean[spd_clean < 0] = 0.0
        
#         # Step 2: Cap at maximum plausible running speed
#         spd_clean[spd_clean > self.physio.speed_max] = np.nan
        
#         # Step 3: Median filter for spike removal (window=5)
#         if len(spd_clean) >= 5:
#             spd_series = pd.Series(spd_clean)
#             rolling_median = spd_series.rolling(window=5, center=True, min_periods=1).median()
#             # If a point deviates from rolling median by > 3 m/s, flag it
#             deviation = np.abs(spd_clean - rolling_median.to_numpy())
#             spd_clean[deviation > 3.0] = np.nan
        
#         # Forward fill small gaps
#         spd_series = pd.Series(spd_clean)
#         spd_clean = spd_series.ffill(limit=3).to_numpy()
        
#         valid_frac = np.sum(np.isfinite(spd_clean)) / len(spd_clean)
        
#         return spd_clean, valid_frac
    
#     def clean_gps_series(
#         self, 
#         lats: np.ndarray, 
#         lons: np.ndarray,
#         timestamps: np.ndarray
#     ) -> Tuple[np.ndarray, np.ndarray, int]:
#         """
#         Clean GPS coordinate series.
        
#         Steps:
#             1. Remove points outside valid lat/lon bounds
#             2. Remove points with impossibly large jumps (teleportation artifacts)
#             3. Report number of artifacts found
#         """
#         if len(lats) == 0 or len(lons) == 0:
#             return lats, lons, 0
        
#         lat_clean = lats.astype(float).copy()
#         lon_clean = lons.astype(float).copy()
#         n_artifacts = 0
        
#         # Step 1: Bounds check
#         invalid = (
#             (lat_clean < self.physio.latitude_min) | 
#             (lat_clean > self.physio.latitude_max) |
#             (lon_clean < self.physio.longitude_min) | 
#             (lon_clean > self.physio.longitude_max) |
#             ~np.isfinite(lat_clean) | 
#             ~np.isfinite(lon_clean)
#         )
#         lat_clean[invalid] = np.nan
#         lon_clean[invalid] = np.nan
#         n_artifacts += int(np.sum(invalid))
        
#         # Step 2: Jump detection
#         if len(lat_clean) > 1:
#             R = 6_371_000
#             for i in range(1, len(lat_clean)):
#                 if np.isnan(lat_clean[i]) or np.isnan(lat_clean[i-1]):
#                     continue
                
#                 dlat = np.radians(lat_clean[i] - lat_clean[i-1])
#                 dlon = np.radians(lon_clean[i] - lon_clean[i-1])
#                 a = (np.sin(dlat/2)**2 + 
#                      np.cos(np.radians(lat_clean[i-1])) * 
#                      np.cos(np.radians(lat_clean[i])) * 
#                      np.sin(dlon/2)**2)
#                 c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
#                 dist = R * c
                
#                 if dist > self.physio.max_gps_jump_meters:
#                     lat_clean[i] = np.nan
#                     lon_clean[i] = np.nan
#                     n_artifacts += 1
        
#         return lat_clean, lon_clean, n_artifacts
    
#     def clean_altitude_series(self, altitude: np.ndarray) -> np.ndarray:
#         """Clean altitude data: bounds check and spike removal."""
#         if len(altitude) == 0:
#             return altitude
        
#         alt_clean = altitude.astype(float).copy()
        
#         # Bounds check
#         invalid = (
#             (alt_clean < self.physio.altitude_min) | 
#             (alt_clean > self.physio.altitude_max) |
#             ~np.isfinite(alt_clean)
#         )
#         alt_clean[invalid] = np.nan
        
#         # Median filter for barometer spikes
#         if len(alt_clean) >= 5:
#             alt_series = pd.Series(alt_clean)
#             rolling_med = alt_series.rolling(window=5, center=True, min_periods=1).median()
#             deviation = np.abs(alt_clean - rolling_med.to_numpy())
#             alt_clean[deviation > 100] = np.nan  # 100m sudden change = artifact
        
#         return alt_clean
    
#     # def validate_workout(self, row: pd.Series) -> Tuple[bool, str]:
#     #     """
#     #     Validate whether a workout passes quality checks.
        
#     #     Returns:
#     #         Tuple of (is_valid, rejection_reason)
#     #     """
#     #     # Check minimum data points
#     #     if row['ts_length'] < self.quality.min_datapoints:
#     #         return False, 'too_short'
        
#     #     # Check duration
#     #     if pd.isna(row.get('duration_seconds')) or row['duration_seconds'] is None:
#     #         return False, 'no_timestamp'
        
#     #     if (row['duration_seconds'] < self.quality.min_duration_seconds or 
#     #         row['duration_seconds'] > self.quality.max_duration_seconds):
#     #         return False, 'duration_bounds'
        
#     #     # Check HR coverage
#     #     if row['has_hr'] and row.get('hr_valid_frac', 0) < self.quality.min_hr_coverage:
#     #         return False, 'low_hr_coverage'
        
#     #     # Check speed coverage  
#     #     if row['has_speed'] and row.get('speed_valid_frac', 0) < self.quality.min_speed_coverage:
#     #         return False, 'low_speed_coverage'
        
#     #     # Check for GPS freeze (all zero speeds)
#     #     if row.get('zero_speed_frac', 0) > self.quality.max_zero_speed_fraction:
#     #         return False, 'gps_frozen'
        
#     #     # Check physiological plausibility of averages
#     #     if not pd.isna(row.get('hr_mean', np.nan)):
#     #         if (row['hr_mean'] < self.physio.hr_exercise_min or 
#     #             row['hr_mean'] > self.physio.hr_exercise_max):
#     #             return False, 'implausible_hr'
        
#     #     if not pd.isna(row.get('pace_min_per_km', np.nan)):
#     #         if (row['pace_min_per_km'] < self.physio.pace_min or 
#     #             row['pace_min_per_km'] > self.physio.pace_max):
#     #             return False, 'implausible_pace'
        
#     #     return True, 'passed'
# # In WorkoutCleaner.validate_workout, replace the HR/speed coverage checks:

#     def validate_workout(self, row: pd.Series) -> Tuple[bool, str]:
#         if row.get('ts_length', 0) < self.quality.min_datapoints:
#             return False, 'too_short'
        
#         if pd.isna(row.get('duration_seconds')) or row.get('duration_seconds') is None:
#             return False, 'no_timestamp'
        
#         if (row['duration_seconds'] < self.quality.min_duration_seconds or 
#             row['duration_seconds'] > self.quality.max_duration_seconds):
#             return False, 'duration_bounds'
        
#         # # Check HR coverage (only if HR data exists)
#         # hr_frac = row.get('hr_valid_frac', row.get('hr_valid_frac_after_cleaning', None))
#         # if hr_frac is not None and hr_frac < self.quality.min_hr_coverage:
#         #     return False, 'low_hr_coverage'
        

#         # Check HR coverage — only reject if HR exists but is mostly invalid
#         hr_frac = row.get('hr_valid_frac', None)
#         if hr_frac is not None and hr_frac > 0 and hr_frac < self.quality.min_hr_coverage:
#             return False, 'low_hr_coverage'

#         # Check speed coverage (only if speed data exists)
#         spd_frac = row.get('speed_valid_frac', row.get('speed_valid_frac_after_cleaning', None))
#         if spd_frac is not None and spd_frac < self.quality.min_speed_coverage:
#             return False, 'low_speed_coverage'
        
#         if row.get('zero_speed_frac', 0) > self.quality.max_zero_speed_fraction:
#             return False, 'gps_frozen'
        
#         if not pd.isna(row.get('hr_mean', np.nan)):
#             if (row['hr_mean'] < self.physio.hr_exercise_min or 
#                 row['hr_mean'] > self.physio.hr_exercise_max):
#                 return False, 'implausible_hr'
        
#         if not pd.isna(row.get('pace_min_per_km', np.nan)):
#             if (row['pace_min_per_km'] < self.physio.pace_min or 
#                 row['pace_min_per_km'] > self.physio.pace_max):
#                 return False, 'implausible_pace'
        
#         return True, 'passed'

# # def clean_workout_timeseries(df_raw: pd.DataFrame) -> pd.DataFrame:
# #     """
# #     Apply time-series level cleaning to all workouts.
    
# #     This function processes the raw arrays stored in the DataFrame,
# #     cleans them, and updates the summary statistics.
    
# #     Args:
# #         df_raw: DataFrame with raw time-series columns
        
# #     Returns:
# #         DataFrame with cleaned arrays and updated summaries
# #     """
# #     cleaner = WorkoutCleaner()
# #     logger.info("Cleaning workout time-series data...")
    
# #     cleaned_records = []
    
# #     for idx, row in tqdm(df_raw.iterrows(), total=len(df_raw), desc="Cleaning time-series"):
# #         record = row.to_dict()
        
# #         # Clean HR
# #         if row['has_hr'] and len(row['heart_rate']) > 0:
# #             hr_raw = np.array(row['heart_rate'], dtype=float)
# #             hr_clean, hr_valid_frac = cleaner.clean_heart_rate_series(hr_raw)
# #             record['heart_rate'] = hr_clean.tolist()
# #             record['hr_valid_frac_after_cleaning'] = hr_valid_frac
        
# #         # Clean speed
# #         if row['has_speed'] and len(row['speed']) > 0:
# #             spd_raw = np.array(row['speed'], dtype=float)
# #             spd_clean, spd_valid_frac = cleaner.clean_speed_series(spd_raw)
# #             record['speed'] = spd_clean.tolist()
# #             record['speed_valid_frac_after_cleaning'] = spd_valid_frac
        
# #         # Clean GPS
# #         if row['has_gps'] and len(row['latitude']) > 0:
# #             lat_raw = np.array(row['latitude'], dtype=float)
# #             lon_raw = np.array(row['longitude'], dtype=float)
# #             ts_raw = np.array(row['timestamp'], dtype=float) if len(row['timestamp']) > 0 else np.array([])
# #             lat_clean, lon_clean, n_gps_artifacts = cleaner.clean_gps_series(lat_raw, lon_raw, ts_raw)
# #             record['latitude'] = lat_clean.tolist()
# #             record['longitude'] = lon_clean.tolist()
# #             record['n_gps_artifacts'] = n_gps_artifacts
        
# #         # Clean altitude
# #         if row['has_altitude'] and len(row['altitude']) > 0:
# #             alt_raw = np.array(row['altitude'], dtype=float)
# #             alt_clean = cleaner.clean_altitude_series(alt_raw)
# #             record['altitude'] = alt_clean.tolist()
        
# #         cleaned_records.append(record)
    
# #     return pd.DataFrame(cleaned_records)
# # In data_cleaning.py, replace the clean_workout_timeseries function:

# # def clean_workout_timeseries(df_raw: pd.DataFrame) -> pd.DataFrame:
# #     """
# #     Apply time-series level cleaning to all workouts.
# #     Works directly on raw columns: heart_rate, speed, latitude, longitude, altitude.
# #     """
# #     cleaner = WorkoutCleaner()
# #     logger.info("Cleaning workout time-series data...")
    
# #     cleaned_records = []
    
# #     for idx, row in tqdm(df_raw.iterrows(), total=len(df_raw), desc="Cleaning time-series"):
# #         record = row.to_dict()
        
# #         # Clean HR
# #         hr = row.get('heart_rate', [])
# #         if isinstance(hr, list) and len(hr) > 0:
# #             hr_raw = np.array(hr, dtype=float)
# #             hr_clean, hr_valid_frac = cleaner.clean_heart_rate_series(hr_raw)
# #             record['heart_rate'] = hr_clean.tolist()
# #             record['hr_valid_frac_after_cleaning'] = hr_valid_frac
        
# #         # Clean speed
# #         spd = row.get('speed', [])
# #         if isinstance(spd, list) and len(spd) > 0:
# #             spd_raw = np.array(spd, dtype=float)
# #             spd_clean, spd_valid_frac = cleaner.clean_speed_series(spd_raw)
# #             record['speed'] = spd_clean.tolist()
# #             record['speed_valid_frac_after_cleaning'] = spd_valid_frac
        
# #         # Clean GPS
# #         lat = row.get('latitude', [])
# #         lon = row.get('longitude', [])
# #         if isinstance(lat, list) and len(lat) > 0 and isinstance(lon, list) and len(lon) > 0:
# #             lat_raw = np.array(lat, dtype=float)
# #             lon_raw = np.array(lon, dtype=float)
# #             ts_raw = np.array(row.get('timestamp', []), dtype=float) if isinstance(row.get('timestamp', []), list) and len(row.get('timestamp', [])) > 0 else np.array([])
# #             lat_clean, lon_clean, n_gps_artifacts = cleaner.clean_gps_series(lat_raw, lon_raw, ts_raw)
# #             record['latitude'] = lat_clean.tolist()
# #             record['longitude'] = lon_clean.tolist()
# #             record['n_gps_artifacts'] = n_gps_artifacts
        
# #         # Clean altitude
# #         alt = row.get('altitude', [])
# #         if isinstance(alt, list) and len(alt) > 0:
# #             alt_raw = np.array(alt, dtype=float)
# #             alt_clean = cleaner.clean_altitude_series(alt_raw)
# #             record['altitude'] = alt_clean.tolist()
        
# #         cleaned_records.append(record)
    
# #     return pd.DataFrame(cleaned_records)

# def clean_workout_timeseries(df_raw: pd.DataFrame) -> pd.DataFrame:
#     """
#     Apply time-series level cleaning to all workouts.
#     """
#     cleaner = WorkoutCleaner()
#     logger.info("Cleaning workout time-series data...")
    
#     cleaned_records = []
    
#     for idx, row in tqdm(df_raw.iterrows(), total=len(df_raw), desc="Cleaning time-series"):
#         record = row.to_dict()
        
#         # Clean HR
#         hr = record.get('heart_rate', [])
#         if isinstance(hr, list) and len(hr) > 0:
#             hr_raw = np.array(hr, dtype=float)
#             hr_clean, hr_valid_frac = cleaner.clean_heart_rate_series(hr_raw)
#             record['heart_rate'] = hr_clean.tolist()
#             record['hr_valid_frac_after_cleaning'] = hr_valid_frac
#         else:
#             record['hr_valid_frac_after_cleaning'] = 0.0
        
#         # Clean speed
#         spd = record.get('speed', [])
#         if isinstance(spd, list) and len(spd) > 0:
#             spd_raw = np.array(spd, dtype=float)
#             spd_clean, spd_valid_frac = cleaner.clean_speed_series(spd_raw)
#             record['speed'] = spd_clean.tolist()
#             record['speed_valid_frac_after_cleaning'] = spd_valid_frac
#         else:
#             record['speed_valid_frac_after_cleaning'] = 0.0
        
#         # Clean GPS
#         lat = record.get('latitude', [])
#         lon = record.get('longitude', [])
#         if isinstance(lat, list) and len(lat) > 0 and isinstance(lon, list) and len(lon) > 0:
#             lat_raw = np.array(lat, dtype=float)
#             lon_raw = np.array(lon, dtype=float)
#             ts = record.get('timestamp', [])
#             ts_raw = np.array(ts, dtype=float) if isinstance(ts, list) and len(ts) > 0 else np.array([])
#             lat_clean, lon_clean, n_gps_artifacts = cleaner.clean_gps_series(lat_raw, lon_raw, ts_raw)
#             record['latitude'] = lat_clean.tolist()
#             record['longitude'] = lon_clean.tolist()
#             record['n_gps_artifacts'] = n_gps_artifacts
        
#         # Clean altitude
#         alt = record.get('altitude', [])
#         if isinstance(alt, list) and len(alt) > 0:
#             alt_raw = np.array(alt, dtype=float)
#             alt_clean = cleaner.clean_altitude_series(alt_raw)
#             record['altitude'] = alt_clean.tolist()
        
#         cleaned_records.append(record)
    
#     return pd.DataFrame(cleaned_records)

# def filter_workouts_by_quality(
#     df_summary: pd.DataFrame
# ) -> Tuple[pd.DataFrame, pd.DataFrame]:
#     """
#     Filter workouts based on quality criteria.
    
#     Args:
#         df_summary: DataFrame with workout summary statistics
        
#     Returns:
#         Tuple of (passed_df, rejected_df)
#     """
#     cleaner = WorkoutCleaner()
#     logger.info("Filtering workouts by quality criteria...")
    
#     validation_results = []
    
#     for idx, row in tqdm(df_summary.iterrows(), total=len(df_summary), desc="Validating"):
#         is_valid, reason = cleaner.validate_workout(row)
#         validation_results.append({
#             'workout_id': row['workout_id'],
#             'is_valid': is_valid,
#             'rejection_reason': reason
#         })
#         cleaner.cleaning_stats['total_processed'] += 1
#         if is_valid:
#             cleaner.cleaning_stats['passed'] += 1
#         else:
#             key = f'removed_{reason}'
#             if key in cleaner.cleaning_stats:
#                 cleaner.cleaning_stats[key] += 1
    
#     validation_df = pd.DataFrame(validation_results)
    
#     # Log statistics
#     logger.info("=== Workout Quality Filtering Results ===")
#     for key, val in cleaner.cleaning_stats.items():
#         logger.info(f"  {key}: {val}")
    
#     # Rejection reasons summary
#     rejection_counts = (
#         validation_df[~validation_df['is_valid']]
#         ['rejection_reason']
#         .value_counts()
#     )
#     logger.info(f"\nRejection reasons:\n{rejection_counts}")
    
#     # Split
#     valid_ids = set(validation_df[validation_df['is_valid']]['workout_id'])
    
#     df_passed = df_summary[df_summary['workout_id'].isin(valid_ids)].copy()
#     df_rejected = df_summary[~df_summary['workout_id'].isin(valid_ids)].copy()
    
#     logger.info(f"Passed: {len(df_passed)} workouts ({100*len(df_passed)/len(df_summary):.1f}%)")
#     logger.info(f"Rejected: {len(df_rejected)} workouts")
    
#     return df_passed, df_rejected

"""
Module 2: Data Cleaning
Physiological plausibility, spike removal, quality filtering.
"""
import logging
from typing import Tuple, Dict

import numpy as np
import pandas as pd
from tqdm import tqdm

from config import CONFIG, PhysiologicalLimits, WorkoutQualityConfig

logger = logging.getLogger(__name__)


class WorkoutCleaner:
    def __init__(self, physio=CONFIG.physio, quality=CONFIG.workout_quality):
        self.physio = physio
        self.quality = quality

    def clean_heart_rate_series(self, hr: np.ndarray) -> Tuple[np.ndarray, float]:
        """Clean HR: bounds check, spike removal, small gap fill."""
        if len(hr) == 0:
            return hr, 0.0

        hr_clean = hr.astype(float).copy()

        # Bounds: 30-230 bpm
        out = (hr_clean < 30) | (hr_clean > 230) | ~np.isfinite(hr_clean)
        hr_clean[out] = np.nan

        # Spike detection
        if len(hr_clean) > 1:
            diffs = np.abs(np.diff(np.nan_to_num(hr_clean, nan=0)))
            spikes = np.where(diffs > self.physio.max_hr_jump)[0] + 1
            hr_clean[spikes] = np.nan

        # Forward fill small gaps
        hr_clean = pd.Series(hr_clean).ffill(limit=5).to_numpy()

        valid_frac = np.sum(np.isfinite(hr_clean)) / len(hr_clean)
        return hr_clean, valid_frac

    def clean_speed_series(self, speed: np.ndarray) -> Tuple[np.ndarray, float]:
        """Clean speed (already in m/s): cap, spike removal."""
        if len(speed) == 0:
            return speed, 0.0

        spd = speed.astype(float).copy()

        # No unit conversion needed — already m/s from loading
        spd[spd < 0] = 0.0
        spd[spd > self.physio.speed_max] = np.nan

        # Median filter for spikes
        if len(spd) >= 5:
            rolling_med = pd.Series(spd).rolling(5, center=True, min_periods=1).median().to_numpy()
            deviation = np.abs(spd - rolling_med)
            spd[deviation > 2.0] = np.nan  # > 2 m/s deviation from local median

        spd = pd.Series(spd).ffill(limit=3).to_numpy()

        valid_frac = np.sum(np.isfinite(spd)) / len(spd)
        return spd, valid_frac

    def clean_gps_series(self, lats, lons, timestamps):
        if len(lats) == 0 or len(lons) == 0:
            return lats, lons, 0

        lat_c = lats.astype(float).copy()
        lon_c = lons.astype(float).copy()
        n_artifacts = 0

        invalid = (~np.isfinite(lat_c) | ~np.isfinite(lon_c) |
                   (np.abs(lat_c) > 90) | (np.abs(lon_c) > 180))
        lat_c[invalid] = np.nan
        lon_c[invalid] = np.nan
        n_artifacts += int(np.sum(invalid))

        return lat_c, lon_c, n_artifacts

    def validate_workout(self, row: pd.Series) -> Tuple[bool, str]:
        """Simplified validation — don't reject for missing channels."""
        ts_len = row.get('ts_length', 0)
        if ts_len < 10:
            return False, 'too_short'

        duration = row.get('duration_seconds')
        if pd.isna(duration) or duration is None:
            return False, 'no_timestamp'
        if duration < 120 or duration > 43200:
            return False, 'duration_bounds'

        # Pace check (only if pace exists)
        pace = row.get('pace_min_per_km')
        if pace is not None and not pd.isna(pace):
            if pace < 2.0 or pace > 15.0:
                return False, 'implausible_pace'

        # Distance check
        dist = row.get('distance_meters')
        if dist is not None and not pd.isna(dist):
            if dist < 200 or dist > 100000:
                return False, 'implausible_distance'

        return True, 'passed'


def clean_workout_timeseries(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Apply time-series level cleaning."""
    cleaner = WorkoutCleaner()
    logger.info("Cleaning workout time-series data...")

    cleaned_records = []

    for idx, row in tqdm(df_raw.iterrows(), total=len(df_raw), desc="Cleaning time-series"):
        record = row.to_dict()

        hr = record.get('heart_rate', [])
        if isinstance(hr, list) and len(hr) > 0:
            hr_clean, frac = cleaner.clean_heart_rate_series(np.array(hr, dtype=float))
            record['heart_rate'] = hr_clean.tolist()

        spd = record.get('speed', [])
        if isinstance(spd, list) and len(spd) > 0:
            spd_clean, frac = cleaner.clean_speed_series(np.array(spd, dtype=float))
            record['speed'] = spd_clean.tolist()

        lat = record.get('latitude', [])
        lon = record.get('longitude', [])
        if isinstance(lat, list) and len(lat) > 0 and isinstance(lon, list) and len(lon) > 0:
            lat_c, lon_c, _ = cleaner.clean_gps_series(
                np.array(lat, dtype=float), np.array(lon, dtype=float), np.array([])
            )
            record['latitude'] = lat_c.tolist()
            record['longitude'] = lon_c.tolist()

        cleaned_records.append(record)

    return pd.DataFrame(cleaned_records)


def filter_workouts_by_quality(df_summary: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Filter workouts based on quality."""
    cleaner = WorkoutCleaner()
    logger.info("Filtering workouts by quality criteria...")

    results = []
    for idx, row in tqdm(df_summary.iterrows(), total=len(df_summary), desc="Validating"):
        is_valid, reason = cleaner.validate_workout(row)
        results.append({'workout_id': row['workout_id'], 'is_valid': is_valid, 'reason': reason})

    val_df = pd.DataFrame(results)

    # Stats
    passed = val_df['is_valid'].sum()
    total = len(val_df)
    logger.info(f"Passed: {passed} / {total} ({100*passed/total:.1f}%)")

    rejection_counts = val_df[~val_df['is_valid']]['reason'].value_counts()
    if len(rejection_counts) > 0:
        logger.info(f"Rejection reasons:\n{rejection_counts}")

    valid_ids = set(val_df[val_df['is_valid']]['workout_id'])
    return (
        df_summary[df_summary['workout_id'].isin(valid_ids)].copy(),
        df_summary[~df_summary['workout_id'].isin(valid_ids)].copy()
    )