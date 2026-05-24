# # """
# # Module 1: Raw Data Loading
# # Handles reading the FitRec JSON-lines file and initial parsing.
# # """
# # import json
# # import logging
# # from pathlib import Path
# # from typing import Generator, Dict, Any, Optional, List

# # import numpy as np
# # import pandas as pd
# # from tqdm import tqdm

# # logger = logging.getLogger(__name__)


# # def stream_fitrec_records(filepath: Path) -> Generator[Dict[str, Any], None, None]:
# #     """
# #     Generator that streams individual workout records from fitrec_proper.json.
    
# #     The file is JSON-lines format: each line is a separate JSON object.
# #     Streaming avoids loading the entire file into memory at once.
    
# #     Yields:
# #         Dict containing raw workout data.
# #     """
# #     logger.info(f"Streaming records from {filepath}")
    
# #     with open(filepath, 'r', encoding='utf-8') as f:
# #         for line_num, line in enumerate(f, 1):
# #             line = line.strip()
# #             if not line:
# #                 continue
# #             try:
# #                 record = json.loads(line)
# #                 yield record
# #             except json.JSONDecodeError as e:
# #                 logger.warning(f"Skipping malformed JSON at line {line_num}: {e}")
# #                 continue


# # def count_records(filepath: Path) -> int:
# #     """Count total number of records (lines) in the file for progress bars."""
# #     with open(filepath, 'r') as f:
# #         return sum(1 for line in f if line.strip())


# # def parse_workout_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
# #     """
# #     Parse a single raw FitRec workout record into a structured format.
    
# #     FitRec schema (typical fields):
# #         - id: workout identifier
# #         - sport: sport type string
# #         - userId: user identifier  
# #         - gender: user gender
# #         - heart_rate: list of HR values (bpm)
# #         - speed: list of speed values (m/s? km/h? — needs verification)
# #         - longitude: list of longitude values
# #         - latitude: list of latitude values
# #         - altitude: list of altitude values
# #         - timestamp: list of unix timestamps
# #         - url: endomondo workout URL
    
# #     Returns:
# #         Parsed dictionary or None if record is fundamentally broken.
# #     """
# #     try:
# #         workout_id = record.get('id', None)
# #         user_id = record.get('userId', None)
# #         sport = record.get('sport', '').strip().lower()
# #         gender = record.get('gender', 'unknown')
        
# #         if workout_id is None or user_id is None:
# #             return None
        
# #         # Extract time series arrays
# #         heart_rate = record.get('heart_rate', [])
# #         speed = record.get('speed', [])
# #         longitude = record.get('longitude', [])
# #         latitude = record.get('latitude', [])
# #         altitude = record.get('altitude', [])
# #         timestamp = record.get('timestamp', [])
        
# #         # Determine the length of the time series
# #         # Use timestamp length as reference since it's most fundamental
# #         ts_length = len(timestamp) if timestamp else 0
        
# #         # Compute aggregate metrics from arrays
# #         parsed = {
# #             'workout_id': str(workout_id),
# #             'user_id': str(user_id),
# #             'sport': sport,
# #             'gender': gender,
# #             'ts_length': ts_length,
            
# #             # Store whether each channel exists
# #             'has_hr': len(heart_rate) > 0,
# #             'has_speed': len(speed) > 0,
# #             'has_gps': len(latitude) > 0 and len(longitude) > 0,
# #             'has_altitude': len(altitude) > 0,
            
# #             # Raw arrays (will be processed later)
# #             'heart_rate': heart_rate if heart_rate else [],
# #             'speed': speed if speed else [],
# #             'longitude': longitude if longitude else [],
# #             'latitude': latitude if latitude else [],
# #             'altitude': altitude if altitude else [],
# #             'timestamp': timestamp if timestamp else [],
# #         }
        
# #         # Extract start time
# #         if timestamp and len(timestamp) > 0:
# #             parsed['start_timestamp'] = min(timestamp)
# #             parsed['end_timestamp'] = max(timestamp)
# #             parsed['duration_seconds'] = parsed['end_timestamp'] - parsed['start_timestamp']
# #         else:
# #             parsed['start_timestamp'] = None
# #             parsed['end_timestamp'] = None
# #             parsed['duration_seconds'] = None
        
# #         return parsed
        
# #     except Exception as e:
# #         logger.warning(f"Error parsing record {record.get('id', '?')}: {e}")
# #         return None


# # def load_fitrec_to_dataframe(
# #     filepath: Path,
# #     sport_filter: Optional[List[str]] = None,
# #     max_records: Optional[int] = None
# # ) -> pd.DataFrame:
# #     """
# #     Load and parse the FitRec dataset into a Pandas DataFrame.
    
# #     This creates a 'wide' DataFrame where each row is a workout,
# #     and time-series data is stored as lists within cells.
    
# #     Args:
# #         filepath: Path to fitrec_proper.json
# #         sport_filter: If provided, only keep workouts matching these sports (lowercase).
# #         max_records: If provided, stop after this many records (for debugging).
    
# #     Returns:
# #         DataFrame with parsed workout records.
# #     """
# #     logger.info("Loading FitRec dataset...")
    
# #     total = count_records(filepath)
# #     logger.info(f"Total lines in file: {total}")
    
# #     records = []
# #     skipped_sport = 0
# #     skipped_parse = 0
    
# #     for i, raw_record in enumerate(tqdm(
# #         stream_fitrec_records(filepath), 
# #         total=total, 
# #         desc="Loading workouts"
# #     )):
# #         if max_records and i >= max_records:
# #             break
            
# #         parsed = parse_workout_record(raw_record)
        
# #         if parsed is None:
# #             skipped_parse += 1
# #             continue
        
# #         # Apply sport filter early to save memory
# #         if sport_filter:
# #             normalized_filter = [s.lower() for s in sport_filter]
# #             if parsed['sport'] not in normalized_filter:
# #                 skipped_sport += 1
# #                 continue
        
# #         records.append(parsed)
    
# #     logger.info(f"Parsed {len(records)} records. "
# #                 f"Skipped {skipped_parse} (parse errors), "
# #                 f"{skipped_sport} (sport filter).")
    
# #     if not records:
# #         logger.warning("No records loaded!")
# #         return pd.DataFrame()
    
# #     df = pd.DataFrame(records)
    
# #     # Convert start_timestamp to datetime
# #     if 'start_timestamp' in df.columns:
# #         df['start_datetime'] = pd.to_datetime(
# #             df['start_timestamp'], unit='s', errors='coerce'
# #         )
# #         df['end_datetime'] = pd.to_datetime(
# #             df['end_timestamp'], unit='s', errors='coerce'
# #         )
    
# #     # Basic info
# #     logger.info(f"DataFrame shape: {df.shape}")
# #     logger.info(f"Unique users: {df['user_id'].nunique()}")
# #     logger.info(f"Sports distribution:\n{df['sport'].value_counts().head(20)}")
# #     logger.info(f"Date range: {df['start_datetime'].min()} to {df['start_datetime'].max()}")
    
# #     return df


# # def extract_workout_summary(df: pd.DataFrame) -> pd.DataFrame:
# #     """
# #     Compute summary statistics for each workout from its time-series data.
# #     This creates a clean 'flat' table for filtering and analysis.
    
# #     Args:
# #         df: DataFrame with time-series columns (heart_rate, speed, etc.)
    
# #     Returns:
# #         DataFrame with computed summary columns added.
# #     """
# #     logger.info("Computing workout summaries...")
    
# #     summaries = []
    
# #     for idx, row in tqdm(df.iterrows(), total=len(df), desc="Computing summaries"):
# #         summary = {
# #             'workout_id': row['workout_id'],
# #             'user_id': row['user_id'],
# #             'sport': row['sport'],
# #             'gender': row['gender'],
# #             'start_datetime': row.get('start_datetime'),
# #             'duration_seconds': row.get('duration_seconds'),
# #             'ts_length': row['ts_length'],
# #             'has_hr': row['has_hr'],
# #             'has_speed': row['has_speed'],
# #             'has_gps': row['has_gps'],
# #             'has_altitude': row['has_altitude'],
# #         }
        
# #         # Heart rate statistics
# #         hr = np.array(row['heart_rate'], dtype=float) if row['has_hr'] else np.array([])
# #         if len(hr) > 0:
# #             hr_valid = hr[(hr > 0) & np.isfinite(hr)]
# #             summary['hr_mean'] = np.mean(hr_valid) if len(hr_valid) > 0 else np.nan
# #             summary['hr_max'] = np.max(hr_valid) if len(hr_valid) > 0 else np.nan
# #             summary['hr_min'] = np.min(hr_valid) if len(hr_valid) > 0 else np.nan
# #             summary['hr_std'] = np.std(hr_valid) if len(hr_valid) > 1 else np.nan
# #             summary['hr_valid_frac'] = len(hr_valid) / len(hr) if len(hr) > 0 else 0
# #             summary['hr_n_points'] = len(hr)
# #         else:
# #             summary.update({
# #                 'hr_mean': np.nan, 'hr_max': np.nan, 'hr_min': np.nan,
# #                 'hr_std': np.nan, 'hr_valid_frac': 0.0, 'hr_n_points': 0
# #             })
        
# #         # Speed statistics
# #         spd = np.array(row['speed'], dtype=float) if row['has_speed'] else np.array([])
# #         if len(spd) > 0:
# #             spd_valid = spd[np.isfinite(spd) & (spd >= 0)]
# #             spd_moving = spd_valid[spd_valid > 0.5]  # "moving" threshold: 0.5 m/s
            
# #             summary['speed_mean'] = np.mean(spd_valid) if len(spd_valid) > 0 else np.nan
# #             summary['speed_max'] = np.max(spd_valid) if len(spd_valid) > 0 else np.nan
# #             summary['speed_mean_moving'] = np.mean(spd_moving) if len(spd_moving) > 0 else np.nan
# #             summary['speed_std'] = np.std(spd_valid) if len(spd_valid) > 1 else np.nan
# #             summary['speed_valid_frac'] = len(spd_valid) / len(spd) if len(spd) > 0 else 0
# #             summary['speed_n_points'] = len(spd)
# #             summary['zero_speed_frac'] = np.sum(spd_valid < 0.1) / len(spd_valid) if len(spd_valid) > 0 else 0
            
# #             # Estimate distance from speed * time intervals
# #             if len(row['timestamp']) == len(spd) and len(spd) > 1:
# #                 ts = np.array(row['timestamp'], dtype=float)
# #                 dt = np.diff(ts)  # time deltas in seconds
# #                 # Use trapezoidal integration
# #                 avg_speed = (spd_valid[:-1] + spd_valid[1:]) / 2 if len(spd_valid) == len(dt) + 1 else spd[:-1]
# #                 if len(avg_speed) == len(dt):
# #                     valid_mask = (dt > 0) & (dt < 300)  # max 5 min gap
# #                     summary['distance_meters'] = np.sum(avg_speed[valid_mask] * dt[valid_mask])
# #                 else:
# #                     summary['distance_meters'] = np.nan
# #             else:
# #                 summary['distance_meters'] = np.nan
                
# #             # Pace (min/km) from mean moving speed
# #             if summary['speed_mean_moving'] and summary['speed_mean_moving'] > 0:
# #                 summary['pace_min_per_km'] = (1000.0 / summary['speed_mean_moving']) / 60.0
# #             else:
# #                 summary['pace_min_per_km'] = np.nan
# #         else:
# #             summary.update({
# #                 'speed_mean': np.nan, 'speed_max': np.nan, 'speed_mean_moving': np.nan,
# #                 'speed_std': np.nan, 'speed_valid_frac': 0.0, 'speed_n_points': 0,
# #                 'zero_speed_frac': 0.0, 'distance_meters': np.nan, 'pace_min_per_km': np.nan
# #             })
        
# #         # GPS-based distance (Haversine)
# #         if row['has_gps'] and len(row['latitude']) > 1:
# #             try:
# #                 lats = np.array(row['latitude'], dtype=float)
# #                 lons = np.array(row['longitude'], dtype=float)
# #                 valid_gps = np.isfinite(lats) & np.isfinite(lons)
# #                 if np.sum(valid_gps) > 1:
# #                     summary['gps_distance_meters'] = _haversine_cumulative_distance(
# #                         lats[valid_gps], lons[valid_gps]
# #                     )
# #                 else:
# #                     summary['gps_distance_meters'] = np.nan
# #             except Exception:
# #                 summary['gps_distance_meters'] = np.nan
# #         else:
# #             summary['gps_distance_meters'] = np.nan
        
# #         # Altitude statistics
# #         alt = np.array(row['altitude'], dtype=float) if row['has_altitude'] else np.array([])
# #         if len(alt) > 0:
# #             alt_valid = alt[np.isfinite(alt)]
# #             if len(alt_valid) > 1:
# #                 alt_diff = np.diff(alt_valid)
# #                 summary['elevation_gain'] = np.sum(alt_diff[alt_diff > 0])
# #                 summary['elevation_loss'] = np.abs(np.sum(alt_diff[alt_diff < 0]))
# #                 summary['altitude_mean'] = np.mean(alt_valid)
# #                 summary['altitude_max'] = np.max(alt_valid)
# #                 summary['altitude_min'] = np.min(alt_valid)
# #             else:
# #                 summary.update({
# #                     'elevation_gain': np.nan, 'elevation_loss': np.nan,
# #                     'altitude_mean': np.nan, 'altitude_max': np.nan, 'altitude_min': np.nan
# #                 })
# #         else:
# #             summary.update({
# #                 'elevation_gain': np.nan, 'elevation_loss': np.nan,
# #                 'altitude_mean': np.nan, 'altitude_max': np.nan, 'altitude_min': np.nan
# #             })
        
# #         summaries.append(summary)
    
# #     return pd.DataFrame(summaries)


# # def _haversine_cumulative_distance(lats: np.ndarray, lons: np.ndarray) -> float:
# #     """
# #     Compute cumulative Haversine distance along a GPS track.
    
# #     Args:
# #         lats: Array of latitudes in degrees.
# #         lons: Array of longitudes in degrees.
    
# #     Returns:
# #         Total distance in meters.
# #     """
# #     R = 6_371_000  # Earth radius in meters
    
# #     lat_rad = np.radians(lats)
# #     lon_rad = np.radians(lons)
    
# #     dlat = np.diff(lat_rad)
# #     dlon = np.diff(lon_rad)
    
# #     a = (np.sin(dlat / 2) ** 2 + 
# #          np.cos(lat_rad[:-1]) * np.cos(lat_rad[1:]) * np.sin(dlon / 2) ** 2)
# #     c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    
# #     distances = R * c
# #     return float(np.sum(distances))
# # Replace src/data_loading.py with this corrected version:

# """
# Module 1: Raw Data Loading (CORRECTED for actual FitRec format)
# The data is tabular with list-columns stored as strings.
# """
# import ast
# import logging
# from pathlib import Path
# from typing import Optional, List

# import numpy as np
# import pandas as pd
# from tqdm import tqdm
# import os
# logger = logging.getLogger(__name__)


# def safe_parse_list(val) -> List:
#     """Safely parse a string representation of a list into an actual list."""
#     if val is None:
#         return []
#     if isinstance(val, list):
#         return val
#     if isinstance(val, np.ndarray):
#         return val.tolist()
#     if isinstance(val, str):
#         try:
#             parsed = ast.literal_eval(val)
#             return parsed if isinstance(parsed, list) else []
#         except (ValueError, SyntaxError):
#             return []
#     return []


# def load_fitrec_dataframe(
#     filepath: Path,
#     sport_filter: Optional[List[str]] = None,
#     max_records: Optional[int] = None
# ) -> pd.DataFrame:
#     """
#     Load FitRec dataset from parquet/json file.
    
#     Args:
#         filepath: Path to the data file
#         sport_filter: List of sports to keep (lowercase)
#         max_records: Limit number of records (for debugging)
    
#     Returns:
#         DataFrame with parsed list columns
#     """
#     logger.info(f"Loading data from {filepath}")
#     fpath = filepath.parent
#     # Detect file format and load
#     # suffix = filepath.suffix.lower()
#     # if suffix == '.parquet':
#     #     df = pd.read_parquet(filepath)
#     # elif suffix in ['.json', '.jsonl']:
#     #     # Try different JSON formats
#     #     try:
#     #         df = pd.read_json(filepath, lines=True)
#     #     except ValueError:
#     #         df = pd.read_json(filepath)
#     # elif suffix == '.csv':
#     #     df = pd.read_csv(filepath)
#     # else:
#     #     # Try pandas auto-detection
#     #     try:
#     #         df = pd.read_parquet(filepath)
#     #     except:
#     #         df = pd.read_json(filepath, lines=True)
    
#     # logger.info(f"Loaded {len(df)} records, columns: {list(df.columns)}")
    
#     # if max_records:
#     #     df = df.head(max_records)
#     #     logger.info(f"Limited to {max_records} records")
    
#     # # Normalize column names
#     data = np.load(os.path.join(fpath, "processed_endomondoHR_proper.npy"),allow_pickle=True)[0]
#     df = pd.DataFrame.from_records(data)
#     del data
#     df.columns = df.columns.str.lower().str.strip()
    
#     # column_mapping = {
#     #     'userid': 'user_id',
#     #     'id': 'workout_id',
#     #     'tar_heart_rate': 'heart_rate',      # actual HR in bpm
#     #     'tar_derived_speed': 'speed',         # actual speed
#     # }
#     # df = df.rename(columns={k: v for k, v in column_mapping.items() if k in df.columns})
    
#     # # Keep original columns for reference but mark them
#     # residual_cols = {
#     #     'heart_rate': 'heart_rate_residual',   # model residuals, NOT bpm
#     #     'derived_speed': 'derived_speed_residual',
#     #     'distance': 'distance_residual',
#     # }
#     # Only rename if not already overwritten by tar_ mapping
#     for old, new in residual_cols.items():
#         if old in df.columns:
#             df = df.rename(columns={old: new})

#     # Filter by sport
#     if sport_filter and 'sport' in df.columns:
#         df['sport'] = df['sport'].astype(str).str.lower().str.strip()
#         normalized_filter = [s.lower() for s in sport_filter]
        
#         before = len(df)
#         df = df[df['sport'].isin(normalized_filter)]
#         logger.info(f"Sport filter: {before} → {len(df)} records")
    
#     return df


# def parse_list_columns(df: pd.DataFrame) -> pd.DataFrame:
#     """
#     Convert string-encoded list columns to actual Python lists.
#     """
#     logger.info("Parsing list columns...")
    
#     list_columns = [
#         'heart_rate', 'speed', 'latitude', 'longitude', 
#         'altitude', 'timestamp', 'distance', 'time_elapsed',
#         'tar_heart_rate', 'tar_derived_speed', 'since_begin', 'since_last'
#     ]
    
#     for col in tqdm(list_columns, desc="Parsing columns"):
#         if col in df.columns:
#             df[col] = df[col].apply(safe_parse_list)
    
#     return df


# def _haversine_cumulative_distance(lats: np.ndarray, lons: np.ndarray) -> float:
#     """Compute cumulative Haversine distance along a GPS track in meters."""
#     R = 6_371_000
#     lat_rad = np.radians(lats)
#     lon_rad = np.radians(lons)
#     dlat = np.diff(lat_rad)
#     dlon = np.diff(lon_rad)
#     a = (np.sin(dlat / 2) ** 2 + 
#          np.cos(lat_rad[:-1]) * np.cos(lat_rad[1:]) * np.sin(dlon / 2) ** 2)
#     c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
#     return float(np.sum(R * c))



# def extract_workout_summary(df: pd.DataFrame) -> pd.DataFrame:
#     """
#     Compute summary statistics for each workout from its time-series data.
#     """
#     logger.info("Computing workout summaries...")
    
#     summaries = []
    
#     for idx, row in tqdm(df.iterrows(), total=len(df), desc="Computing summaries"):
#         summary = {
#             'workout_id': row.get('workout_id', idx),
#             'user_id': row.get('user_id', None),
#             'sport': row.get('sport', 'unknown'),
#             'gender': row.get('gender', 'unknown'),
#         }
        
#         # Timestamp analysis
#         ts = row.get('timestamp', [])
#         if isinstance(ts, list) and len(ts) > 0:
#             ts_arr = np.array(ts, dtype=float)
#             ts_valid = ts_arr[np.isfinite(ts_arr)]
#             if len(ts_valid) > 0:
#                 summary['start_timestamp'] = float(np.min(ts_valid))
#                 summary['end_timestamp'] = float(np.max(ts_valid))
#                 summary['duration_seconds'] = summary['end_timestamp'] - summary['start_timestamp']
#                 summary['start_datetime'] = pd.to_datetime(summary['start_timestamp'], unit='s')
#                 summary['ts_length'] = len(ts_valid)
#             else:
#                 summary.update({'start_timestamp': None, 'end_timestamp': None, 
#                                'duration_seconds': None, 'start_datetime': None, 'ts_length': 0})
#         else:
#             summary.update({'start_timestamp': None, 'end_timestamp': None,
#                            'duration_seconds': None, 'start_datetime': None, 'ts_length': 0})
        
#         # Heart rate
#         # hr = row.get('heart_rate', [])
#         # if isinstance(hr, list) and len(hr) > 0:
#         #     hr_arr = np.array(hr, dtype=float)
#         #     hr_valid = hr_arr[(hr_arr > 0) & np.isfinite(hr_arr)]
#         #     summary['has_hr'] = True
#         #     summary['hr_mean'] = float(np.mean(hr_valid)) if len(hr_valid) > 0 else np.nan
#         #     summary['hr_max'] = float(np.max(hr_valid)) if len(hr_valid) > 0 else np.nan
#         #     summary['hr_min'] = float(np.min(hr_valid)) if len(hr_valid) > 0 else np.nan
#         #     summary['hr_std'] = float(np.std(hr_valid)) if len(hr_valid) > 1 else np.nan
#         #     summary['hr_valid_frac'] = len(hr_valid) / len(hr_arr) if len(hr_arr) > 0 else 0
#         #     summary['hr_n_points'] = len(hr)
#         # else:
#         #     summary['has_hr'] = False
#         #     summary.update({'hr_mean': np.nan, 'hr_max': np.nan, 'hr_min': np.nan,
#         #                    'hr_std': np.nan, 'hr_valid_frac': 0, 'hr_n_points': 0})
#                 # Heart rate — check multiple possible column names
#         hr = None
#         for hr_col in ['heart_rate', 'tar_heart_rate']:
#             if hr_col in row.index:
#                 hr = row.get(hr_col, [])
#                 if isinstance(hr, list) and len(hr) > 0:
#                     break
        
#         if hr is not None and isinstance(hr, list) and len(hr) > 0:
#             hr_arr = np.array(hr, dtype=float)
#             hr_valid = hr_arr[(hr_arr > 30) & (hr_arr < 230) & np.isfinite(hr_arr)]
#             summary['has_hr'] = len(hr_valid) > 0
#             summary['hr_mean'] = float(np.mean(hr_valid)) if len(hr_valid) > 0 else np.nan
#             summary['hr_max'] = float(np.max(hr_valid)) if len(hr_valid) > 0 else np.nan
#             summary['hr_min'] = float(np.min(hr_valid)) if len(hr_valid) > 0 else np.nan
#             summary['hr_std'] = float(np.std(hr_valid)) if len(hr_valid) > 1 else np.nan
#             summary['hr_valid_frac'] = len(hr_valid) / len(hr_arr) if len(hr_arr) > 0 else 0
#             summary['hr_n_points'] = len(hr)
#         else:
#             summary['has_hr'] = False
#             summary.update({'hr_mean': np.nan, 'hr_max': np.nan, 'hr_min': np.nan,
#                            'hr_std': np.nan, 'hr_valid_frac': 0, 'hr_n_points': 0})

#                 # Speed — check multiple possible column names
#         spd = None
#         for spd_col in ['speed', 'tar_derived_speed']:
#             if spd_col in row.index:
#                 spd = row.get(spd_col, [])
#                 if isinstance(spd, list) and len(spd) > 0:
#                     break
        
#         if spd is not None and isinstance(spd, list) and len(spd) > 0:
#             spd_arr = np.array(spd, dtype=float)
#             spd_valid = spd_arr[np.isfinite(spd_arr) & (spd_arr >= 0)]
            
#             if len(spd_valid) > 0:
#                 # The data appears to be in m/s already
#                 # Typical running: 2-6 m/s (3:00-8:20 min/km)
#                 # If median > 20, likely km/h or wrong units
#                 median_spd = np.median(spd_valid[spd_valid > 0]) if np.any(spd_valid > 0) else 0
                
#                 if median_spd > 50:
#                     # Likely in cm/s or some weird unit
#                     spd_valid = spd_valid / 100.0
#                 elif median_spd > 20:
#                     # Likely km/h
#                     spd_valid = spd_valid / 3.6
#                 # else: already m/s
                
#                 spd_moving = spd_valid[spd_valid > 0.5]
                
#                 summary['has_speed'] = True
#                 summary['speed_mean'] = float(np.mean(spd_valid))
#                 summary['speed_max'] = float(np.max(spd_valid))
#                 summary['speed_mean_moving'] = float(np.mean(spd_moving)) if len(spd_moving) > 0 else np.nan
#                 summary['speed_std'] = float(np.std(spd_valid)) if len(spd_valid) > 1 else np.nan
#                 summary['speed_valid_frac'] = len(spd_valid) / len(spd_arr)
#                 summary['speed_n_points'] = len(spd)
#                 summary['zero_speed_frac'] = float(np.sum(spd_valid < 0.1)) / len(spd_valid) if len(spd_valid) > 0 else 0
                
#                 # Pace: min/km = (1000m / speed_m_s) / 60
#                 if summary['speed_mean_moving'] and summary['speed_mean_moving'] > 0.5:
#                     pace = (1000.0 / summary['speed_mean_moving']) / 60.0
#                     # Sanity check: valid running pace is 2.5-15 min/km
#                     if 2.0 < pace < 20.0:
#                         summary['pace_min_per_km'] = pace
#                     else:
#                         summary['pace_min_per_km'] = np.nan
#                 else:
#                     summary['pace_min_per_km'] = np.nan
#             else:
#                 summary['has_speed'] = False
#                 summary.update({'speed_mean': np.nan, 'speed_max': np.nan, 'speed_mean_moving': np.nan,
#                                'speed_std': np.nan, 'speed_valid_frac': 0, 'speed_n_points': 0,
#                                'zero_speed_frac': 0, 'pace_min_per_km': np.nan})
#         else:
#             summary['has_speed'] = False
#             summary.update({'speed_mean': np.nan, 'speed_max': np.nan, 'speed_mean_moving': np.nan,
#                            'speed_std': np.nan, 'speed_valid_frac': 0, 'speed_n_points': 0,
#                            'zero_speed_frac': 0, 'pace_min_per_km': np.nan})
#         # # Speed — add unit auto-detection
#         # spd = row.get('speed', [])
#         # if isinstance(spd, list) and len(spd) > 0:
#         #     spd_arr = np.array(spd, dtype=float)
#         #     spd_valid = spd_arr[np.isfinite(spd_arr) & (spd_arr >= 0)]
            
#         #     if len(spd_valid) > 0:
#         #         median_spd = np.median(spd_valid[spd_valid > 0]) if np.any(spd_valid > 0) else 0
                
#         #         # Auto-detect units: running speed in m/s is typically 1-7
#         #         if median_spd > 100:
#         #             spd_valid = spd_valid / 1000.0   # mm/s → m/s
#         #         elif median_spd > 15:
#         #             spd_valid = spd_valid / 3.6      # km/h → m/s
                
#         #         spd_moving = spd_valid[spd_valid > 0.5]
                
#         #         summary['has_speed'] = True
#         #         summary['speed_mean'] = float(np.mean(spd_valid))
#         #         summary['speed_max'] = float(np.max(spd_valid))
#         #         summary['speed_mean_moving'] = float(np.mean(spd_moving)) if len(spd_moving) > 0 else np.nan
#         #         summary['speed_std'] = float(np.std(spd_valid)) if len(spd_valid) > 1 else np.nan
#         #         summary['speed_valid_frac'] = len(spd_valid) / len(spd_arr)
#         #         summary['speed_n_points'] = len(spd)
#         #         summary['zero_speed_frac'] = float(np.sum(spd_valid < 0.1)) / len(spd_valid)
                
#         #         if summary['speed_mean_moving'] and summary['speed_mean_moving'] > 0:
#         #             summary['pace_min_per_km'] = (1000.0 / summary['speed_mean_moving']) / 60.0
#         #         else:
#         #             summary['pace_min_per_km'] = np.nan
#         #     else:
#         #         summary['has_speed'] = False
#         #         summary.update({'speed_mean': np.nan, 'speed_max': np.nan, 'speed_mean_moving': np.nan,
#         #                        'speed_std': np.nan, 'speed_valid_frac': 0, 'speed_n_points': 0,
#         #                        'zero_speed_frac': 0, 'pace_min_per_km': np.nan})
#         # else:
#         #     summary['has_speed'] = False
#         #     summary.update({'speed_mean': np.nan, 'speed_max': np.nan, 'speed_mean_moving': np.nan,
#         #                    'speed_std': np.nan, 'speed_valid_frac': 0, 'speed_n_points': 0,
#         #                    'zero_speed_frac': 0, 'pace_min_per_km': np.nan})




#         # # Speed
#         # spd = row.get('speed', [])
#         # if isinstance(spd, list) and len(spd) > 0:
#         #     spd_arr = np.array(spd, dtype=float)
#         #     spd_valid = spd_arr[np.isfinite(spd_arr) & (spd_arr >= 0)]
#         #     spd_moving = spd_valid[spd_valid > 0.5]
            
#         #     summary['has_speed'] = True
#         #     summary['speed_mean'] = float(np.mean(spd_valid)) if len(spd_valid) > 0 else np.nan
#         #     summary['speed_max'] = float(np.max(spd_valid)) if len(spd_valid) > 0 else np.nan
#         #     summary['speed_mean_moving'] = float(np.mean(spd_moving)) if len(spd_moving) > 0 else np.nan
#         #     summary['speed_std'] = float(np.std(spd_valid)) if len(spd_valid) > 1 else np.nan
#         #     summary['speed_valid_frac'] = len(spd_valid) / len(spd_arr) if len(spd_arr) > 0 else 0
#         #     summary['speed_n_points'] = len(spd)
#         #     summary['zero_speed_frac'] = float(np.sum(spd_valid < 0.1)) / len(spd_valid) if len(spd_valid) > 0 else 0
            
#         #     # Pace (min/km) from mean moving speed (m/s)
#         #     if summary['speed_mean_moving'] and summary['speed_mean_moving'] > 0:
#         #         summary['pace_min_per_km'] = (1000.0 / summary['speed_mean_moving']) / 60.0
#         #     else:
#         #         summary['pace_min_per_km'] = np.nan
#         # else:
#         #     summary['has_speed'] = False
#         #     summary.update({'speed_mean': np.nan, 'speed_max': np.nan, 'speed_mean_moving': np.nan,
#         #                    'speed_std': np.nan, 'speed_valid_frac': 0, 'speed_n_points': 0,
#         #                    'zero_speed_frac': 0, 'pace_min_per_km': np.nan})
        
#         # Distance (use the distance array — take last value as cumulative)
#         dist = row.get('distance', [])
#         if isinstance(dist, list) and len(dist) > 0:
#             dist_arr = np.array(dist, dtype=float)
#             dist_valid = dist_arr[np.isfinite(dist_arr)]
#             summary['distance_meters'] = float(np.max(dist_valid)) if len(dist_valid) > 0 else np.nan
#         else:
#             summary['distance_meters'] = np.nan
        

        



#         # Distance — compute from GPS (Haversine) since 'distance' column is residual
#         lat = row.get('latitude', [])
#         lon = row.get('longitude', [])
#         summary['has_gps'] = (isinstance(lat, list) and len(lat) > 0 and 
#                               isinstance(lon, list) and len(lon) > 0)
        
#         if summary['has_gps']:
#             try:
#                 lats = np.array(lat, dtype=float)
#                 lons = np.array(lon, dtype=float)
#                 valid = np.isfinite(lats) & np.isfinite(lons)
#                 if np.sum(valid) > 1:
#                     summary['distance_meters'] = _haversine_cumulative_distance(
#                         lats[valid], lons[valid]
#                     )
#                 else:
#                     summary['distance_meters'] = np.nan
#             except Exception:
#                 summary['distance_meters'] = np.nan
#         else:
#             summary['distance_meters'] = np.nan



#         # # GPS
#         # lat = row.get('latitude', [])
#         # lon = row.get('longitude', [])
#         # summary['has_gps'] = (isinstance(lat, list) and len(lat) > 0 and 
#         #                       isinstance(lon, list) and len(lon) > 0)
        
#         # Altitude
#         alt = row.get('altitude', [])
#         if isinstance(alt, list) and len(alt) > 0:
#             alt_arr = np.array(alt, dtype=float)
#             alt_valid = alt_arr[np.isfinite(alt_arr)]
#             summary['has_altitude'] = True
#             if len(alt_valid) > 1:
#                 alt_diff = np.diff(alt_valid)
#                 summary['elevation_gain'] = float(np.sum(alt_diff[alt_diff > 0]))
#                 summary['elevation_loss'] = float(np.abs(np.sum(alt_diff[alt_diff < 0])))
#                 summary['altitude_mean'] = float(np.mean(alt_valid))
#                 summary['altitude_max'] = float(np.max(alt_valid))
#                 summary['altitude_min'] = float(np.min(alt_valid))
#             else:
#                 summary.update({'elevation_gain': np.nan, 'elevation_loss': np.nan,
#                                'altitude_mean': np.nan, 'altitude_max': np.nan, 'altitude_min': np.nan})
#         else:
#             summary['has_altitude'] = False
#             summary.update({'elevation_gain': np.nan, 'elevation_loss': np.nan,
#                            'altitude_mean': np.nan, 'altitude_max': np.nan, 'altitude_min': np.nan})
        
#         summaries.append(summary)
    
#     df_summary = pd.DataFrame(summaries)
    
#     logger.info(f"Summary computed for {len(df_summary)} workouts")
#     logger.info(f"Unique users: {df_summary['user_id'].nunique()}")
    
#     return df_summary


# # Replace load_fitrec_to_dataframe entirely:

# def load_fitrec_to_dataframe(
#     filepath: Path,
#     sport_filter: Optional[List[str]] = None,
#     max_records: Optional[int] = None
# ) -> pd.DataFrame:
#     """
#     Main entry point: Load and parse FitRec data.
#     """
#     df = load_fitrec_dataframe(filepath, sport_filter, max_records)
    
#     # Parse list columns BEFORE renaming (use original column names)
#     list_columns = [
#         'tar_heart_rate', 'tar_derived_speed',  # actual values
#         'heart_rate', 'derived_speed',           # residuals (parse anyway)
#         'latitude', 'longitude', 'altitude', 'timestamp', 
#         'distance', 'time_elapsed', 'since_begin', 'since_last'
#     ]
    
#     logger.info("Parsing list columns...")
#     for col in tqdm(list_columns, desc="Parsing columns"):
#         if col in df.columns:
#             df[col] = df[col].apply(safe_parse_list)
    
#     # NOW rename to standard names
#     # tar_heart_rate -> heart_rate (overwrite residuals)
#     # tar_derived_speed -> speed
#     if 'tar_heart_rate' in df.columns:
#         df['heart_rate'] = df['tar_heart_rate']
#         logger.info("Using tar_heart_rate as heart_rate")
    
#     if 'tar_derived_speed' in df.columns:
#         df['speed'] = df['tar_derived_speed']
#         logger.info("Using tar_derived_speed as speed")
    
#     # Standardize ID columns
#     if 'userid' in df.columns:
#         df = df.rename(columns={'userid': 'user_id'})
#     if 'id' in df.columns:
#         df = df.rename(columns={'id': 'workout_id'})
    
#     return df



"""
Module 1: Raw Data Loading
FitRec dataset: tar_ columns = actual values, others = model residuals.
"""
import logging
from pathlib import Path
from typing import Optional, List

import numpy as np
import pandas as pd
from tqdm import tqdm
import os
import srtm
elevation_data = srtm.get_data()
logger = logging.getLogger(__name__)


def _haversine_cumulative_distance(lats: np.ndarray, lons: np.ndarray) -> float:
    """Compute cumulative Haversine distance along a GPS track in meters."""
    R = 6_371_000
    lat_rad = np.radians(lats)
    lon_rad = np.radians(lons)
    dlat = np.diff(lat_rad)
    dlon = np.diff(lon_rad)
    a = (np.sin(dlat / 2) ** 2 +
         np.cos(lat_rad[:-1]) * np.cos(lat_rad[1:]) * np.sin(dlon / 2) ** 2)
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return float(np.sum(R * c))


def load_fitrec_to_dataframe(
    filepath: Path,
    sport_filter: Optional[List[str]] = None,
    max_records: Optional[int] = None
) -> pd.DataFrame:
    """
    Load FitRec and map columns to usable names.
    
    CRITICAL: only tar_heart_rate and tar_derived_speed are actual values.
    The columns heart_rate, derived_speed, distance, altitude are MODEL RESIDUALS.
    """
    logger.info(f"Loading data from {filepath}")

    # suffix = filepath.suffix.lower()
    # try:
    #     if suffix == '.parquet':
    #         df = pd.read_parquet(filepath)
    #     else:
    #         try:
    #             df = pd.read_json(filepath, lines=True)
    #         except ValueError:
    #             df = pd.read_json(filepath)
    # except Exception as e:
    #     logger.error(f"Failed to load file: {e}")
    #     return pd.DataFrame()

    fpath = filepath.parent
    data = np.load(os.path.join(fpath, "processed_endomondoHR_proper.npy"),allow_pickle=True)[0]
    df = pd.DataFrame.from_records(data)
    del data
    #df.columns = df.columns.str.lower().str.strip()
    logger.info(f"Loaded {len(df)} records, columns: {list(df.columns)}")

    if max_records:
        df = df.head(max_records)

    # Normalize column names
    df.columns = df.columns.str.lower().str.strip()

    # Sport filter
    if sport_filter and 'sport' in df.columns:
        df['sport'] = df['sport'].astype(str).str.lower().str.strip()
        normalized_filter = [s.lower() for s in sport_filter]
        before = len(df)
        df = df[df['sport'].isin(normalized_filter)].reset_index(drop=True)
        logger.info(f"Sport filter: {before} → {len(df)} records")

    # === MAP ACTUAL DATA COLUMNS ===
    # tar_heart_rate → heart_rate (actual bpm)
    # tar_derived_speed → speed (actual km/h, will convert to m/s)
    # timestamp → timestamp (unix)
    # latitude, longitude → GPS
    # userid → user_id

    result = pd.DataFrame()
    result['workout_id'] = df['id'].astype(str) if 'id' in df.columns else range(len(df))
    result['user_id'] = df['userid'].astype(str) if 'userid' in df.columns else 'unknown'
    result['sport'] = df['sport'] if 'sport' in df.columns else 'unknown'
    result['gender'] = df['gender'].astype(str).str.lower() if 'gender' in df.columns else 'unknown'

    # Actual measured data only
    result['heart_rate'] = df['tar_heart_rate'] if 'tar_heart_rate' in df.columns else None
    result['speed_kmh'] = df['tar_derived_speed'] if 'tar_derived_speed' in df.columns else None
    result['timestamp'] = df['timestamp'] if 'timestamp' in df.columns else None
    result['latitude'] = df['latitude'] if 'latitude' in df.columns else None
    result['longitude'] = df['longitude'] if 'longitude' in df.columns else None

    # Convert speed from km/h to m/s
    logger.info("Converting speed from km/h to m/s...")
    result['speed'] = result['speed_kmh'].apply(
        lambda x: [v / 3.6 for v in x] if isinstance(x, list) and len(x) > 0 else []
    )

    logger.info(f"Result: {len(result)} workouts, {result['user_id'].nunique()} users")

    # Quick sanity check
    sample = result.iloc[0]
    hr = sample['heart_rate']
    spd = sample['speed']
    if isinstance(hr, list) and len(hr) > 0:
        logger.info(f"Sanity check — HR first 5: {hr[:5]}")
    if isinstance(spd, list) and len(spd) > 0:
        logger.info(f"Sanity check — Speed (m/s) first 5: {[f'{v:.2f}' for v in spd[:5]]}")

    return result


def elevation_stats(lats, lons):

    elevs = []

    for lat, lon in zip(lats, lons):
        e = elevation_data.get_elevation(lat, lon)

        if e is None:
            elevs.append(np.nan)
        else:
            elevs.append(float(e))

    elevs = np.array(elevs)

    valid = np.isfinite(elevs)
    if np.sum(valid) < 2:
        return []

    elevs = elevs[valid]

    diff = np.diff(elevs)

    gain = np.sum(diff[diff > 0])
    loss = -np.sum(diff[diff < 0])

    return (
        elevs,
        gain,
        loss,
        float(np.mean(elevs)),
        float(np.max(elevs)),
        float(np.min(elevs)),
    )

def extract_workout_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute summary statistics for each workout.
    Distance computed from GPS. Altitude NOT available (residuals in source).
    """
    logger.info("Computing workout summaries...")
    
    #elevation_data = srtm.get_data()
    summaries = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Computing summaries"):
        s = {
            'workout_id': row['workout_id'],
            'user_id': row['user_id'],
            'sport': row['sport'],
            'gender': row['gender'],
        }

        # === TIMESTAMP ===
        ts = row.get('timestamp', [])
        if isinstance(ts, list) and len(ts) > 1:
            ts_arr = np.array(ts, dtype=float)
            s['start_timestamp'] = float(ts_arr.min())
            s['end_timestamp'] = float(ts_arr.max())
            s['duration_seconds'] = s['end_timestamp'] - s['start_timestamp']
            s['start_datetime'] = pd.to_datetime(s['start_timestamp'], unit='s')
            s['ts_length'] = len(ts_arr)
        else:
            s.update({'start_timestamp': None, 'end_timestamp': None,
                      'duration_seconds': None, 'start_datetime': pd.NaT, 'ts_length': 0})

        # === HEART RATE (from tar_heart_rate — actual bpm) ===
        hr = row.get('heart_rate', [])
        if isinstance(hr, list) and len(hr) > 0:
            hr_arr = np.array(hr, dtype=float)
            hr_valid = hr_arr[(hr_arr > 30) & (hr_arr < 230) & np.isfinite(hr_arr)]
            s['has_hr'] = len(hr_valid) > 0
            if len(hr_valid) > 0:
                s['hr_mean'] = float(np.mean(hr_valid))
                s['hr_max'] = float(np.max(hr_valid))
                s['hr_min'] = float(np.min(hr_valid))
                s['hr_std'] = float(np.std(hr_valid)) if len(hr_valid) > 1 else 0.0
                s['hr_valid_frac'] = len(hr_valid) / len(hr_arr)
            else:
                s.update({'hr_mean': np.nan, 'hr_max': np.nan, 'hr_min': np.nan,
                          'hr_std': np.nan, 'hr_valid_frac': 0.0})
            s['hr_n_points'] = len(hr)
        else:
            s['has_hr'] = False
            s.update({'hr_mean': np.nan, 'hr_max': np.nan, 'hr_min': np.nan,
                      'hr_std': np.nan, 'hr_valid_frac': 0.0, 'hr_n_points': 0})

        # === SPEED (already converted to m/s in loading) ===
        spd = row.get('speed', [])
        if isinstance(spd, list) and len(spd) > 0:
            spd_arr = np.array(spd, dtype=float)
            spd_valid = spd_arr[np.isfinite(spd_arr) & (spd_arr >= 0)]
            spd_moving = spd_valid[spd_valid > 0.3]  # > 0.3 m/s = actually moving

            s['has_speed'] = len(spd_valid) > 0
            if len(spd_valid) > 0:
                s['speed_mean'] = float(np.mean(spd_valid))
                s['speed_max'] = float(np.max(spd_valid))
                s['speed_mean_moving'] = float(np.mean(spd_moving)) if len(spd_moving) > 0 else np.nan
                s['speed_std'] = float(np.std(spd_valid)) if len(spd_valid) > 1 else 0.0
                s['speed_valid_frac'] = len(spd_valid) / len(spd_arr)
                s['zero_speed_frac'] = float(np.sum(spd_valid < 0.1)) / len(spd_valid)
            else:
                s.update({'speed_mean': np.nan, 'speed_max': np.nan, 'speed_mean_moving': np.nan,
                          'speed_std': np.nan, 'speed_valid_frac': 0.0, 'zero_speed_frac': 0.0})
            s['speed_n_points'] = len(spd)

            # Pace (min/km)
            smm = s.get('speed_mean_moving', np.nan)
            if smm and not np.isnan(smm) and smm > 0.5:
                s['pace_min_per_km'] = (1000.0 / smm) / 60.0
            else:
                s['pace_min_per_km'] = np.nan
        else:
            s['has_speed'] = False
            s.update({'speed_mean': np.nan, 'speed_max': np.nan, 'speed_mean_moving': np.nan,
                      'speed_std': np.nan, 'speed_valid_frac': 0.0, 'speed_n_points': 0,
                      'zero_speed_frac': 0.0, 'pace_min_per_km': np.nan})

        # === DISTANCE (computed from GPS — source 'distance' column is residuals) ===
        lat = row.get('latitude', [])
        lon = row.get('longitude', [])
        s['has_gps'] = (isinstance(lat, list) and len(lat) > 1 and
                        isinstance(lon, list) and len(lon) > 1)
        elevs = None

        if s['has_gps']:
            try:
                lats = np.array(lat, dtype=float)
                lons = np.array(lon, dtype=float)
                valid = np.isfinite(lats) & np.isfinite(lons)
                if np.sum(valid) > 1:
                    s['distance_meters'] = _haversine_cumulative_distance(lats[valid], lons[valid])
                    elevs = elevation_stats(lats[valid], lons[valid])
                else:
                    s['distance_meters'] = np.nan
                    elevs = []
            except Exception:
                s['distance_meters'] = np.nan
        else:
            s['distance_meters'] = np.nan

        # Altitude NOT available (source column is model residuals)
        s["has_altitude"] = isinstance(elevs, tuple)  

        if s["has_altitude"]:
            print('true')
            _, gain, loss, mean_alt, max_alt, min_alt = elevs
            s.update({
                    "elevation_gain": gain,
                    "elevation_loss": loss,
                    "altitude_mean": mean_alt,
                    "altitude_max": max_alt,
                    "altitude_min": min_alt
                })
        else:
            s.update({
                "elevation_gain": np.nan,
                "elevation_loss": np.nan,
                "altitude_mean": np.nan,
                "altitude_max": np.nan,
                "altitude_min": np.nan
            })

        summaries.append(s)

    df_summary = pd.DataFrame(summaries)

    # Log sanity check
    logger.info(f"Summary computed for {len(df_summary)} workouts")
    logger.info(f"Unique users: {df_summary['user_id'].nunique()}")
    for col in ['hr_mean', 'speed_mean_moving', 'pace_min_per_km', 'distance_meters', 'duration_seconds']:
        if col in df_summary.columns:
            vals = df_summary[col].dropna()
            if len(vals) > 0:
                logger.info(f"  {col}: mean={vals.mean():.2f}, median={vals.median():.2f}, "
                           f"non-null={len(vals)}/{len(df_summary)}")

    return df_summary