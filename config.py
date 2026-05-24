"""
Configuration file for the Endurance Training Analysis Project.
All thresholds, paths, and hyperparameters are centralized here.
"""
from pathlib import Path
from dataclasses import dataclass, field
from typing import List


@dataclass
class PathConfig:
    """File and directory paths."""
    project_root: Path = Path(__file__).parent
    raw_data_dir: Path = project_root / "data" / "raw"
    processed_data_dir: Path = project_root / "data" / "processed"
    cleaned_data_dir: Path = project_root / "data" / "cleaned"
    
    raw_fitrec_file: Path = raw_data_dir / "endomondoHR_proper.json"
    
    # Output files
    workouts_parquet: Path = processed_data_dir / "workouts.parquet"
    workouts_clean_parquet: Path = cleaned_data_dir / "workouts_clean.parquet"
    user_profiles_parquet: Path = cleaned_data_dir / "user_profiles.parquet"
    workout_timeseries_dir: Path = cleaned_data_dir / "timeseries"
    
    def create_dirs(self):
        """Create all necessary directories."""
        for d in [self.raw_data_dir, self.processed_data_dir, 
                  self.cleaned_data_dir, self.workout_timeseries_dir]:
            d.mkdir(parents=True, exist_ok=True)


@dataclass
class SportFilterConfig:
    """Sport-related filtering parameters."""
    target_sports: List[str] = field(default_factory=lambda: [
        "run", "running", "trail running", "road running",
        "Run", "Running"
    ])
    # We normalize to lowercase, so effectively: run, running, trail running, road running


@dataclass
class PhysiologicalLimits:
    """
    Physiological plausibility bounds for data cleaning.
    Based on exercise physiology literature.
    """
    # Heart rate bounds (bpm)
    hr_min: int = 30          # Extreme bradycardia threshold
    hr_max: int = 230         # Theoretical max (~220 - age for young athletes)
    hr_rest_min: int = 30
    hr_rest_max: int = 100
    hr_exercise_min: int = 60  # Below this during exercise is suspicious
    hr_exercise_max: int = 220
    
    # Speed bounds for running (m/s)
    speed_min: float = 0.0     # Standstill is OK (breaks, stops)
    speed_max: float = 8.0     # ~2:05/km — world-class sprint in distance running
    speed_running_min: float = 1.0   # ~16:40/km — very slow jog/walk boundary
    speed_running_max: float = 7.0   # ~2:23/km — elite pace
    
    # Pace bounds (min/km) for aggregate validation
    pace_min: float = 2.5     # ~2:30/km — world record territory
    pace_max: float = 15.0    # 15:00/km — walking speed
    
    # Distance bounds (meters)
    distance_min: float = 500.0       # Minimum meaningful run: 500m
    distance_max: float = 100_000.0   # 100km ultramarathon
    
    # Duration bounds (seconds)
    duration_min: float = 120.0       # 2 minutes
    duration_max: float = 86_400.0    # 24 hours
    
    # Altitude bounds (meters above sea level)
    altitude_min: float = -500.0      # Dead Sea level
    altitude_max: float = 6000.0      # Extreme high altitude
    
    # GPS coordinate bounds
    latitude_min: float = -90.0
    latitude_max: float = 90.0
    longitude_min: float = -180.0
    longitude_max: float = 180.0
    
    # Maximum GPS jump between consecutive points (meters)
    # At 7 m/s over 5s interval = 35m, allow generous margin
    max_gps_jump_meters: float = 500.0
    
    # Maximum HR jump between consecutive readings (bpm)
    max_hr_jump: int = 40


@dataclass
class WorkoutQualityConfig:
    """Thresholds for workout quality assessment."""
    # Minimum number of data points in a workout time series
    min_datapoints: int = 10
    
    # Maximum fraction of missing/interpolated values allowed
    max_missing_fraction: float = 0.3
    
    # Minimum fraction of valid HR readings
    min_hr_coverage: float = 0.5
    
    # Minimum fraction of valid speed readings
    min_speed_coverage: float = 0.5
    
    # Maximum fraction of zero-speed points (indicates GPS freeze)
    max_zero_speed_fraction: float = 0.5
    
    # Minimum workout duration for inclusion (seconds)
    min_duration_seconds: float = 300.0  # 5 minutes
    
    # Maximum workout duration for inclusion (seconds)
    max_duration_seconds: float = 43200.0  # 12 hours


# @dataclass
# class UserFilterConfig:
#     """
#     Criteria for selecting 'regular advanced amateur' runners.
#     These users form the reference group for the study.
#     """
#     # Minimum total number of running workouts
#     min_total_workouts: int = 50
    
#     # Minimum number of weeks with at least one workout
#     min_active_weeks: int = 20
    
#     # Minimum span of training history (days)
#     min_history_days: int = 120  # ~4 months
    
#     # Maximum gap between consecutive workouts (days)
#     # Users with gaps longer than this are considered irregular
#     max_gap_days: int = 28  # 4 weeks
    
#     # Minimum average workouts per week (over active period)
#     min_avg_workouts_per_week: float = 2.0
    
#     # Regularity: fraction of weeks (within active span) that have workouts
#     min_week_coverage: float = 0.4  # At least 40% of weeks have workouts
    
#     # Performance indicators for "advanced amateur"
#     # Average pace should be reasonable (min/km)
#     max_avg_pace: float = 8.0   # Slower than 8:00/km is beginner territory
#     min_avg_pace: float = 3.0   # Faster than 3:00/km is elite/suspicious
    
#     # Minimum average distance per workout (meters)
#     min_avg_distance: float = 3000.0  # 3km
    
#     # Minimum total distance (km)
#     min_total_distance_km: float = 500.0
@dataclass
class UserFilterConfig:
    """Relaxed criteria based on actual data distribution."""
    min_total_workouts: int = 30
    min_active_weeks: int = 10
    min_history_days: int = 90
    max_gap_days: int = 90           # runners take breaks
    min_avg_workouts_per_week: float = 0.5
    min_week_coverage: float = 0.15
    max_avg_pace: float = 10.0       # 10:00/km
    min_avg_pace: float = 3.0        # 3:00/km
    min_avg_distance: float = 1500.0
    min_total_distance_km: float = 100.0
    
# class UserFilterConfig:
#     min_total_workouts: int = 30          # was 50
#     min_active_weeks: int = 12            # was 20
#     min_history_days: int = 90            # was 120
#     max_gap_days: int = 42                # was 28 (6 weeks)
#     min_avg_workouts_per_week: float = 1.5  # was 2.0
#     min_week_coverage: float = 0.3        # was 0.4
#     max_avg_pace: float = 9.0             # was 8.0
#     min_avg_pace: float = 3.0
#     min_avg_distance: float = 2000.0      # was 3000
#     min_total_distance_km: float = 300.0  # was 500

@dataclass
class Config:
    """Master configuration."""
    paths: PathConfig = field(default_factory=PathConfig)
    sport_filter: SportFilterConfig = field(default_factory=SportFilterConfig)
    physio: PhysiologicalLimits = field(default_factory=PhysiologicalLimits)
    workout_quality: WorkoutQualityConfig = field(default_factory=WorkoutQualityConfig)
    user_filter: UserFilterConfig = field(default_factory=UserFilterConfig)
    
    # Random seed for reproducibility
    random_seed: int = 42
    
    # Number of parallel workers for processing
    n_workers: int = 4
    
    def __post_init__(self):
        self.paths.create_dirs()


# Global config instance
CONFIG = Config()