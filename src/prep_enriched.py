"""One-time: patch enriched workouts to be the main data source."""
import pandas as pd
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

def run(processed_dir='data/cleaned'):
    pdir = Path(processed_dir)
    
    w = pd.read_parquet(pdir / 'workouts_enriched.parquet')
    
    # zone_enhanced becomes the main zone
    w['zone'] = w['zone_enhanced']
    
    # save as the new zoned workouts
    w.to_parquet(pdir / 'workouts_zoned.parquet', index=False)
    logger.info(f"Replaced workouts_zoned.parquet with enriched data ({len(w.columns)} cols)")
    
    # recompute daily load with elevation-adjusted TRIMP
    from src.feature_engineering import compute_rolling_training_load
    
    w['start_datetime'] = pd.to_datetime(w['start_datetime'])
    
    # temporarily swap trimp column
    w['trimp_banister_original'] = w['trimp_banister']
    w['trimp_banister'] = w['trimp_elevation_adjusted']
    
    daily_frames = []
    for uid, uw in w.groupby('user_id'):
        daily = compute_rolling_training_load(uw)
        if len(daily) > 0:
            daily_frames.append(daily)
    
    daily = pd.concat(daily_frames, ignore_index=True)
    daily.to_parquet(pdir / 'daily_training_load.parquet', index=False)
    
    # restore original column name but keep both
    w['trimp_banister'] = w['trimp_banister_original']
    w.to_parquet(pdir / 'workouts_zoned.parquet', index=False)
    
    logger.info(f"Recomputed daily load with elevation-adjusted TRIMP ({len(daily):,} rows)")

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO,
        format='%(asctime)s | %(name)s | %(levelname)s | %(message)s')
    run()