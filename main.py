"""
Main entry point for the data processing pipeline.
"""

from src.pipeline import run_pipeline


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Endurance Training Data Processing Pipeline'
    )
    parser.add_argument(
        '--max-records', type=int, default=None,
        help='Maximum number of records to process (for debugging). '
             'Default: process all.'
    )
    parser.add_argument(
        '--debug', action='store_true',
        help='Run in debug mode with limited data (first 5000 records)'
    )
    
    args = parser.parse_args()
    
    max_records = args.max_records
    if args.debug and max_records is None:
        max_records = 5000
        print(f"Debug mode: processing first {max_records} records only")
    
    results = run_pipeline(max_records=max_records)
    
    if results:
        print(f"\nResults summary:")
        print(f"  Workouts: {len(results['workouts'])}")
        print(f"  Users: {len(results['user_profiles'])}")
        print(f"  Daily load records: {len(results['daily_load'])}")