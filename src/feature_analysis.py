"""
src/feature_analysis.py
Comprehensive feature analysis using ALL workout features.
Elevation-adjusted TRIMP, enhanced profiles, correlation analysis,
feature importance for zone prediction.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from scipy import stats
import logging
from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).parent.parent
print(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# 1. ELEVATION-ADJUSTED TRIMP
# ═══════════════════════════════════════════════════════════════

def compute_elevation_adjusted_trimp(workouts):
    """Add ~10% TRIMP per 100m elevation gain (Minetti gradient cost model)."""
    w = workouts.copy()
    
    elev = w['elevation_gain'].fillna(0)
    dist = w['distance_km'].clip(lower=0.1) * 1000  # to meters
    
    # gradient factor: elevation_gain / distance
    gradient = elev / dist
    # cost multiplier: 1 + 0.1 per 1% average gradient (capped at 2x)
    elev_multiplier = (1 + gradient * 10).clip(upper=2.0)
    
    w['trimp_elevation_adjusted'] = w['trimp_banister'] * elev_multiplier
    w['elevation_per_km'] = (elev / w['distance_km'].clip(lower=0.1)).round(1)
    w['is_hilly'] = w['elevation_per_km'] > 15  # >15m/km = hilly
    
    logger.info(f"  Elevation-adjusted TRIMP: "
                f"mean change = {(elev_multiplier - 1).mean()*100:.1f}%")
    logger.info(f"  Hilly workouts: {w['is_hilly'].sum()} "
                f"({w['is_hilly'].mean()*100:.1f}%)")
    
    return w


# ═══════════════════════════════════════════════════════════════
# 2. ENHANCED FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════

def compute_advanced_features(workouts):
    """Compute features from ALL available columns."""
    w = workouts.copy()
    
    # HR features
    w['hr_range'] = w['hr_max'] - w['hr_min']
    w['hr_cv'] = w['hr_std'] / w['hr_mean'].clip(lower=1)  # coefficient of variation
    w['hr_reserve_pct'] = ((w['hr_mean'] - w['estimated_hr_rest']) / 
                           (w['estimated_hr_max'] - w['estimated_hr_rest']).clip(lower=1))
    
    # Speed features
    w['speed_cv'] = w['speed_std'] / w['speed_mean'].clip(lower=0.01)
    w['speed_efficiency'] = w['speed_mean_moving'] / w['speed_mean'].clip(lower=0.01)
    w['max_speed_ratio'] = w['speed_max'] / w['speed_mean_moving'].clip(lower=0.01)
    
    # Elevation features
    w['net_elevation'] = w['elevation_gain'].fillna(0) - w['elevation_loss'].fillna(0)
    w['altitude_range'] = w['altitude_max'].fillna(0) - w['altitude_min'].fillna(0)
    w['elevation_per_km'] = (w['elevation_gain'].fillna(0) / 
                             w['distance_km'].clip(lower=0.1)).round(1)
    
    # Pace features
    w['pace_from_speed'] = 1000 / (w['speed_mean_moving'].clip(lower=0.1) * 60)
    
    # Effort composite scores
    w['cardiac_drift'] = w['hr_std'] / w['duration_min'].clip(lower=1)
    w['training_impulse_rate'] = w['trimp_banister'] / w['duration_min'].clip(lower=1)
    
    # Data quality
    w['data_quality_score'] = (
        w['hr_valid_frac'].fillna(0) * 0.4 +
        w['speed_valid_frac'].fillna(0) * 0.3 +
        w['has_altitude'].astype(float) * 0.15 +
        w['has_gps'].astype(float) * 0.15
    )
    
    n_new = 12
    logger.info(f"  Added {n_new} advanced features")
    
    return w


# ═══════════════════════════════════════════════════════════════
# 3. ENHANCED ZONE CLASSIFICATION
# ═══════════════════════════════════════════════════════════════

def classify_zones_enhanced(workouts):
    """Enhanced zone classification using HR, pace, elevation, HR variability."""
    w = workouts.copy()
    
    w['hr_pct'] = w['hr_mean'] / w['estimated_hr_max']
    
    user_med_dist = w.groupby('user_id')['distance_km'].median().rename('user_med_dist')
    w = w.merge(user_med_dist, on='user_id', how='left')
    
    is_hilly = w['elevation_per_km'] > 15
    high_hr_var = w['hr_cv'] > 0.25  # high HR variability → likely intervals
    
    conditions = [
        # INTERVAL: high HR + high HR variability (or very high HR, short)
        ((w['hr_pct'] >= 0.90) & (w['duration_min'] <= 60)) |
        ((w['hr_pct'] >= 0.85) & high_hr_var & (w['duration_min'] <= 45)),
        
        # THRESHOLD: 85-90% HR, steady effort (low HR CV)
        (w['hr_pct'] >= 0.85) & (w['hr_pct'] < 0.90) & (~high_hr_var),
        
        # TEMPO: 80-85% HR, or hilly easy (elevation makes it tempo-equivalent)
        (w['hr_pct'] >= 0.80) & (w['hr_pct'] < 0.85) |
        ((w['hr_pct'] >= 0.75) & (w['hr_pct'] < 0.80) & is_hilly),
        
        # LONG RUN: easy HR, long distance, accounting for elevation
        (w['hr_pct'] < 0.80) & (w['distance_km'] >= 1.5 * w['user_med_dist']),
    ]
    choices = ['interval', 'threshold', 'tempo', 'long_run']
    
    w['zone_enhanced'] = np.select(conditions, choices, default='easy')
    
    w.drop(columns=['user_med_dist'], inplace=True)
    
    # compare with original
    if 'zone' in w.columns:
        agreement = (w['zone'] == w['zone_enhanced']).mean()
        logger.info(f"  Enhanced vs original zone agreement: {agreement:.1%}")
        
        changes = w[w['zone'] != w['zone_enhanced']]
        logger.info(f"  Changed classifications: {len(changes)} ({len(changes)/len(w)*100:.1f}%)")
        
        if len(changes) > 0:
            change_matrix = pd.crosstab(
                changes['zone'], changes['zone_enhanced'],
                margins=False
            )
            logger.info(f"  Main changes:\n{change_matrix.to_string()}")
    
    return w


# ═══════════════════════════════════════════════════════════════
# 4. ENHANCED USER PROFILES
# ═══════════════════════════════════════════════════════════════

def compute_enhanced_profiles(workouts, profiles):
    """Enrich user profiles with all available features."""
    w = workouts.copy()
    p = profiles.copy()
    
    aggs = w.groupby('user_id').agg(
        # HR features
        hr_std_mean=('hr_std', 'mean'),
        hr_range_mean=('hr_range', 'mean'),
        hr_cv_mean=('hr_cv', 'mean'),
        hr_reserve_pct_mean=('hr_reserve_pct', 'mean'),
        
        # Speed features
        speed_max_ever=('speed_max', 'max'),
        speed_cv_mean=('speed_cv', 'mean'),
        speed_efficiency_mean=('speed_efficiency', 'mean'),
        
        # Elevation features
        total_elevation_gain=('elevation_gain', 'sum'),
        avg_elevation_per_km=('elevation_per_km', 'mean'),
        pct_hilly=('is_hilly', 'mean'),
        max_altitude=('altitude_max', 'max'),
        
        # Effort
        avg_trimp_rate=('training_impulse_rate', 'mean'),
        avg_cardiac_drift=('cardiac_drift', 'mean'),
        avg_intensity_factor=('intensity_factor', 'mean'),
        
        # Elevation-adjusted
        avg_trimp_elev=('trimp_elevation_adjusted', 'mean'),
        trimp_elev_ratio=('trimp_elevation_adjusted', lambda x: 
                          x.mean() / w.loc[x.index, 'trimp_banister'].mean()
                          if w.loc[x.index, 'trimp_banister'].mean() > 0 else 1),
        
        # Data quality
        avg_data_quality=('data_quality_score', 'mean'),
        
        # Volume
        avg_distance_km=('distance_km', 'mean'),
        max_distance_km=('distance_km', 'max'),
        avg_duration_min=('duration_min', 'mean'),
        
        # Zones
        n_zones_used=('zone_enhanced', 'nunique'),
    ).reset_index()
    
    p = p.merge(aggs, on='user_id', how='left')
    
    logger.info(f"  Enhanced profiles: {len(p)} users, {len(p.columns)} features")
    
    return p


# ═══════════════════════════════════════════════════════════════
# 5. CORRELATION ANALYSIS
# ═══════════════════════════════════════════════════════════════

def correlation_analysis(workouts, outdir):
    """Correlation matrix of all numeric workout features."""
    
    feature_cols = [
        'hr_mean', 'hr_max', 'hr_min', 'hr_std', 'hr_cv', 'hr_range',
        'hr_reserve_pct', 'intensity_factor',
        'speed_mean_moving', 'speed_max', 'speed_cv', 'speed_efficiency',
        'distance_km', 'duration_min', 'pace_min_per_km',
        'elevation_gain', 'elevation_per_km', 'altitude_range',
        'trimp_banister', 'trimp_edwards', 'trimp_elevation_adjusted',
        'training_impulse_rate', 'cardiac_drift',
        'zero_speed_frac', 'data_quality_score',
    ]
    
    available = [c for c in feature_cols if c in workouts.columns]
    corr = workouts[available].corr()
    
    fig, ax = plt.subplots(figsize=(16, 14))
    im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    
    ax.set_xticks(range(len(available)))
    ax.set_yticks(range(len(available)))
    ax.set_xticklabels(available, rotation=90, fontsize=8)
    ax.set_yticklabels(available, fontsize=8)
    
    fig.colorbar(im, ax=ax, label='Correlation', shrink=0.8)
    ax.set_title('Feature Correlation Matrix (All Workout Features)', fontsize=14)
    
    fig.tight_layout()
    fig.savefig(outdir / 'fig14_feature_correlations.png', dpi=150)
    plt.close(fig)
    logger.info("  ✓ fig14_feature_correlations.png")
    
    # top correlations with TRIMP
    trimp_corr = corr['trimp_banister'].drop('trimp_banister').abs().sort_values(ascending=False)
    logger.info(f"\n  Top correlations with TRIMP:")
    for feat, val in trimp_corr.head(10).items():
        logger.info(f"    {feat:<25s}: {corr['trimp_banister'][feat]:+.3f}")
    
    return corr


# ═══════════════════════════════════════════════════════════════
# 6. FEATURE IMPORTANCE FOR ZONE PREDICTION
# ═══════════════════════════════════════════════════════════════

def zone_feature_importance(workouts, outdir):
    """Train Random Forest to predict zone, extract feature importance."""
    
    feature_cols = [
        'hr_mean', 'hr_max', 'hr_std', 'hr_cv', 'hr_range', 'hr_reserve_pct',
        'intensity_factor',
        'speed_mean_moving', 'speed_max', 'speed_cv', 'speed_efficiency',
        'distance_km', 'duration_min', 'pace_min_per_km',
        'elevation_gain', 'elevation_per_km', 'altitude_range',
        'trimp_banister', 'training_impulse_rate',
        'zero_speed_frac', 'cardiac_drift',
    ]
    
    available = [c for c in feature_cols if c in workouts.columns]
    target = 'zone_enhanced' if 'zone_enhanced' in workouts.columns else 'zone'
    
    df = workouts[available + [target]].dropna()
    
    X = df[available].values
    le = LabelEncoder()
    y = le.fit_transform(df[target])
    
    rf = RandomForestClassifier(n_estimators=100, max_depth=10,
                                random_state=42, n_jobs=-1)
    rf.fit(X, y)
    
    importance = pd.Series(rf.feature_importances_, index=available)
    importance = importance.sort_values(ascending=True)
    
    accuracy = rf.score(X, y)
    logger.info(f"  Zone prediction accuracy (RF): {accuracy:.1%}")
    
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = ['#F44336' if 'elev' in f or 'altitude' in f
              else '#2196F3' if 'hr' in f
              else '#4CAF50' if 'speed' in f or 'pace' in f
              else '#FF9800'
              for f in importance.index]
    
    importance.plot(kind='barh', ax=ax, color=colors, edgecolor='white')
    ax.set_xlabel('Feature Importance')
    ax.set_title(f'Feature Importance for Zone Classification (RF acc={accuracy:.1%})')
    ax.grid(axis='x', alpha=0.3)
    
    # legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#2196F3', label='Heart Rate'),
        Patch(facecolor='#4CAF50', label='Speed/Pace'),
        Patch(facecolor='#F44336', label='Elevation'),
        Patch(facecolor='#FF9800', label='Other'),
    ]
    ax.legend(handles=legend_elements, loc='lower right')
    
    fig.tight_layout()
    fig.savefig(outdir / 'fig15_feature_importance.png', dpi=150)
    plt.close(fig)
    logger.info("  ✓ fig15_feature_importance.png")
    
    return importance


# ═══════════════════════════════════════════════════════════════
# 7. ELEVATION ANALYSIS PLOTS
# ═══════════════════════════════════════════════════════════════

def plot_elevation_analysis(workouts, outdir):
    """Analyze relationship between elevation and training load."""
    w = workouts.copy()
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # elevation gain distribution
    ax = axes[0, 0]
    elev = w['elevation_gain'].dropna()
    ax.hist(elev[elev > 0], bins=50, color='#795548', edgecolor='white', alpha=0.8)
    ax.set_xlabel('Elevation Gain (m)')
    ax.set_ylabel('Count')
    ax.set_title(f'Elevation Gain Distribution (mean={elev.mean():.0f}m)')
    ax.axvline(elev.mean(), color='red', linestyle='--')
    ax.grid(alpha=0.3)
    
    # elevation vs TRIMP
    ax = axes[0, 1]
    mask = w['elevation_gain'].notna() & (w['elevation_gain'] > 0)
    ax.scatter(w.loc[mask, 'elevation_gain'], w.loc[mask, 'trimp_banister'],
               alpha=0.1, s=5, color='#795548')
    ax.set_xlabel('Elevation Gain (m)')
    ax.set_ylabel('TRIMP')
    ax.set_title('Elevation vs Training Load')
    ax.grid(alpha=0.3)
    
    # TRIMP adjustment by hilliness
    ax = axes[1, 0]ń
    if 'is_hilly' in w.columns:
        flat = w[~w['is_hilly']]['trimp_banister']
        hilly = w[w['is_hilly']]['trimp_banister']
        # ax.boxplot([flat, hilly], labels=['Flat (<15m/km)', 'Hilly (>15m/km)'],
        #            patch_artist=True,
        #            boxprops=[dict(facecolor='#81C784'), dict(facecolor='#795548')])
        ax.boxplot(
            [flat, hilly],
            labels=['Flat (<15m/km)', 'Hilly (>15m/km)'],
            patch_artist=True,
            boxprops=dict(facecolor='#81C784')
        )
        ax.set_ylabel('TRIMP')
        ax.set_title(f'TRIMP: Flat vs Hilly '
                     f'(p={stats.mannwhitneyu(flat.dropna(), hilly.dropna())[1]:.4f})')
        ax.grid(axis='y', alpha=0.3)
    
    # elevation per km by zone
    ax = axes[1, 1]
    zone_col = 'zone_enhanced' if 'zone_enhanced' in w.columns else 'zone'
    zones = ['easy', 'long_run', 'tempo', 'threshold', 'interval']
    zone_elev = [w[w[zone_col] == z]['elevation_per_km'].dropna() for z in zones]
    bp = ax.boxplot(zone_elev, labels=zones, patch_artist=True)
    
    from src.eval_summary import ZONE_COLORS
    for patch, zone in zip(bp['boxes'], zones):
        patch.set_facecolor(ZONE_COLORS.get(zone, '#999'))
    
    ax.set_ylabel('Elevation per km (m/km)')
    ax.set_title('Elevation Profile by Training Zone')
    ax.grid(axis='y', alpha=0.3)
    
    fig.suptitle('Elevation Analysis', fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(outdir / 'fig16_elevation_analysis.png', dpi=150)
    plt.close(fig)
    logger.info("  ✓ fig16_elevation_analysis.png")


# ═══════════════════════════════════════════════════════════════
# 8. FEATURE DISTRIBUTION OVERVIEW
# ═══════════════════════════════════════════════════════════════

def plot_feature_overview(workouts, outdir):
    """Distribution of all key features."""
    
    features = {
        'hr_mean': ('Avg Heart Rate (bpm)', '#F44336'),
        'hr_std': ('HR Std Dev', '#E57373'),
        'hr_reserve_pct': ('HR Reserve %', '#EF5350'),
        'speed_mean_moving': ('Avg Speed (m/s)', '#4CAF50'),
        'pace_min_per_km': ('Pace (min/km)', '#66BB6A'),
        'distance_km': ('Distance (km)', '#2196F3'),
        'duration_min': ('Duration (min)', '#42A5F5'),
        'elevation_gain': ('Elevation Gain (m)', '#795548'),
        'trimp_banister': ('TRIMP Banister', '#FF9800'),
        'trimp_elevation_adjusted': ('TRIMP Elev-Adjusted', '#FFA726'),
        'intensity_factor': ('Intensity Factor', '#9C27B0'),
        'cardiac_drift': ('Cardiac Drift', '#AB47BC'),
    }
    
    available = {k: v for k, v in features.items() if k in workouts.columns}
    n = len(available)
    cols = 4
    rows = (n + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(16, rows * 3))
    axes = axes.flatten()
    
    for i, (col, (label, color)) in enumerate(available.items()):
        ax = axes[i]
        data = workouts[col].dropna()
        ax.hist(data, bins=50, color=color, edgecolor='white', alpha=0.8)
        ax.set_title(f'{label}\n(μ={data.mean():.1f}, σ={data.std():.1f})',
                     fontsize=10)
        ax.axvline(data.mean(), color='black', linestyle='--', linewidth=0.8)
        ax.grid(alpha=0.3)
    
    # hide unused
    for j in range(len(available), len(axes)):
        axes[j].set_visible(False)
    
    fig.suptitle('Feature Distributions (All Workout Features)', fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(outdir / 'fig17_feature_distributions.png', dpi=150)
    plt.close(fig)
    logger.info("  ✓ fig17_feature_distributions.png")


# ═══════════════════════════════════════════════════════════════
# 9. FEATURE USAGE SUMMARY TABLE
# ═══════════════════════════════════════════════════════════════

def generate_feature_table(workouts, outdir):
    """Summary table of all features used."""
    
    features = []
    for col in workouts.columns:
        if workouts[col].dtype in ['float64', 'float32', 'int64']:
            data = workouts[col].dropna()
            features.append({
                'Feature': col,
                'Type': str(workouts[col].dtype),
                'Non-null': f"{data.count()}/{len(workouts)}",
                'Mean': f"{data.mean():.2f}",
                'Std': f"{data.std():.2f}",
                'Min': f"{data.min():.2f}",
                'Max': f"{data.max():.2f}",
                'Used In': get_feature_usage(col),
            })
    
    table = pd.DataFrame(features)
    table.to_csv(outdir / 'table9_all_features.csv', index=False)
    logger.info(f"  ✓ table9_all_features.csv ({len(table)} features)")
    return table


def get_feature_usage(col):
    """Map feature to where it's used in the pipeline."""
    usage = {
        'hr_mean': 'TRIMP, Zones, RL state',
        'hr_max': 'HRmax estimation',
        'hr_min': 'HRrest estimation',
        'hr_std': 'Enhanced zones, Feature analysis',
        'hr_cv': 'Enhanced zones (interval detection)',
        'hr_range': 'Feature analysis',
        'hr_reserve_pct': 'Feature analysis, RF importance',
        'speed_mean_moving': 'Performance proxy (Banister)',
        'speed_max': 'Feature analysis',
        'speed_cv': 'Feature analysis',
        'distance_km': 'Zones (long run), User profiles',
        'duration_min': 'Zones, TRIMP',
        'elevation_gain': 'Elevation-adjusted TRIMP, Enhanced zones',
        'elevation_loss': 'Net elevation',
        'elevation_per_km': 'Enhanced zones (hilly detection)',
        'altitude_range': 'Feature analysis',
        'trimp_banister': 'Banister model, RL reward, All evaluations',
        'trimp_edwards': 'Feature analysis, Correlation',
        'trimp_elevation_adjusted': 'Enhanced TRIMP, Feature analysis',
        'intensity_factor': 'Performance proxy selection',
        'pace_min_per_km': 'User profiles',
        'zero_speed_frac': 'Feature analysis',
        'cardiac_drift': 'Feature analysis',
        'training_impulse_rate': 'Feature analysis, RF importance',
        'data_quality_score': 'Data quality assessment',
    }
    return usage.get(col, 'Metadata')


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def run_feature_analysis(processed_dir='data/cleaned'):
    pdir = Path(processed_dir)
    outdir = Path('outputs')
    outdir.mkdir(exist_ok=True)
    
    logger.info("Loading data …")
    workouts = pd.read_parquet(pdir / 'workouts_zoned.parquet')
    profiles = pd.read_parquet(pdir / 'user_profiles.parquet')
    
    logger.info(f"  {len(workouts):,} workouts, {len(workouts.columns)} columns")
    
    # ── 1. Elevation-adjusted TRIMP ──────────────────────────
    logger.info(f"\n Step 1: Elevation-adjusted TRIMP")
    workouts = compute_elevation_adjusted_trimp(workouts)
    
    # ── 2. Advanced features ─────────────────────────────────
    logger.info(f"\n Step 2: Advanced feature engineering")
    workouts = compute_advanced_features(workouts)
    
    # ── 3. Enhanced zone classification ──────────────────────
    logger.info(f"\n Step 3: Enhanced zone classification")
    workouts = classify_zones_enhanced(workouts)
    
    # ── 4. Enhanced user profiles ────────────────────────────
    logger.info(f"\n Step 4: Enhanced user profiles")
    profiles = compute_enhanced_profiles(workouts, profiles)
    
    # ── 5. Plots ─────────────────────────────────────────────
    logger.info(f"\n Step 5: Generating analysis plots")
    
    corr = correlation_analysis(workouts, outdir)
    importance = zone_feature_importance(workouts, outdir)
    plot_elevation_analysis(workouts, outdir)
    plot_feature_overview(workouts, outdir)
    
    # ── 6. Tables ────────────────────────────────────────────
    logger.info(f"\n Step 6: Feature summary table")
    feature_table = generate_feature_table(workouts, outdir)
    
    # ── 7. Save enriched data ────────────────────────────────
    workouts.to_parquet(pdir / 'workouts_enriched.parquet', index=False)
    profiles.to_parquet(pdir / 'user_profiles_enriched.parquet', index=False)
    
    # ── Summary ──────────────────────────────────────────────
    logger.info(f"\n{'='*60}")
    logger.info(f" FEATURE ANALYSIS SUMMARY")
    logger.info(f"{'='*60}")
    logger.info(f"  Total features per workout: {len(workouts.columns)}")
    logger.info(f"  Total features per user profile: {len(profiles.columns)}")
    logger.info(f"  Numeric features analyzed: {len(feature_table)}")
    logger.info(f"  Plots generated: fig14-fig17")
    logger.info(f"  Tables generated: table9")
    
    logger.info(f"\n  Feature categories:")
    logger.info(f"    Heart Rate:  hr_mean, hr_max, hr_min, hr_std, hr_cv, "
                f"hr_range, hr_reserve_pct")
    logger.info(f"    Speed:       speed_mean, speed_max, speed_cv, "
                f"speed_efficiency, pace")
    logger.info(f"    Distance:    distance_km, duration_min")
    logger.info(f"    Elevation:   elevation_gain/loss, elevation_per_km, "
                f"altitude_range, is_hilly")
    logger.info(f"    Load:        trimp_banister, trimp_edwards, "
                f"trimp_elevation_adjusted, IF")
    logger.info(f"    Derived:     cardiac_drift, training_impulse_rate, "
                f"data_quality_score")
    
    logger.info(f"\n  Saved workouts_enriched.parquet")
    logger.info(f"  Saved user_profiles_enriched.parquet")
    
    return workouts, profiles


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(name)s | %(levelname)s | %(message)s',
    )
    run_feature_analysis()