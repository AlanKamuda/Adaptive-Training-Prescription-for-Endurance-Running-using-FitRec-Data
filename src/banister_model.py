"""
src/banister_model.py
Banister Impulse-Response Fitness-Fatigue Model.
Fits per-user decay parameters (τ₁, τ₂, k₁, k₂) against a performance proxy.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

# ── Defaults / thresholds ─────────────────────────────────────
DEFAULT_TAU1 = 42.0     # fitness decay (days)
DEFAULT_TAU2 = 7.0      # fatigue decay (days)
MIN_PERF_OBS = 8        # need at least this many hard-effort days to fit
IF_THRESHOLD = 0.75     # intensity_factor cutoff for "hard" workout
MIN_DURATION = 15.0     # minutes
MIN_DISTANCE = 2.0      # km


# ═══════════════════════════════════════════════════════════════
# CORE MODEL
# ═══════════════════════════════════════════════════════════════

def compute_fitness_fatigue(daily_trimp, tau1=DEFAULT_TAU1, tau2=DEFAULT_TAU2):
    """
    Recursive impulse-response (matches your existing daily_training_load formula):
        fitness[t] = fitness[t-1] * exp(-1/τ₁)  +  trimp[t]
        fatigue[t] = fatigue[t-1] * exp(-1/τ₂)  +  trimp[t]
    """
    n = len(daily_trimp)
    fitness = np.zeros(n)
    fatigue = np.zeros(n)
    d1 = np.exp(-1.0 / tau1)
    d2 = np.exp(-1.0 / tau2)

    for t in range(n):
        fp = fitness[t - 1] if t > 0 else 0.0
        gp = fatigue[t - 1] if t > 0 else 0.0
        fitness[t] = fp * d1 + daily_trimp[t]
        fatigue[t] = gp * d2 + daily_trimp[t]

    return fitness, fatigue


def banister_predict(daily_trimp, tau1, tau2, k1, k2, p0):
    """p(t) = p₀ + k₁·fitness(t) − k₂·fatigue(t)"""
    fitness, fatigue = compute_fitness_fatigue(daily_trimp, tau1, tau2)
    return p0 + k1 * fitness - k2 * fatigue, fitness, fatigue


# ═══════════════════════════════════════════════════════════════
# PERFORMANCE PROXY  (speed on hard-effort days)
# ═══════════════════════════════════════════════════════════════

def extract_performance(workouts_df):
    """
    Performance signal = speed_mean_moving (m/s) on hard days.
    Hard day := IF ≥ 0.75,  duration ≥ 15 min,  distance ≥ 2 km.
    One value per user per day (best effort if multiple workouts).
    """
    w = workouts_df.copy()
    w['date'] = pd.to_datetime(w['start_datetime']).dt.normalize()

    # mask = (
    #     w['has_hr'].astype(bool)
    #     & w['has_speed'].astype(bool)
    #     & (w['intensity_factor'] >= IF_THRESHOLD)
    #     & (w['duration_min']     >= MIN_DURATION)
    #     & (w['distance_km']     >= MIN_DISTANCE)
    # )
    # hard = w.loc[mask]

    # REPLACE the fixed mask line:
    mask = (
        w['has_hr'].astype(bool)
        & w['has_speed'].astype(bool)
        & (w['duration_min'] >= MIN_DURATION)
        & (w['distance_km'] >= MIN_DISTANCE)
    )
    eligible = w.loc[mask]

    # per-user top 25% of IF
    user_thresholds = eligible.groupby('user_id')['intensity_factor'].quantile(0.75)
    eligible = eligible.merge(
        user_thresholds.rename('if_threshold'),
        on='user_id', how='left'
    )
    hard = eligible[eligible['intensity_factor'] >= eligible['if_threshold']]

    perf = (
        hard
        .groupby(['user_id', 'date'])['speed_mean_moving']
        .max()
        .reset_index()
        .rename(columns={'speed_mean_moving': 'performance'})
    )

    per_user = perf.groupby('user_id').size()
    logger.info(
        f"Performance proxy: {len(perf)} obs, "
        f"{perf['user_id'].nunique()} users, "
        f"median {per_user.median():.0f} obs/user  "
        f"(min {per_user.min()}, max {per_user.max()})"
    )
    return perf


# ═══════════════════════════════════════════════════════════════
# SINGLE-USER FIT
# ═══════════════════════════════════════════════════════════════

def fit_user(user_daily, user_perf):
    """
    Fit (τ₁, τ₂, k₁, k₂, p₀) for one user via multi-start L-BFGS-B.
    Returns dict of results  or  None if < MIN_PERF_OBS observations.
    """
    ud = user_daily.sort_values('date').reset_index(drop=True)
    trimp = ud['daily_trimp'].values.astype(np.float64)

    # map performance dates → integer indices in the daily array
    ud['_idx'] = np.arange(len(ud))
    merged = user_perf.merge(ud[['date', '_idx']], on='date', how='inner')

    if len(merged) < MIN_PERF_OBS:
        return None

    pidx = merged['_idx'].values
    pval = merged['performance'].values
    pmean = pval.mean()

    def loss(params):
        tau1, tau2, k1, k2, p0 = params
        pred, _, _ = banister_predict(trimp, tau1, tau2, k1, k2, p0)
        return np.mean((pred[pidx] - pval) ** 2)

    bounds = [
        (15, 80),                     # tau1
        (3,  20),                     # tau2
        (1e-6, 1.0),                  # k1
        (1e-6, 1.0),                  # k2
        (pmean * 0.3, pmean * 2.0),   # p0
    ]

    best = None
    # for t1 in [30, 42, 60]:
    #     for t2 in [5, 7, 12]:
    for t1 in [20, 30, 42, 55, 70]:
        for t2 in [3, 5, 7, 10, 15]:
            x0 = [t1, t2, 0.01, 0.03, pmean]
            try:
                res = minimize(loss, x0, method='L-BFGS-B',
                               bounds=bounds, options={'maxiter': 300})
                if best is None or res.fun < best.fun:
                    best = res
            except Exception:
                continue

    if best is None:
        return None

    tau1, tau2, k1, k2, p0 = best.x

    # enforce τ₁ > τ₂  (fitness always slower-decaying)
    if tau1 < tau2:
        tau1, tau2 = tau2, tau1
        k1, k2 = k2, k1

    # R²
    pred, _, _ = banister_predict(trimp, tau1, tau2, k1, k2, p0)
    ss_res = np.sum((pval - pred[pidx]) ** 2)
    ss_tot = np.sum((pval - pmean) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-10 else 0.0

    return dict(
        tau1=round(tau1, 2), tau2=round(tau2, 2),
        k1=k1, k2=k2, p0=round(p0, 4),
        r2=round(r2, 4),
        rmse=round(np.sqrt(best.fun), 4),
        n_perf_obs=len(pidx),
        converged=bool(best.success),
    )


# ═══════════════════════════════════════════════════════════════
# FULL PIPELINE
# ═══════════════════════════════════════════════════════════════

def run_banister_fitting(processed_dir='data/cleaned'):
    """Load data  →  fit every user  →  recompute daily CTL/ATL/TSB  →  save."""
    pdir = Path(processed_dir)

    # ── load ──────────────────────────────────────────────────
    logger.info("Loading data …")
    workouts = pd.read_parquet(pdir / 'workouts_clean.parquet')
    daily    = pd.read_parquet(pdir / 'daily_training_load.parquet')
    daily['date'] = pd.to_datetime(daily['date']).dt.normalize()

    logger.info(f"  Workouts: {len(workouts):,}   "
                f"Daily rows: {len(daily):,}   "
                f"Users: {daily['user_id'].nunique()}")

    # use elevation-adjusted TRIMP if available
    if 'trimp_elevation_adjusted' in workouts.columns:
        logger.info("Using elevation-adjusted TRIMP for Banister fitting")
        
    # ── performance proxy ────────────────────────────────────
    perf = extract_performance(workouts)
    perf.to_parquet(pdir / 'performance_proxy.parquet', index=False)

    # ── fit loop ─────────────────────────────────────────────
    users = sorted(daily['user_id'].unique())
    logger.info(f"Fitting Banister model for {len(users)} users …")

    results      = []
    daily_frames = []

    for i, uid in enumerate(users):
        ud = daily[daily['user_id'] == uid].copy()
        up = perf[perf['user_id'] == uid].copy()

        params = fit_user(ud, up)

        if params is not None:
            tau1, tau2 = params['tau1'], params['tau2']
        else:
            tau1, tau2 = DEFAULT_TAU1, DEFAULT_TAU2
            params = dict(
                tau1=tau1, tau2=tau2,
                k1=np.nan, k2=np.nan, p0=np.nan,
                r2=np.nan, rmse=np.nan,
                n_perf_obs=len(up), converged=False,
            )

        params['user_id'] = uid
        results.append(params)

        # recompute daily CTL / ATL / TSB with fitted (or default) taus
        ud_s   = ud.sort_values('date').reset_index(drop=True)
        trimp  = ud_s['daily_trimp'].values.astype(np.float64)
        fit, fat = compute_fitness_fatigue(trimp, tau1, tau2)
        ud_s['CTL_fitted'] = fit
        ud_s['ATL_fitted'] = fat
        ud_s['TSB_fitted'] = fit - fat
        daily_frames.append(ud_s)

        if (i + 1) % 25 == 0:
            n_ok = sum(1 for r in results if r.get('converged'))
            logger.info(f"  {i+1}/{len(users)} done  ({n_ok} fitted)")

    # ── save ─────────────────────────────────────────────────
    params_df = pd.DataFrame(results)
    params_df.to_parquet(pdir / 'banister_params.parquet', index=False)

    daily_fitted = pd.concat(daily_frames, ignore_index=True)
    daily_fitted.to_parquet(pdir / 'daily_load_fitted.parquet', index=False)

    logger.info(f"Saved banister_params.parquet  ({len(params_df)} users)")
    logger.info(f"Saved daily_load_fitted.parquet ({len(daily_fitted):,} rows)")

    # ── summary ──────────────────────────────────────────────
    valid  = params_df[params_df['converged'] == True]
    failed = params_df[~params_df['converged'].fillna(False).astype(bool)]

    logger.info(f"\n{'=' * 55}")
    logger.info(f" BANISTER FITTING SUMMARY")
    logger.info(f"{'=' * 55}")
    logger.info(f" Total users:         {len(params_df)}")
    logger.info(f" Successfully fitted: {len(valid)}  "
                f"({100 * len(valid) / len(params_df):.1f}%)")
    logger.info(f" Fell back to defaults: {len(failed)}")

    if len(valid) > 0:
        logger.info(f"\n Fitted parameters (n={len(valid)}):")
        logger.info(f"   τ₁ fitness : {valid['tau1'].mean():.1f} "
                    f"± {valid['tau1'].std():.1f}  "
                    f"[{valid['tau1'].min():.1f} – {valid['tau1'].max():.1f}]")
        logger.info(f"   τ₂ fatigue : {valid['tau2'].mean():.1f} "
                    f"± {valid['tau2'].std():.1f}  "
                    f"[{valid['tau2'].min():.1f} – {valid['tau2'].max():.1f}]")
        logger.info(f"   R² mean    : {valid['r2'].mean():.3f}")
        logger.info(f"   R² median  : {valid['r2'].median():.3f}")
        logger.info(f"   R² > 0     : {(valid['r2'] > 0).sum()}")
        logger.info(f"   R² > 0.1   : {(valid['r2'] > 0.1).sum()}")
        logger.info(f"   RMSE mean  : {valid['rmse'].mean():.4f} m/s")

    if len(failed) > 0:
        logger.info(f"\n Failed users — perf-obs distribution:")
        logger.info(f"   {failed['n_perf_obs'].describe().to_string()}")

    return params_df, daily_fitted


# ═══════════════════════════════════════════════════════════════
if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(name)s | %(levelname)s | %(message)s',
    )
    params_df, daily_fitted = run_banister_fitting()