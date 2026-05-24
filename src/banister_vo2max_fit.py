"""
src/banister_vo2max_fit.py
Re-fit Banister model using VO₂max estimates as performance proxy.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import minimize
import logging

logger = logging.getLogger(__name__)


def simulate_banister(daily_trimp, tau1, tau2, k1, k2, p0):
    """Forward-simulate Banister model, return predicted performance."""
    n = len(daily_trimp)
    fitness = np.zeros(n)
    fatigue = np.zeros(n)
    perf = np.zeros(n)

    for t in range(1, n):
        fitness[t] = fitness[t - 1] * np.exp(-1.0 / tau1) + daily_trimp[t]
        fatigue[t] = fatigue[t - 1] * np.exp(-1.0 / tau2) + daily_trimp[t]
        perf[t] = p0 + k1 * fitness[t] - k2 * fatigue[t]

    perf[0] = p0
    return perf, fitness, fatigue


def fit_user_vo2max(user_daily, vo2max_obs, min_obs=8):
    """
    Fit Banister to one user using VO₂max as dependent variable.

    user_daily: Series of daily TRIMP (continuous, zero-padded rest days)
    vo2max_obs: DataFrame with columns ['day_idx', 'vo2max'] —
                day_idx relative to start of daily series
    """
    if len(vo2max_obs) < min_obs:
        return None

    daily_trimp = user_daily.values.astype(float)
    obs_days = vo2max_obs['day_idx'].values
    obs_vals = vo2max_obs['vo2max'].values
    mean_vo2 = obs_vals.mean()

    def objective(params):
        tau1, tau2, k1, k2, p0 = params
        if tau1 <= tau2:
            return 1e10
        pred, _, _ = simulate_banister(daily_trimp, tau1, tau2, k1, k2, p0)
        pred_at_obs = pred[obs_days]
        mse = np.mean((pred_at_obs - obs_vals) ** 2)
        return mse

    best_loss = np.inf
    best_params = None

    # multi-start grid
    for tau1_init in [20, 30, 42, 55, 70]:
        for tau2_init in [3, 5, 7, 10, 15]:
            if tau1_init <= tau2_init:
                continue
            x0 = [tau1_init, tau2_init, 0.01, 0.01, mean_vo2]
            bounds = [
                (15, 80),  # tau1
                (3, 20),  # tau2
                (1e-6, 1.0),  # k1
                (1e-6, 1.0),  # k2
                (mean_vo2 * 0.5, mean_vo2 * 1.5),  # p0
            ]
            try:
                res = minimize(objective, x0, method='L-BFGS-B',
                               bounds=bounds, options={'maxiter': 500})
                if res.fun < best_loss:
                    best_loss = res.fun
                    best_params = res.x
            except Exception:
                continue

    if best_params is None:
        return None

    tau1, tau2, k1, k2, p0 = best_params
    pred, _, _ = simulate_banister(daily_trimp, tau1, tau2, k1, k2, p0)
    pred_at_obs = pred[obs_days]

    ss_res = np.sum((obs_vals - pred_at_obs) ** 2)
    ss_tot = np.sum((obs_vals - mean_vo2) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    return {
        'tau1': tau1, 'tau2': tau2,
        'k1': k1, 'k2': k2, 'p0': p0,
        'r2': r2, 'rmse': np.sqrt(best_loss),
        'n_obs': len(obs_vals),
    }


def run_vo2max_banister_fit(processed_dir='data/cleaned'):
    pdir = Path(processed_dir)

    workouts = pd.read_parquet(pdir / 'workouts_enriched.parquet')

    # need vo2max_estimated and vo2max_reliable
    if 'vo2max_estimated' not in workouts.columns:
        logger.error("Run feature_analysis.py first to compute VO₂max")
        return None

    workouts['date'] = pd.to_datetime(
        workouts['start_datetime']
    ).dt.normalize()

    trimp_col = ('trimp_elevation_adjusted'
                 if 'trimp_elevation_adjusted' in workouts.columns
                 else 'trimp_banister')

    results = []
    users = workouts['user_id'].unique()
    logger.info(f"Fitting VO₂max Banister for {len(users)} users")
    for i, uid in enumerate(users):
        if (i + 1) % 10 == 0:
            logger.info(f"  Fitting user {i + 1}/{len(users)}...")
        uw = workouts[workouts['user_id'] == uid].sort_values('date')

        # build continuous daily TRIMP series
        date_range = pd.date_range(uw['date'].min(), uw['date'].max())
        daily = uw.groupby('date')[trimp_col].sum().reindex(
            date_range, fill_value=0.0
        )

        # VO₂max observations (reliable only)
        vo2_mask = uw['vo2max_reliable'] & uw['vo2max_estimated'].notna()
        vo2_workouts = uw[vo2_mask][['date', 'vo2max_estimated']].copy()

        if len(vo2_workouts) < 8:
            results.append({
                'user_id': uid,
                'tau1': 42.0, 'tau2': 7.0,
                'k1': 0.01, 'k2': 0.01,
                'p0': vo2_workouts['vo2max_estimated'].mean()
                if len(vo2_workouts) > 0 else 50.0,
                'r2': np.nan, 'rmse': np.nan,
                'n_obs': len(vo2_workouts),
                'fitted': False,
            })
            continue

        # day index relative to start
        start_date = daily.index[0]
        vo2_workouts['day_idx'] = (
                vo2_workouts['date'] - start_date
        ).dt.days
        vo2_obs = vo2_workouts[['day_idx', 'vo2max_estimated']].rename(
            columns={'vo2max_estimated': 'vo2max'}
        )

        fit = fit_user_vo2max(daily, vo2_obs)

        if fit is None:
            results.append({
                'user_id': uid,
                'tau1': 42.0, 'tau2': 7.0,
                'k1': 0.01, 'k2': 0.01,
                'p0': vo2_workouts['vo2max_estimated'].mean(),
                'r2': np.nan, 'rmse': np.nan,
                'n_obs': len(vo2_workouts),
                'fitted': False,
            })
        else:
            fit['user_id'] = uid
            fit['fitted'] = True
            results.append(fit)

    params_df = pd.DataFrame(results)
    params_df.to_parquet(pdir / 'banister_params_vo2max.parquet', index=False)

    fitted = params_df[params_df['fitted']]
    logger.info(f"\n  VO₂max Banister Fitting Summary:")
    logger.info(f"    Fitted: {len(fitted)}/{len(params_df)} users")
    logger.info(f"    τ₁: {fitted['tau1'].mean():.1f} ± "
                f"{fitted['tau1'].std():.1f} days")
    logger.info(f"    τ₂: {fitted['tau2'].mean():.1f} ± "
                f"{fitted['tau2'].std():.1f} days")
    logger.info(f"    R²: mean={fitted['r2'].mean():.3f}, "
                f"median={fitted['r2'].median():.3f}")
    logger.info(f"    RMSE: {fitted['rmse'].mean():.2f} ml/kg/min")
    logger.info(f"    Saved banister_params_vo2max.parquet")

    return params_df


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(name)s | %(levelname)s | %(message)s',
    )
    run_vo2max_banister_fit()