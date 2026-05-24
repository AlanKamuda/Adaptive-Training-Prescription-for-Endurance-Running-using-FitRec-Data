"""
src/rl_environment.py
Gym-compatible training simulation environment.
Simulates one runner's training over an episode (default 90 days).
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from pathlib import Path
import logging

from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).parent.parent
print(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from src.banister_model import compute_fitness_fatigue
from src.rl_reward import compute_step_reward, compute_terminal_reward

logger = logging.getLogger(__name__)

VO2MAX_MODE = False  # set True to enable VO₂max-enhanced pipeline


# ── Action space ──────────────────────────────────────────────
ACTION_NAMES = ['rest', 'easy', 'long_run', 'tempo', 'threshold', 'interval']
N_ACTIONS = len(ACTION_NAMES)


class TrainingEnv(gym.Env):
    """
    Observation (7 dims, all normalized 0–1):
        0: CTL / max_ctl
        1: ATL / max_atl
        2: TSB (shifted & scaled to 0–1)
        3: last_zone / 5
        4: week_trimp / max_weekly
        5: days_since_workout / 7 (clipped)
        6: day_in_episode / episode_length

    Action (Discrete 6):
        0=rest, 1=easy, 2=long_run, 3=tempo, 4=threshold, 5=interval

    Each step = 1 day. Episode = episode_length days (default 90).
    """

    metadata = {'render_modes': []}
    def __init__(self, user_profiles, user_params, user_workouts,
                 episode_length=90, render_mode=None,
                 use_vo2max=False, vo2max_params=None):
        super().__init__()
        self.use_vo2max = use_vo2max
        self.vo2max_params = vo2max_params
        self.episode_length = episode_length
        self.action_space = spaces.Discrete(N_ACTIONS)

        obs_dim = 9 if use_vo2max else 8
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )

        self._build_user_data(user_profiles, user_params, user_workouts)
        self.current_user = None
        self.state_dict = None
        self.day = 0

    # def __init__(self, user_profiles, user_params, user_workouts,
    #              episode_length=90, render_mode=None):
    #     """
    #     user_profiles: DataFrame with user_id, avg_hr_mean, etc.
    #     user_params: DataFrame with user_id, tau1, tau2.
    #     user_workouts: DataFrame with zone-level TRIMP stats per user.
    #     """
    #     super().__init__()
    #
    #     self.episode_length = episode_length
    #     self.action_space = spaces.Discrete(N_ACTIONS)
    #     self.observation_space = spaces.Box(
    #         low=0.0, high=1.0, shape=(8,), dtype=np.float32
    #     )
    #
    #     # precompute per-user zone TRIMP distributions
    #     self._build_user_data(user_profiles, user_params, user_workouts)
    #
    #     self.current_user = None
    #     self.state_dict = None
    #     self.day = 0

    def _build_user_data(self, profiles, params, workouts):
        """Precompute everything we need per user."""
        self.users = {}
        user_ids = profiles['user_id'].unique()

        for uid in user_ids:
            up = profiles[profiles['user_id'] == uid].iloc[0]
            par = params[params['user_id'] == uid]

            if len(par) == 0:
                tau1, tau2 = 42.0, 7.0
            else:
                tau1 = par.iloc[0]['tau1']
                tau2 = par.iloc[0]['tau2']

            # zone TRIMP distributions from this user's actual workouts
            uw = workouts[workouts['user_id'] == uid]
            zone_trimp = {}
            for zone in ACTION_NAMES[1:]:  # skip 'rest'
                zw = uw[uw['zone'] == zone]['trimp_banister']
                if len(zw) >= 3:
                    zone_trimp[zone] = {
                        'mean': zw.mean(),
                        'std': max(zw.std(), 1.0)
                        #zw.std().clip(lower=1.0)
                    }
                else:
                    # fallback: scale from user average
                    avg = uw['trimp_banister'].mean() if len(uw) > 0 else 60.0
                    scale = {'easy': 0.5, 'long_run': 1.2,
                             'tempo': 0.9, 'threshold': 1.1, 'interval': 1.0}
                    zone_trimp[zone] = {
                        'mean': avg * scale[zone],
                        'std': avg * 0.2
                    }

            # normalisation anchors
            avg_weekly = uw['trimp_banister'].sum() / max(
                (uw['date'].max() - uw['date'].min()).days / 7, 1
            ) if len(uw) > 0 and 'date' in uw.columns else 300.0
             # zone TRIMP — use elevation-adjusted if available
            trimp_col = ('trimp_elevation_adjusted' 
                        if 'trimp_elevation_adjusted' in uw.columns 
                        else 'trimp_banister')
            
            for zone in ACTION_NAMES[1:]:
                zw = uw[uw['zone'] == zone][trimp_col]
                if len(zw) >= 3:
                    zone_trimp[zone] = {
                        'mean': zw.mean(),
                        'std': max(zw.std(), 1.0)
                    }
                else:
                    avg = uw[trimp_col].mean() if len(uw) > 0 else 60.0
                    scale = {'easy': 0.5, 'long_run': 1.2,
                             'tempo': 0.9, 'threshold': 1.1, 'interval': 1.0}
                    zone_trimp[zone] = {
                        'mean': avg * scale[zone],
                        'std': avg * 0.2
                    }

            # elevation stats
            if 'elevation_per_km' in uw.columns:
                avg_elev = uw['elevation_per_km'].mean()
            else:
                avg_elev = 0.0

            vo2_k1, vo2_k2, vo2_p0, vo2_max = 0.01, 0.01, 50.0, 70.0
            if self.vo2max_params is not None:
                vp = self.vo2max_params[
                    self.vo2max_params['user_id'] == uid
                    ]
                if len(vp) > 0:
                    vo2_k1 = vp.iloc[0]['k1']
                    vo2_k2 = vp.iloc[0]['k2']
                    vo2_p0 = vp.iloc[0]['p0']
                    vo2_max = vo2_p0 * 1.5  # normalisation anchor

            self.users[uid] = {
                'tau1': tau1,
                'tau2': tau2,
                'zone_trimp': zone_trimp,
                'avg_weekly': max(avg_weekly, 50.0),
                'max_ctl': max(avg_weekly * 1.5, 100.0),
                'max_atl': max(avg_weekly * 0.5, 50.0),
                'avg_elev_per_km': avg_elev,
                # VO₂max Banister params
                'vo2_k1': vo2_k1,
                'vo2_k2': vo2_k2,
                'vo2_p0': vo2_p0,
                'vo2_max': max(vo2_max, 40.0),
            }



            # in the user dict, add:
            # self.users[uid] = {
            #     'tau1': tau1,
            #     'tau2': tau2,
            #     'zone_trimp': zone_trimp,
            #     'avg_weekly': max(avg_weekly, 50.0),
            #     'max_ctl': max(avg_weekly * 1.5, 100.0),
            #     'max_atl': max(avg_weekly * 0.5, 50.0),
            #     'avg_elev_per_km': avg_elev,
            # }
            # self.users[uid] = {
            #     'tau1': tau1,
            #     'tau2': tau2,
            #     'zone_trimp': zone_trimp,
            #     'avg_weekly': max(avg_weekly, 50.0),
            #     'max_ctl': max(avg_weekly * 1.5, 100.0),
            #     'max_atl': max(avg_weekly * 0.5, 50.0),
            # }

        self.user_ids = list(self.users.keys())
        logger.info(f"Env built for {len(self.user_ids)} users")

    def _sample_trimp(self, zone_name):
        """Sample a TRIMP value for the given zone from user distribution."""
        if zone_name == 'rest':
            return 0.0
        zt = self.current_user['zone_trimp'][zone_name]
        trimp = np.random.normal(zt['mean'], zt['std'])
        return max(trimp, 0.0)


    def _predict_vo2max(self):
        """Predict VO₂max from current CTL/ATL using VO₂max-fitted Banister."""
        u = self.current_user
        s = self.state_dict
        pred = u['vo2_p0'] + u['vo2_k1'] * s['CTL'] - u['vo2_k2'] * s['ATL']
        return np.clip(pred, 20.0, 90.0)
    # def _get_obs(self):
    #     """Convert state_dict → normalised numpy array."""
    #     s = self.state_dict
    #     u = self.current_user
    #     obs = np.array([
    #         np.clip(s['CTL'] / u['max_ctl'], 0, 1),
    #         np.clip(s['ATL'] / u['max_atl'], 0, 1),
    #         np.clip((s['TSB'] + 50) / 100, 0, 1),     # shift: -50→0, +50→1
    #         s['last_zone'] / 5.0,
    #         np.clip(s['week_trimp'] / u['avg_weekly'], 0, 2) / 2.0,
    #         np.clip(s['days_since'] / 7.0, 0, 1),
    #         self.day / self.episode_length,
    #     ], dtype=np.float32)
    #     return obs

    # def _get_obs(self):
    #         s = self.state_dict
    #         u = self.current_user
    #         obs = np.array([
    #             np.clip(s['CTL'] / u['max_ctl'], 0, 1),
    #             np.clip(s['ATL'] / u['max_atl'], 0, 1),
    #             np.clip((s['TSB'] + 50) / 100, 0, 1),
    #             s['last_zone'] / 5.0,
    #             np.clip(s['week_trimp'] / u['avg_weekly'], 0, 2) / 2.0,
    #             np.clip(s['days_since'] / 7.0, 0, 1),
    #             self.day / self.episode_length,
    #             np.clip(u['avg_elev_per_km'] / 50.0, 0, 1),  # NEW: elevation context
    #         ], dtype=np.float32)
    #         return obs

    def _get_obs(self):
        s = self.state_dict
        u = self.current_user
        obs = [
            np.clip(s['CTL'] / u['max_ctl'], 0, 1),
            np.clip(s['ATL'] / u['max_atl'], 0, 1),
            np.clip((s['TSB'] + 50) / 100, 0, 1),
            s['last_zone'] / 5.0,
            np.clip(s['week_trimp'] / u['avg_weekly'], 0, 2) / 2.0,
            np.clip(s['days_since'] / 7.0, 0, 1),
            self.day / self.episode_length,
            np.clip(u['avg_elev_per_km'] / 50.0, 0, 1),
        ]
        if self.use_vo2max:
            pred_vo2 = self._predict_vo2max()
            obs.append(np.clip(pred_vo2 / u['vo2_max'], 0, 1))
        return np.array(obs, dtype=np.float32)

    def reset(self, seed=None, options=None):
        """Reset to a random user with initial state."""
        super().reset(seed=seed)

        # pick random user (or specified)
        if options and 'user_id' in options:
            uid = options['user_id']
        else:
            uid = self.np_random.choice(self.user_ids)

        self.current_user = self.users[uid]
        self.current_uid = uid
        self.day = 0

        # start with some base fitness (not from zero)
        #init_ctl = self.np_random.uniform(10, self.current_user['max_ctl'] * 0.5)
        init_ctl = self.np_random.uniform(20, 80)

        self.state_dict = {
            'CTL': init_ctl,
            'ATL': init_ctl * self.np_random.uniform(0.8, 1.2),
            'TSB': 0.0,
            'last_zone': 0,
            'week_trimp': 0.0,
            'prev_week_trimp': self.current_user['avg_weekly'] *
                               self.np_random.uniform(0.5, 1.0),
            'days_since': self.np_random.integers(1, 4),
            'recent_zones': [0] * 7,
            'week_day': 0,
        }
        self.state_dict['TSB'] = self.state_dict['CTL'] - self.state_dict['ATL']
        self.initial_ctl = self.state_dict['CTL']

        # VO₂max tracking
        if self.use_vo2max:
            self.initial_vo2max = self._predict_vo2max()
            self.state_dict['predicted_vo2max'] = self.initial_vo2max
        else:
            self.initial_vo2max = None

        return self._get_obs(), {}

    def step(self, action):
        """
        Execute one day of training.
        action: int 0–5
        """
        assert self.action_space.contains(action)

        tau1 = self.current_user['tau1']
        tau2 = self.current_user['tau2']
        d1 = np.exp(-1.0 / tau1)
        d2 = np.exp(-1.0 / tau2)

        # old state for reward
        old_state = self.state_dict.copy()
        old_state['recent_zones'] = list(self.state_dict['recent_zones'])

        # get TRIMP for chosen action
        zone_name = ACTION_NAMES[action]
        trimp = self._sample_trimp(zone_name)

        # update CTL / ATL / TSB
        # new_ctl = old_state['CTL'] * d1 + trimp
        # new_atl = old_state['ATL'] * d2 + trimp
        new_ctl = old_state['CTL'] + (trimp - old_state['CTL']) / tau1
        new_atl = old_state['ATL'] + (trimp - old_state['ATL']) / tau2
        new_tsb = new_ctl - new_atl

        # update weekly tracking
        new_week_day = (old_state['week_day'] + 1) % 7
        if new_week_day == 0:
            # new week started
            new_prev_week = old_state['week_trimp']
            new_week_trimp = trimp
        else:
            new_prev_week = old_state['prev_week_trimp']
            new_week_trimp = old_state['week_trimp'] + trimp

        # update recent zones
        recent = list(old_state['recent_zones'])
        recent.append(action)
        recent = recent[-7:]

        # days since workout
        days_since = 0 if action > 0 else old_state['days_since'] + 1

        # new state
        self.state_dict = {
            'CTL': new_ctl,
            'ATL': new_atl,
            'TSB': new_tsb,
            'last_zone': action,
            'week_trimp': new_week_trimp,
            'prev_week_trimp': new_prev_week,
            'days_since': days_since,
            'recent_zones': recent,
            'week_day': new_week_day,
        }

        if self.use_vo2max:
            self.state_dict['predicted_vo2max'] = self._predict_vo2max()

        self.day += 1
        terminated = (self.day >= self.episode_length)
        truncated = False

        # reward
        reward, reasons = compute_step_reward(
            old_state, action, self.state_dict
        )
        if terminated:
            term_r, term_reasons = compute_terminal_reward(
                self.state_dict, self.initial_ctl,
                initial_vo2max=self.initial_vo2max,
            )
            reward += term_r
            reasons.update(term_reasons)

        # if terminated:
        #     term_r, term_reasons = compute_terminal_reward(
        #         self.state_dict, self.initial_ctl
        #     )
        #     reward += term_r
        #     reasons.update(term_reasons)

        # info = {
        #     'day': self.day,
        #     'zone': zone_name,
        #     'trimp': trimp,
        #     'CTL': new_ctl,
        #     'ATL': new_atl,
        #     'TSB': new_tsb,
        #     'reward_breakdown': reasons,
        # }
        info = {
            'day': self.day,
            'zone': zone_name,
            'trimp': trimp,
            'CTL': new_ctl,
            'ATL': new_atl,
            'TSB': new_tsb,
            'reward_breakdown': reasons,
        }
        if self.use_vo2max:
            info['predicted_vo2max'] = self.state_dict['predicted_vo2max']

        return self._get_obs(), reward, terminated, truncated, info


# def make_env(processed_dir='data/cleaned', episode_length=90):
#     """Factory: load data and build env."""
#
# def make_env(processed_dir='data/processed', episode_length=90, user_filter=None):
#     """Factory: load data and build env. user_filter = set of user_ids to include."""
#     pdir = Path(processed_dir)
#
#     profiles = pd.read_parquet(pdir / 'user_profiles.parquet')
#     params = pd.read_parquet(pdir / 'banister_params.parquet')
#     workouts = pd.read_parquet(pdir / 'workouts_zoned.parquet')
#     workouts['date'] = pd.to_datetime(workouts['start_datetime']).dt.normalize()
#
#     if user_filter is not None:
#         profiles = profiles[profiles['user_id'].isin(user_filter)]
#         params = params[params['user_id'].isin(user_filter)]
#         workouts = workouts[workouts['user_id'].isin(user_filter)]
#
#     env = TrainingEnv(profiles, params, workouts, episode_length=episode_length)
#     return env

def make_env(processed_dir='data/cleaned', episode_length=90,
             user_filter=None, use_vo2max=False):
    pdir = Path(processed_dir)

    profiles = pd.read_parquet(pdir / 'user_profiles.parquet')
    params = pd.read_parquet(pdir / 'banister_params.parquet')
    workouts = pd.read_parquet(pdir / 'workouts_zoned.parquet')
    workouts['date'] = pd.to_datetime(
        workouts['start_datetime']
    ).dt.normalize()

    # VO₂max params (optional)
    vo2max_params = None
    if use_vo2max:
        vo2_path = pdir / 'banister_params_vo2max.parquet'
        if vo2_path.exists():
            vo2max_params = pd.read_parquet(vo2_path)
            logger.info(f"Loaded VO₂max params for "
                       f"{len(vo2max_params)} users")
        else:
            logger.warning("banister_params_vo2max.parquet not found. "
                          "Run banister_vo2max_fit.py first.")
            use_vo2max = False

    if user_filter is not None:
        profiles = profiles[profiles['user_id'].isin(user_filter)]
        params = params[params['user_id'].isin(user_filter)]
        workouts = workouts[workouts['user_id'].isin(user_filter)]
        if vo2max_params is not None:
            vo2max_params = vo2max_params[
                vo2max_params['user_id'].isin(user_filter)
            ]

    env = TrainingEnv(profiles, params, workouts,
                      episode_length=episode_length,
                      use_vo2max=use_vo2max,
                      vo2max_params=vo2max_params)
    return env


# ── Quick smoke test ──────────────────────────────────────────
if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(name)s | %(levelname)s | %(message)s',
    )

    env = make_env()

    # run 3 random episodes
    for ep in range(3):
        obs, info = env.reset()
        total_reward = 0
        for step in range(env.episode_length):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            if terminated:
                break

        logger.info(
            f"Episode {ep+1}: user={env.current_uid}, "
            f"reward={total_reward:.1f}, "
            f"final_CTL={info['CTL']:.1f}, "
            f"final_TSB={info['TSB']:.1f}"
        )