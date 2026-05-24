"""
src/rl_reward.py
Reward function for the training environment.
Separated for easy tuning.
"""

import numpy as np

# ── Tunable weights ───────────────────────────────────────────
REWARD_CONFIG = dict(
    # fitness growth
    ctl_growth_weight=1.0,          # reward per unit CTL gained

    # injury / overreach
    tsb_penalty_threshold=-25.0,    # TSB below this → penalty
    tsb_penalty_weight=0.5,         # penalty per unit below threshold

    # extreme overreach
    tsb_critical_threshold=-40.0,
    tsb_critical_penalty=5.0,       # flat penalty if TSB < critical

    # monotony (doing same thing every day)
    monotony_threshold=2.0,
    monotony_penalty=1.0,

    # weekly volume cap (10% rule)
    weekly_cap_ratio=1.10,
    weekly_cap_penalty=0.5,

    # rest day logic
    rest_bonus=0.1,                 # small reward for resting when fatigued
    rest_penalty=0.05,              # small penalty for resting when fresh

    # hard-easy alternation
    back_to_back_hard_penalty=0.3,

    # terminal (end of episode)
    terminal_ctl_weight=2.0,        # bonus for final CTL
    terminal_tsb_bonus=0.5,         # bonus if finishing fresh (TSB > 0)

    # VO₂max terminal bonus
    terminal_vo2max_weight=1.5,  # bonus for VO₂max improvement
)


def compute_step_reward(state, action, next_state, config=None):
    """
    Compute single-step reward.

    state / next_state are dicts with keys:
        CTL, ATL, TSB, last_zone, week_trimp, prev_week_trimp,
        days_since, recent_zones (list of last 7 zones)

    action: int (0=rest, 1=easy, 2=long_run, 3=tempo, 4=threshold, 5=interval)
    """
    cfg = config or REWARD_CONFIG
    reward = 0.0
    reasons = {}

    # ── 1. CTL growth ────────────────────────────────────────
    delta_ctl = next_state['CTL'] - state['CTL']
    r_ctl = delta_ctl * cfg['ctl_growth_weight']
    reward += r_ctl
    reasons['ctl_growth'] = r_ctl

    # ── 2. TSB penalty (overreach) ───────────────────────────
    tsb = next_state['TSB']
    if tsb < cfg['tsb_penalty_threshold']:
        pen = (cfg['tsb_penalty_threshold'] - tsb) * cfg['tsb_penalty_weight']
        reward -= pen
        reasons['tsb_penalty'] = -pen

    if tsb < cfg['tsb_critical_threshold']:
        reward -= cfg['tsb_critical_penalty']
        reasons['tsb_critical'] = -cfg['tsb_critical_penalty']

    # ── 3. Monotony ──────────────────────────────────────────
    recent = next_state.get('recent_zones', [])
    if len(recent) >= 5:
        last5 = recent[-5:]
        unique = len(set(last5))
        if unique == 1 and last5[0] != 0:  # same non-rest zone 5 days
            reward -= cfg['monotony_penalty']
            reasons['monotony'] = -cfg['monotony_penalty']

    # ── 4. Weekly volume cap ─────────────────────────────────
    wt = next_state.get('week_trimp', 0)
    pwt = next_state.get('prev_week_trimp', 0)
    if pwt > 0 and wt > pwt * cfg['weekly_cap_ratio']:
        over = (wt / pwt - cfg['weekly_cap_ratio'])
        pen = over * cfg['weekly_cap_penalty']
        reward -= pen
        reasons['weekly_cap'] = -pen

    # ── 5. Rest logic ────────────────────────────────────────
    is_rest = (action == 0)
    if is_rest:
        if state['TSB'] < -10:
            reward += cfg['rest_bonus']
            reasons['rest_when_tired'] = cfg['rest_bonus']
        elif state['TSB'] > 10:
            reward -= cfg['rest_penalty']
            reasons['rest_when_fresh'] = -cfg['rest_penalty']

    # ── 6. Back-to-back hard ─────────────────────────────────
    hard_zones = {4, 5}  # threshold, interval
    if action in hard_zones and state.get('last_zone', 0) in hard_zones:
        reward -= cfg['back_to_back_hard_penalty']
        reasons['back_to_back_hard'] = -cfg['back_to_back_hard_penalty']

    # ── 7. Action diversity bonus ────────────────────────────
    recent = next_state.get('recent_zones', [])
    if len(recent) >= 7:
        unique_ratio = len(set(recent[-7:])) / 7.0
        diversity_bonus = unique_ratio * 0.3
        reward += diversity_bonus
        reasons['diversity'] = diversity_bonus
    return reward, reasons


def compute_terminal_reward(state, initial_ctl, config=None, initial_vo2max=None):
    """Bonus at end of episode based on final state."""
    cfg = config or REWARD_CONFIG
    reward = 0.0
    reasons = {}

    # CTL improvement over episode
    ctl_gain = state['CTL'] - initial_ctl
    r = ctl_gain * cfg['terminal_ctl_weight']
    reward += r
    reasons['terminal_ctl'] = r

    # finish fresh
    if state['TSB'] > 0:
        reward += cfg['terminal_tsb_bonus']
        reasons['terminal_fresh'] = cfg['terminal_tsb_bonus']

    # VO₂max improvement (if available)
    if (initial_vo2max is not None and
            'predicted_vo2max' in state):
        vo2_gain = state['predicted_vo2max'] - initial_vo2max
        r_vo2 = vo2_gain * cfg.get('terminal_vo2max_weight', 1.5)
        reward += r_vo2
        reasons['terminal_vo2max'] = r_vo2

    return reward, reasons

#
# """
# Improved reward function (v2)
# Key ideas:
# - balance fitness vs fatigue (efficiency)
# - continuous fatigue penalties (no hard thresholds)
# - remove heuristics (rest_logic)
# - avoid double counting CTL
# """
#
# import numpy as np
#
# # ── Tunable weights ───────────────────────────────────────────
# REWARD_CONFIG_V2 = dict(
#     # fitness
#     ctl_growth_weight=0.3,
#
#     # fatigue (NEW — critical)
#     fatigue_weight=0.015,        # penalty per ATL unit
#
#     # TSB (continuous penalty instead of threshold)
#     tsb_penalty_weight=0.2,
#
#     # extreme fatigue (still keep safety)
#     tsb_critical_threshold=-35.0,
#     tsb_critical_penalty=5.0,
#
#     # efficiency bonus (NEW — key improvement)
#     efficiency_weight=0.5,
#
#     # monotony (continuous)
#     monotony_threshold=2.0,
#     monotony_weight=1.0,
#
#     # weekly load
#     weekly_cap_ratio=1.10,
#     weekly_cap_weight=5.0,
#
#     # structure
#     back_to_back_hard_penalty=0.5,
#
#     # diversity (weaker + safer)
#     diversity_weight=0.15,
#
#     # terminal
#     terminal_tsb_weight=5.0,
#     terminal_vo2max_weight=1.5,
# )
#
#
# def compute_step_reward(state, action, next_state, config=None):
#     cfg = config or REWARD_CONFIG_V2
#     reward = 0.0
#     reasons = {}
#
#     # ── 1. CTL growth (reduced importance) ───────────────────
#     delta_ctl = next_state['CTL'] - state['CTL']
#     r_ctl = delta_ctl * cfg['ctl_growth_weight']
#     reward += r_ctl
#     reasons['ctl_growth'] = r_ctl
#
#     # ── 2. Fatigue cost (NEW — critical) ─────────────────────
#     atl = next_state['ATL']
#     r_fatigue = -atl * cfg['fatigue_weight']
#     reward += r_fatigue
#     reasons['fatigue'] = r_fatigue
#
#     # ── 3. Continuous TSB penalty ────────────────────────────
#     tsb = next_state['TSB']
#     r_tsb = -max(0, -tsb) * cfg['tsb_penalty_weight']
#     reward += r_tsb
#     reasons['tsb_penalty'] = r_tsb
#
#     # critical fatigue safeguard
#     if tsb < cfg['tsb_critical_threshold']:
#         reward -= cfg['tsb_critical_penalty']
#         reasons['tsb_critical'] = -cfg['tsb_critical_penalty']
#
#     # ── 4. Efficiency bonus (NEW — GAME CHANGER) ─────────────
#     # reward high CTL gain with low fatigue
#     efficiency = delta_ctl / (abs(atl) + 1e-6)
#     r_eff = efficiency * cfg['efficiency_weight']
#     reward += r_eff
#     reasons['efficiency'] = r_eff
#
#     # ── 5. Monotony (continuous metric) ──────────────────────
#     recent = next_state.get('recent_zones', [])
#     if len(recent) >= 7:
#         loads = np.array(recent[-7:])
#         if np.std(loads) > 0:
#             monotony = np.mean(loads) / (np.std(loads) + 1e-6)
#             excess = max(0, monotony - cfg['monotony_threshold'])
#             r_mono = -excess * cfg['monotony_weight']
#             reward += r_mono
#             reasons['monotony'] = r_mono
#
#     # ── 6. Weekly load cap (stronger) ────────────────────────
#     wt = next_state.get('week_trimp', 0)
#     pwt = next_state.get('prev_week_trimp', 0)
#     if pwt > 0:
#         limit = pwt * cfg['weekly_cap_ratio']
#         if wt > limit:
#             over = wt - limit
#             r_week = -(over ** 2) * 0.01 * cfg['weekly_cap_weight']
#             reward += r_week
#             reasons['weekly_cap'] = r_week
#
#     # ── 7. Back-to-back hard ─────────────────────────────────
#     hard_zones = {4, 5}
#     if action in hard_zones and state.get('last_zone', 0) in hard_zones:
#         reward -= cfg['back_to_back_hard_penalty']
#         reasons['back_to_back'] = -cfg['back_to_back_hard_penalty']
#
#     # ── 8. Diversity (weaker, safer) ─────────────────────────
#     if len(recent) >= 7:
#         unique_ratio = len(set(recent[-7:])) / 7.0
#         r_div = unique_ratio * cfg['diversity_weight']
#         reward += r_div
#         reasons['diversity'] = r_div
#
#     return reward, reasons
#
#
# def compute_terminal_reward(state, initial_ctl, config=None, initial_vo2max=None):
#     cfg = config or REWARD_CONFIG_V2
#     reward = 0.0
#     reasons = {}
#
#     tsb = state['TSB']
#
#     # ── 1. Finish fresh (STRONG signal now) ──────────────────
#     r_tsb = tsb * cfg['terminal_tsb_weight']
#     reward += r_tsb
#     reasons['terminal_tsb'] = r_tsb
#
#     # ── 2. VO2max improvement ───────────────────────────────
#     if (initial_vo2max is not None and
#             'predicted_vo2max' in state):
#         vo2_gain = state['predicted_vo2max'] - initial_vo2max
#         r_vo2 = vo2_gain * cfg['terminal_vo2max_weight']
#         reward += r_vo2
#         reasons['terminal_vo2max'] = r_vo2
#
#     return reward, reasons