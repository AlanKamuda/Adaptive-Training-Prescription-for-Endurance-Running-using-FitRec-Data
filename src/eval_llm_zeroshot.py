"""
src/eval_llm_zeroshot.py
LLM zero-shot workout prescriptions via Ollama.
Sends runner state → asks for zone + reasoning → compares with other methods.
"""

import numpy as np
import pandas as pd
import requests
import json
import time
from pathlib import Path
import logging

from src.rl_environment import ACTION_NAMES

logger = logging.getLogger(__name__)

OLLAMA_URL = "http://localhost:11434/api/generate"
SAMPLE_SIZE = 1000      # prescription points to evaluate
TIMEOUT = 30            # seconds per request

VALID_ZONES = set(ACTION_NAMES)  # rest, easy, long_run, tempo, threshold, interval

SYSTEM_PROMPT = """You are an expert running coach. Given a runner's current training state, 
prescribe the next workout. You must respond ONLY with valid JSON, no other text.

Training zones available:
- rest: no running, recovery day
- easy: low intensity, HR < 75% max, conversational pace
- long_run: easy intensity but 1.5x+ normal distance
- tempo: moderate-hard, HR 80-85% max, comfortably hard
- threshold: hard, HR 85-90% max, lactate threshold pace
- interval: very hard, HR 90%+ max, short fast repeats

Response format (JSON only):
{"zone": "easy", "reasoning": "brief explanation"}"""


def build_prompt(state):
    """Build a human-readable state description for the LLM."""
    return f"""Runner's current state:
- Chronic Training Load (CTL/fitness): {state['CTL']:.1f}
- Acute Training Load (ATL/fatigue): {state['ATL']:.1f}  
- Training Stress Balance (TSB/freshness): {state['TSB']:.1f} (negative = fatigued, positive = fresh)
- Last workout type: {state['last_zone']}
- Days since last workout: {state['days_since']}
- This week's training load: {state['week_trimp']:.0f}
- Last week's training load: {state['prev_week_trimp']:.0f}
- Recent workout pattern (last 7 days): {state['recent_zones_str']}

What workout should this runner do today?"""


def query_ollama(prompt, model="llama3:8b", max_retries=2):
    """Send prompt to Ollama, return parsed response."""
    full_prompt = SYSTEM_PROMPT + "\n\n" + prompt

    for attempt in range(max_retries + 1):
        try:
            resp = requests.post(
                OLLAMA_URL,
                json={
                    "model": model,
                    "prompt": full_prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.1,
                        "num_predict": 150,
                    }
                },
                timeout=TIMEOUT,
            )
            resp.raise_for_status()
            text = resp.json().get('response', '').strip()
            return parse_llm_response(text)

        except requests.exceptions.ConnectionError:
            if attempt == 0:
                logger.warning("Cannot connect to Ollama. Is it running? "
                             "(ollama serve)")
            return None, "connection_error"
        except requests.exceptions.Timeout:
            if attempt < max_retries:
                continue
            return None, "timeout"
        except Exception as e:
            return None, str(e)

    return None, "max_retries"


def parse_llm_response(text):
    """Extract zone from LLM response. Tries JSON first, then keyword matching."""
    # try JSON parsing
    try:
        # find JSON in response
        start = text.find('{')
        end = text.rfind('}') + 1
        if start >= 0 and end > start:
            data = json.loads(text[start:end])
            zone = data.get('zone', '').lower().strip()
            reasoning = data.get('reasoning', '')
            if zone in VALID_ZONES:
                return zone, reasoning
            # try common variations
            zone_map = {
                'long run': 'long_run', 'longrun': 'long_run',
                'recovery': 'easy', 'rest day': 'rest',
                'intervals': 'interval', 'speed': 'interval',
                'steady': 'tempo', 'moderate': 'tempo',
                'hard': 'threshold', 'race pace': 'threshold',
            }
            if zone in zone_map:
                return zone_map[zone], reasoning
    except json.JSONDecodeError:
        pass

    # fallback: keyword search in raw text
    text_lower = text.lower()
    for zone in ['interval', 'threshold', 'tempo', 'long_run', 'long run',
                 'easy', 'rest']:
        if zone in text_lower:
            return zone.replace(' ', '_'), f"keyword_match: {text[:100]}"

    return None, f"parse_failed: {text[:100]}"


def check_ollama_available(model="llama3:8b"):
    """Check if Ollama is running and model is available."""
    try:
        resp = requests.get("http://localhost:11434/api/tags", timeout=5)
        if resp.status_code != 200:
            return False, "Ollama not responding"
        models = [m['name'] for m in resp.json().get('models', [])]
        # check if model or its variant exists
        available = any(model.split(':')[0] in m for m in models)
        if not available:
            return False, f"Model {model} not found. Available: {models}"
        return True, f"OK, found models: {models}"
    except Exception as e:
        return False, str(e)


def run_llm_eval(processed_dir='data/cleaned', model="llama3:8b"):
    pdir = Path(processed_dir)

    # ── Check Ollama ─────────────────────────────────────────
    available, msg = check_ollama_available(model)
    logger.info(f"Ollama check: {msg}")
    if not available:
        logger.error(f"Ollama not available. Run: ollama pull {model} && ollama serve")
        return None

    # ── Load retrospective data (reuse same evaluation points) ──
    logger.info("Loading data …")
    retro = pd.read_parquet(pdir / 'eval_retrospective.parquet')
    workouts = pd.read_parquet(pdir / 'workouts_split.parquet')
    daily = pd.read_parquet(pdir / 'daily_load_split.parquet')
    daily['date'] = pd.to_datetime(daily['date']).dt.normalize()
    retro['date'] = pd.to_datetime(retro['date']).dt.normalize()

    # per-user zone history for recent pattern
    workouts['date'] = pd.to_datetime(workouts['start_datetime']).dt.normalize()

    # ── Sample evaluation points ─────────────────────────────
    n_sample = min(SAMPLE_SIZE, len(retro))
    sample = retro.sample(n=n_sample, random_state=42).copy()
    logger.info(f"Sampled {n_sample} prescription points from {sample['user_id'].nunique()} users")

    # ── Build states and query LLM ───────────────────────────
    results = []
    parse_fails = 0
    t0 = time.time()

    for i, (_, row) in enumerate(sample.iterrows()):
        uid = row['user_id']
        date = row['date']

        # get recent workout zones for this user before this date
        user_workouts = workouts[
            (workouts['user_id'] == uid) & (workouts['date'] < date)
        ].sort_values('date').tail(7)
        recent_str = ', '.join(user_workouts['zone'].tolist()) if len(user_workouts) > 0 else 'none'

        # build state description
        state = {
            'CTL': row['CTL'],
            'ATL': row['ATL'],
            'TSB': row['TSB'],
            'last_zone': ACTION_NAMES[int(row.get('last_zone', 1))] if 'last_zone' in row else 'easy',
            'days_since': 1,
            'week_trimp': row.get('week_trimp', row['CTL'] * 7),
            'prev_week_trimp': row.get('prev_week_trimp', row['CTL'] * 7),
            'recent_zones_str': recent_str,
        }

        # fix last_zone from recent workouts
        if len(user_workouts) > 0:
            state['last_zone'] = user_workouts.iloc[-1]['zone']
            state['days_since'] = max((date - user_workouts.iloc[-1]['date']).days, 0)

        prompt = build_prompt(state)
        zone, reasoning = query_ollama(prompt, model=model)

        if zone is None:
            parse_fails += 1
            zone = 'easy'  # default fallback

        results.append({
            'user_id': uid,
            'date': date,
            'actual_zone': row['actual_zone'],
            'llm_zone': zone,
            'q_zone': row['q_zone'],
            'pg_zone': row['pg_zone'],
            'h_zone': row['h_zone'],
            'llm_reasoning': str(reasoning)[:200],
            'CTL': row['CTL'],
            'TSB': row['TSB'],
        })

        # progress
        if (i + 1) % 50 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (n_sample - i - 1) / rate
            logger.info(
                f"  {i+1}/{n_sample} done | "
                f"{rate:.1f} req/s | "
                f"ETA: {eta:.0f}s | "
                f"parse fails: {parse_fails}"
            )

    elapsed = time.time() - t0
    results_df = pd.DataFrame(results)

    # ── Compute agreement ────────────────────────────────────
    easy_set = {'easy', 'long_run', 'rest'}

    logger.info(f"\n{'='*60}")
    logger.info(f" LLM ZERO-SHOT EVALUATION ({model})")
    logger.info(f"{'='*60}")
    logger.info(f" Samples: {n_sample}, Time: {elapsed:.0f}s, "
                f"Parse fails: {parse_fails} ({parse_fails/n_sample:.1%})")

    logger.info(f"\n ZONE AGREEMENT WITH ACTUAL:")
    header = f"  {'Method':<14s} {'Exact':>8s} {'Easy/Hard':>10s}"
    logger.info(header)
    logger.info(f"  {'-'*34}")

    for method, col in [('LLM', 'llm_zone'), ('Q-Learning', 'q_zone'),
                        ('PG', 'pg_zone'), ('Heuristic', 'h_zone')]:
        exact = (results_df['actual_zone'] == results_df[col]).mean()
        actual_b = results_df['actual_zone'].isin(easy_set)
        pred_b = results_df[col].isin(easy_set)
        bucket = (actual_b == pred_b).mean()
        logger.info(f"  {method:<14s} {exact:>8.1%} {bucket:>10.1%}")

    # LLM zone distribution
    logger.info(f"\n LLM PRESCRIBED ZONE DISTRIBUTION:")
    for zone in ACTION_NAMES:
        actual = (results_df['actual_zone'] == zone).mean()
        llm = (results_df['llm_zone'] == zone).mean()
        logger.info(f"  {zone:<12s}: actual={actual:>6.1%}  llm={llm:>6.1%}")

    # LLM vs each method agreement
    logger.info(f"\n LLM AGREEMENT WITH OTHER METHODS:")
    for method, col in [('Q-Learning', 'q_zone'), ('PG', 'pg_zone'),
                        ('Heuristic', 'h_zone')]:
        exact = (results_df['llm_zone'] == results_df[col]).mean()
        logger.info(f"  LLM vs {method:<14s}: {exact:.1%}")

    # sample reasoning
    logger.info(f"\n SAMPLE LLM REASONING (first 5):")
    for _, row in results_df.head(5).iterrows():
        logger.info(f"  TSB={row['TSB']:.1f} | actual={row['actual_zone']} | "
                    f"llm={row['llm_zone']} | {row['llm_reasoning'][:80]}")

    # ── Save ─────────────────────────────────────────────────
    results_df.to_parquet(pdir / 'eval_llm_results.parquet', index=False)
    logger.info(f"\n Saved eval_llm_results.parquet")

    return results_df


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(name)s | %(levelname)s | %(message)s',
    )

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='llama3:8b', help='Ollama model name')
    parser.add_argument('--samples', type=int, default=1000)
    args = parser.parse_args()

    SAMPLE_SIZE = args.samples
    run_llm_eval(model=args.model)