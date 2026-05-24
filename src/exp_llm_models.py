"""
src/exp_llm_models.py
Compare multiple LLM models via Ollama.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import logging

from src.eval_llm_zeroshot import (
    run_llm_eval, check_ollama_available, SAMPLE_SIZE
)

logger = logging.getLogger(__name__)

MODELS = [
    'llama3:8b',
    'llama3:70b',
    'mistral:7b',
    'gemma2:9b',
]

SAMPLES_PER_MODEL = 300  # reduced to keep total time reasonable


def run_llm_comparison(processed_dir='data/cleaned'):
    pdir = Path(processed_dir)

    all_results = []

    for model in MODELS:
        logger.info(f"\n{'='*50}")
        logger.info(f" MODEL: {model}")
        logger.info(f"{'='*50}")

        available, msg = check_ollama_available(model)
        if not available:
            logger.warning(f"  Model {model} not available: {msg}")
            logger.info(f"  Pull with: ollama pull {model}")
            continue

        # temporarily override sample size
        import src.eval_llm_zeroshot as llm_module
        original_size = llm_module.SAMPLE_SIZE
        llm_module.SAMPLE_SIZE = SAMPLES_PER_MODEL

        try:
            result_df = run_llm_eval(processed_dir, model=model)
            if result_df is not None:
                result_df['model'] = model
                all_results.append(result_df)

                # save per-model
                result_df.to_parquet(
                    pdir / f'exp_llm_{model.replace(":", "_")}.parquet',
                    index=False
                )
        finally:
            llm_module.SAMPLE_SIZE = original_size

    if len(all_results) == 0:
        logger.error("No models available!")
        return None

    # ── Cross-model comparison ───────────────────────────────
    easy_set = {'easy', 'long_run', 'rest'}

    logger.info(f"\n{'='*70}")
    logger.info(f" LLM MODEL COMPARISON")
    logger.info(f"{'='*70}")

    logger.info(f"\n  {'Model':<20s} {'Exact':>8s} {'Bucket':>8s} "
                f"{'Rest%':>7s} {'Easy%':>7s} {'Hard%':>7s}")
    logger.info(f"  {'-'*55}")

    for df in all_results:
        model = df['model'].iloc[0]
        exact = (df['actual_zone'] == df['llm_zone']).mean()
        actual_b = df['actual_zone'].isin(easy_set)
        pred_b = df['llm_zone'].isin(easy_set)
        bucket = (actual_b == pred_b).mean()

        rest_pct = (df['llm_zone'] == 'rest').mean()
        easy_pct = (df['llm_zone'] == 'easy').mean()
        hard_pct = df['llm_zone'].isin({'tempo', 'threshold', 'interval'}).mean()

        logger.info(
            f"  {model:<20s} {exact:>8.1%} {bucket:>8.1%} "
            f"{rest_pct:>7.1%} {easy_pct:>7.1%} {hard_pct:>7.1%}"
        )

    combined = pd.concat(all_results, ignore_index=True)
    combined.to_parquet(pdir / 'exp_llm_all_models.parquet', index=False)
    logger.info(f"\n Saved exp_llm_all_models.parquet")
    return combined


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(name)s | %(levelname)s | %(message)s',
    )
    run_llm_comparison()