"""
src/eval_summary.py
Generate thesis-ready tables and matplotlib plots from all evaluation results.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # non-interactive backend
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

COLORS = {
    'Q-Learning': '#2196F3',
    'PG': '#FF9800',
    'Heuristic': '#4CAF50',
    'Random': '#9E9E9E',
    'LLM': '#9C27B0',
    'Actual': '#F44336',
}

ZONE_COLORS = {
    'rest': '#BDBDBD',
    'easy': '#81C784',
    'long_run': '#4FC3F7',
    'tempo': '#FFB74D',
    'threshold': '#E57373',
    'interval': '#CE93D8',
}


def setup_style():
    plt.rcParams.update({
        'figure.figsize': (10, 6),
        'font.size': 12,
        'axes.titlesize': 14,
        'axes.labelsize': 12,
        'legend.fontsize': 10,
        'figure.dpi': 150,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.2,
    })


# ═══════════════════════════════════════════════════════════════
# PLOT 1: Training Curves
# ═══════════════════════════════════════════════════════════════

def plot_training_curves(pdir, outdir):
    curves = pd.read_parquet(pdir / 'rl_training_curves.parquet')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for method in ['Q-Learning', 'Policy Gradient']:
        mc = curves[curves['method'] == method]
        color = COLORS.get(method.split()[0], '#333')
        # smoothed
        window = 100
        reward_smooth = mc['reward'].rolling(window, min_periods=1).mean()
        ctl_smooth = mc['final_ctl'].rolling(window, min_periods=1).mean()

        ax1.plot(mc['episode'], reward_smooth, color=color,
                 label=method, linewidth=1.5)
        ax2.plot(mc['episode'], ctl_smooth, color=color,
                 label=method, linewidth=1.5)

    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward (smoothed)')
    ax1.set_title('Training Reward Curves')
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Final CTL (smoothed)')
    ax2.set_title('Final Fitness Over Training')
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(outdir / 'fig1_training_curves.png')
    plt.close(fig)
    logger.info("  ✓ fig1_training_curves.png")


# ═══════════════════════════════════════════════════════════════
# PLOT 2: Simulated Comparison Bar Chart
# ═══════════════════════════════════════════════════════════════

def plot_simulated_comparison(pdir, outdir):
    means = pd.read_parquet(pdir / 'eval_simulated_means.parquet')
    methods = ['Q-Learning', 'PG', 'Heuristic', 'Random']

    metrics = {
        'total_reward': 'Total Reward',
        'final_ctl': 'Final CTL (Fitness)',
        'injury_days': 'Injury-Risk Days',
        'rest_days': 'Rest Days',
    }

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    for idx, (metric, title) in enumerate(metrics.items()):
        ax = axes[idx]
        vals = []
        errs = []
        colors = []
        for m in methods:
            v = means[means['method'] == m][metric]
            vals.append(v.mean())
            errs.append(v.std() / np.sqrt(len(v)))
            colors.append(COLORS[m])

        bars = ax.bar(methods, vals, yerr=errs, color=colors,
                      edgecolor='white', linewidth=1.5, capsize=4)
        ax.set_title(title)
        ax.grid(axis='y', alpha=0.3)

        # value labels
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f'{val:.0f}', ha='center', va='bottom', fontsize=10)

    fig.suptitle('Simulated 90-Day Forward Evaluation', fontsize=16, y=1.02)
    fig.tight_layout()
    fig.savefig(outdir / 'fig2_simulated_comparison.png')
    plt.close(fig)
    logger.info("  ✓ fig2_simulated_comparison.png")


# ═══════════════════════════════════════════════════════════════
# PLOT 3: Action Distribution Comparison
# ═══════════════════════════════════════════════════════════════

def plot_action_distributions(pdir, outdir):
    comp = pd.read_parquet(pdir / 'rl_comparison.parquet')

    # add LLM if available
    try:
        llm = pd.read_parquet(pdir / 'eval_llm_results.parquet')
        llm_dist = llm['llm_zone'].value_counts(normalize=True)
        llm_row = {'method': 'LLM'}
        for z in ['rest', 'easy', 'long_run', 'tempo', 'threshold', 'interval']:
            llm_row[f'action_{z}'] = llm_dist.get(z, 0)
        comp = pd.concat([comp, pd.DataFrame([llm_row])], ignore_index=True)
    except FileNotFoundError:
        pass

    zones = ['rest', 'easy', 'long_run', 'tempo', 'threshold', 'interval']
    methods = comp['method'].tolist()

    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(methods))
    width = 0.13
    offsets = np.arange(len(zones)) - len(zones)/2 + 0.5

    for i, zone in enumerate(zones):
        col = f'action_{zone}'
        vals = []
        for _, row in comp.iterrows():
            vals.append(row.get(col, 0) * 100)
        ax.bar(x + offsets[i] * width, vals, width,
               label=zone, color=ZONE_COLORS[zone], edgecolor='white')

    ax.set_xlabel('Method')
    ax.set_ylabel('Percentage (%)')
    ax.set_title('Action Distribution by Method')
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.legend(title='Zone', bbox_to_anchor=(1.02, 1), loc='upper left')
    ax.grid(axis='y', alpha=0.3)

    fig.tight_layout()
    fig.savefig(outdir / 'fig3_action_distributions.png')
    plt.close(fig)
    logger.info("  ✓ fig3_action_distributions.png")


# ═══════════════════════════════════════════════════════════════
# PLOT 4: Zone Agreement Comparison
# ═══════════════════════════════════════════════════════════════

def plot_zone_agreement(pdir, outdir):
    retro = pd.read_parquet(pdir / 'eval_retrospective.parquet')
    easy_set = {'easy', 'long_run', 'rest'}

    methods = {'Q-Learning': 'q_zone', 'PG': 'pg_zone', 'Heuristic': 'h_zone'}

    # add LLM
    try:
        llm = pd.read_parquet(pdir / 'eval_llm_results.parquet')
        methods['LLM'] = 'llm_zone'
        # merge LLM into retro (sampled subset)
        data = llm
    except FileNotFoundError:
        data = retro

    exact_scores = {}
    bucket_scores = {}

    for name, col in methods.items():
        if col in data.columns:
            exact_scores[name] = (data['actual_zone'] == data[col]).mean() * 100
            actual_b = data['actual_zone'].isin(easy_set)
            pred_b = data[col].isin(easy_set)
            bucket_scores[name] = (actual_b == pred_b).mean() * 100
        elif col in retro.columns:
            exact_scores[name] = (retro['actual_zone'] == retro[col]).mean() * 100
            actual_b = retro['actual_zone'].isin(easy_set)
            pred_b = retro[col].isin(easy_set)
            bucket_scores[name] = (actual_b == pred_b).mean() * 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    names = list(exact_scores.keys())
    colors = [COLORS.get(n, '#333') for n in names]

    # exact
    bars1 = ax1.bar(names, [exact_scores[n] for n in names],
                    color=colors, edgecolor='white', linewidth=1.5)
    ax1.set_title('Exact Zone Agreement (%)')
    ax1.set_ylabel('%')
    ax1.grid(axis='y', alpha=0.3)
    for bar, val in zip(bars1, [exact_scores[n] for n in names]):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                 f'{val:.1f}%', ha='center', va='bottom')

    # bucket
    bars2 = ax2.bar(names, [bucket_scores[n] for n in names],
                    color=colors, edgecolor='white', linewidth=1.5)
    ax2.set_title('Easy/Hard Bucket Agreement (%)')
    ax2.set_ylabel('%')
    ax2.grid(axis='y', alpha=0.3)
    for bar, val in zip(bars2, [bucket_scores[n] for n in names]):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                 f'{val:.1f}%', ha='center', va='bottom')

    fig.suptitle('Retrospective Agreement with Actual Training', fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(outdir / 'fig4_zone_agreement.png')
    plt.close(fig)
    logger.info("  ✓ fig4_zone_agreement.png")


# ═══════════════════════════════════════════════════════════════
# PLOT 5: Sample CTL/TSB Trajectory
# ═══════════════════════════════════════════════════════════════

def plot_sample_trajectory(pdir, outdir):
    try:
        traj = pd.read_parquet(pdir / 'eval_sample_trajectories.parquet')
    except FileNotFoundError:
        logger.info("  ✗ No trajectory data, skipping")
        return

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    for method in traj['method'].unique():
        mt = traj[traj['method'] == method]
        color = COLORS.get(method, '#333')
        ax1.plot(mt['day'], mt['CTL'], color=color, label=method, linewidth=1.5)
        ax2.plot(mt['day'], mt['TSB'], color=color, label=method, linewidth=1.5)

    ax1.set_ylabel('CTL (Fitness)')
    ax1.set_title('Sample 90-Day Training Simulation')
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.set_xlabel('Day')
    ax2.set_ylabel('TSB (Freshness)')
    ax2.axhline(y=0, color='black', linewidth=0.5, linestyle='--')
    ax2.axhline(y=-25, color='red', linewidth=0.5, linestyle='--', alpha=0.5)
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(outdir / 'fig5_sample_trajectory.png')
    plt.close(fig)
    logger.info("  ✓ fig5_sample_trajectory.png")


# ═══════════════════════════════════════════════════════════════
# PLOT 6: Statistical Tests Forest Plot
# ═══════════════════════════════════════════════════════════════

def plot_statistical_tests(pdir, outdir):
    try:
        tests = pd.read_parquet(pdir / 'eval_statistical_tests.parquet')
    except FileNotFoundError:
        logger.info("  ✗ No statistical tests, skipping")
        return

    fig, ax = plt.subplots(figsize=(10, 5))

    labels = [f"{r['method_1']} vs {r['method_2']}" for _, r in tests.iterrows()]
    y_pos = np.arange(len(labels))

    for i, (_, row) in enumerate(tests.iterrows()):
        color = '#2196F3' if row['mean_diff'] > 0 else '#F44336'
        ax.barh(i, row['mean_diff'], color=color, alpha=0.7, edgecolor='white')
        ax.plot([row['ci_lower'], row['ci_upper']], [i, i],
                color='black', linewidth=2)
        sig = row['significant']
        ax.text(max(row['ci_upper'], row['mean_diff']) + 20, i,
                f"p={row['p_value']:.4f} {sig}", va='center', fontsize=9)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.axvline(x=0, color='black', linewidth=0.8, linestyle='--')
    ax.set_xlabel('Mean Reward Difference')
    ax.set_title('Pairwise Statistical Comparisons (95% CI)')
    ax.grid(axis='x', alpha=0.3)

    fig.tight_layout()
    fig.savefig(outdir / 'fig6_statistical_tests.png')
    plt.close(fig)
    logger.info("  ✓ fig6_statistical_tests.png")


# ═══════════════════════════════════════════════════════════════
# PLOT 7: Banister Parameter Distribution
# ═══════════════════════════════════════════════════════════════

def plot_banister_params(pdir, outdir):
    try:
        params = pd.read_parquet(pdir / 'banister_params.parquet')
    except FileNotFoundError:
        logger.info("  ✗ No banister params, skipping")
        return

    valid = params[params['converged'] == True]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].hist(valid['tau1'], bins=20, color='#2196F3', edgecolor='white')
    axes[0].set_xlabel('τ₁ (days)')
    axes[0].set_title(f'Fitness Decay (mean={valid["tau1"].mean():.1f})')
    axes[0].axvline(valid['tau1'].mean(), color='red', linestyle='--')

    axes[1].hist(valid['tau2'], bins=20, color='#FF9800', edgecolor='white')
    axes[1].set_xlabel('τ₂ (days)')
    axes[1].set_title(f'Fatigue Decay (mean={valid["tau2"].mean():.1f})')
    axes[1].axvline(valid['tau2'].mean(), color='red', linestyle='--')

    axes[2].hist(valid['r2'], bins=20, color='#4CAF50', edgecolor='white')
    axes[2].set_xlabel('R²')
    axes[2].set_title(f'Model Fit (median={valid["r2"].median():.3f})')
    axes[2].axvline(valid['r2'].median(), color='red', linestyle='--')

    fig.suptitle('Banister Model Parameter Distributions', fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(outdir / 'fig7_banister_params.png')
    plt.close(fig)
    logger.info("  ✓ fig7_banister_params.png")


# ═══════════════════════════════════════════════════════════════
# PLOT 8: Per-User Win Rate Heatmap
# ═══════════════════════════════════════════════════════════════

def plot_win_rates(pdir, outdir):
    try:
        means = pd.read_parquet(pdir / 'eval_simulated_means.parquet')
    except FileNotFoundError:
        logger.info("  ✗ No simulated means, skipping")
        return

    methods = ['Q-Learning', 'PG', 'Heuristic', 'Random']
    n = len(methods)
    win_matrix = np.zeros((n, n))

    for i, m1 in enumerate(methods):
        for j, m2 in enumerate(methods):
            if i == j:
                win_matrix[i, j] = 50.0
                continue
            v1 = means[means['method'] == m1].set_index('user_id')['total_reward']
            v2 = means[means['method'] == m2].set_index('user_id')['total_reward']
            common = v1.index.intersection(v2.index)
            win_matrix[i, j] = (v1[common].values > v2[common].values).mean() * 100

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(win_matrix, cmap='RdYlGn', vmin=0, vmax=100)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(methods, rotation=45, ha='right')
    ax.set_yticklabels(methods)

    for i in range(n):
        for j in range(n):
            ax.text(j, i, f'{win_matrix[i, j]:.0f}%',
                    ha='center', va='center', fontsize=12,
                    color='black' if 30 < win_matrix[i, j] < 70 else 'white')

    ax.set_title('Win Rate Matrix (row beats column)')
    fig.colorbar(im, ax=ax, label='Win %')

    fig.tight_layout()
    fig.savefig(outdir / 'fig8_win_rates.png')
    plt.close(fig)
    logger.info("  ✓ fig8_win_rates.png")


# ═══════════════════════════════════════════════════════════════
# TABLES
# ═══════════════════════════════════════════════════════════════

def generate_tables(pdir, outdir):
    """Generate LaTeX-ready and CSV summary tables."""

    # Table 1: Main comparison
    try:
        means = pd.read_parquet(pdir / 'eval_simulated_means.parquet')
        methods = ['Q-Learning', 'PG', 'Heuristic', 'Random']
        metrics = ['total_reward', 'final_ctl', 'ctl_gain', 'final_tsb',
                    'injury_days', 'rest_days']

        rows = []
        for method in methods:
            m = means[means['method'] == method]
            row = {'Method': method}
            for metric in metrics:
                row[metric] = f"{m[metric].mean():.1f} ± {m[metric].std():.1f}"
            rows.append(row)

        table1 = pd.DataFrame(rows)
        table1.to_csv(outdir / 'table1_main_comparison.csv', index=False)

        # LaTeX
        with open(outdir / 'table1_main_comparison.tex', 'w') as f:
            f.write(table1.to_latex(index=False, escape=False))

        logger.info("  ✓ table1_main_comparison.csv/.tex")
    except FileNotFoundError:
        pass

    # Table 2: Statistical tests
    try:
        tests = pd.read_parquet(pdir / 'eval_statistical_tests.parquet')
        tests_clean = tests[['method_1', 'method_2', 'mean_diff',
                              'p_value', 'cohens_d', 'significant']].copy()
        tests_clean.columns = ['Method 1', 'Method 2', 'Δ Reward',
                                'p-value', "Cohen's d", 'Sig']
        tests_clean.to_csv(outdir / 'table2_statistical_tests.csv', index=False)

        with open(outdir / 'table2_statistical_tests.tex', 'w') as f:
            f.write(tests_clean.to_latex(index=False, escape=False))

        logger.info("  ✓ table2_statistical_tests.csv/.tex")
    except FileNotFoundError:
        pass

    # Table 3: Zone agreement (retrospective + LLM)
    try:
        retro = pd.read_parquet(pdir / 'eval_retrospective.parquet')
        easy_set = {'easy', 'long_run', 'rest'}

        agree_rows = []
        for name, col in [('Q-Learning', 'q_zone'), ('PG', 'pg_zone'),
                           ('Heuristic', 'h_zone')]:
            exact = (retro['actual_zone'] == retro[col]).mean()
            bucket = (retro['actual_zone'].isin(easy_set) ==
                      retro[col].isin(easy_set)).mean()
            agree_rows.append({
                'Method': name, 'Exact (%)': f'{exact*100:.1f}',
                'Easy/Hard (%)': f'{bucket*100:.1f}'
            })

        try:
            llm = pd.read_parquet(pdir / 'eval_llm_results.parquet')
            exact = (llm['actual_zone'] == llm['llm_zone']).mean()
            bucket = (llm['actual_zone'].isin(easy_set) ==
                      llm['llm_zone'].isin(easy_set)).mean()
            agree_rows.append({
                'Method': 'LLM', 'Exact (%)': f'{exact*100:.1f}',
                'Easy/Hard (%)': f'{bucket*100:.1f}'
            })
        except FileNotFoundError:
            pass

        table3 = pd.DataFrame(agree_rows)
        table3.to_csv(outdir / 'table3_zone_agreement.csv', index=False)
        logger.info("  ✓ table3_zone_agreement.csv")
    except FileNotFoundError:
        pass

    # Table 4: Banister parameters summary
    try:
        params = pd.read_parquet(pdir / 'banister_params.parquet')
        valid = params[params['converged'] == True]
        summary = {
            'Metric': ['τ₁ fitness (days)', 'τ₂ fatigue (days)',
                        'R² mean', 'R² median', 'Users fitted'],
            'Value': [
                f"{valid['tau1'].mean():.1f} ± {valid['tau1'].std():.1f}",
                f"{valid['tau2'].mean():.1f} ± {valid['tau2'].std():.1f}",
                f"{valid['r2'].mean():.3f}",
                f"{valid['r2'].median():.3f}",
                f"{len(valid)} / {len(params)}",
            ]
        }
        table4 = pd.DataFrame(summary)
        table4.to_csv(outdir / 'table4_banister_params.csv', index=False)
        logger.info("  ✓ table4_banister_params.csv")
    except FileNotFoundError:
        pass


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def run_summary(processed_dir='data/cleaned'):
    pdir = Path(processed_dir)
    outdir = Path('outputs')
    outdir.mkdir(exist_ok=True)

    setup_style()

    logger.info(f"Generating summary outputs → {outdir}/")
    logger.info(f"\n PLOTS:")

    plot_training_curves(pdir, outdir)
    plot_simulated_comparison(pdir, outdir)
    plot_action_distributions(pdir, outdir)
    plot_zone_agreement(pdir, outdir)
    plot_sample_trajectory(pdir, outdir)
    plot_statistical_tests(pdir, outdir)
    plot_banister_params(pdir, outdir)
    plot_win_rates(pdir, outdir)
    plot_ablation(pdir, outdir)
    plot_user_segments(pdir, outdir)
    plot_episode_length(pdir, outdir)
    plot_hyperparams(pdir, outdir)
    plot_llm_models(pdir, outdir)

    logger.info(f"\n TABLES:")
    generate_tables(pdir, outdir)
    generate_experiment_tables(pdir, outdir)

    logger.info(f"\n{'='*55}")
    logger.info(f" ALL OUTPUTS SAVED TO {outdir}/")
    logger.info(f"{'='*55}")
    # list files
    files = sorted(outdir.iterdir())
    for f in files:
        size = f.stat().st_size / 1024
        logger.info(f"  {f.name:<40s} {size:>6.1f} KB")



# ═══════════════════════════════════════════════════════════════
# PLOT 9: Ablation Study
# ═══════════════════════════════════════════════════════════════

def plot_ablation(pdir, outdir):
    try:
        df = pd.read_parquet(pdir / 'exp_ablation.parquet')
    except FileNotFoundError:
        logger.info("  ✗ No ablation data, skipping")
        return

    baseline = df[df['label'] == 'full'].iloc[0]['mean_reward']
    ablations = df[df['label'] != 'full'].copy()
    ablations['delta'] = ablations['mean_reward'] - baseline
    ablations = ablations.sort_values('delta')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # bar chart of delta reward
    colors = ['#F44336' if d < -50 else '#FF9800' if d < 0 else '#4CAF50'
              for d in ablations['delta']]
    bars = ax1.barh(ablations['label'], ablations['delta'], color=colors,
                    edgecolor='white', linewidth=1.5)
    ax1.axvline(x=0, color='black', linewidth=0.8, linestyle='--')
    ax1.set_xlabel('Δ Reward vs Full Model')
    ax1.set_title('Ablation: Impact of Removing Each Component')
    ax1.grid(axis='x', alpha=0.3)

    for bar, val in zip(bars, ablations['delta']):
        x = val + (10 if val >= 0 else -10)
        ax1.text(x, bar.get_y() + bar.get_height()/2,
                 f'{val:+.0f}', va='center', fontsize=10,
                 ha='left' if val >= 0 else 'right')

    # injury days comparison
    all_labels = df['label'].tolist()
    injury_vals = df['mean_injury_days'].tolist()
    rest_vals = [df.iloc[i].get('action_rest', 0) * 100
                 if 'action_rest' in df.columns
                 else df.iloc[i].get('rest_pct', 0) * 100
                 for i in range(len(df))]

    x = np.arange(len(all_labels))
    width = 0.35
    ax2.bar(x - width/2, injury_vals, width, label='Injury Days',
            color='#F44336', edgecolor='white')
    ax2.bar(x + width/2, rest_vals, width, label='Rest %',
            color='#81C784', edgecolor='white')
    ax2.set_xticks(x)
    ax2.set_xticklabels(all_labels, rotation=45, ha='right', fontsize=9)
    ax2.set_title('Injury Days & Rest % per Ablation')
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)

    fig.suptitle('Reward Component Ablation Study', fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(outdir / 'fig9_ablation.png')
    plt.close(fig)
    logger.info("  ✓ fig9_ablation.png")


# ═══════════════════════════════════════════════════════════════
# PLOT 10: User Segmentation
# ═══════════════════════════════════════════════════════════════

def plot_user_segments(pdir, outdir):
    try:
        df = pd.read_parquet(pdir / 'exp_user_segments.parquet')
    except FileNotFoundError:
        logger.info("  ✗ No segment data, skipping")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    segments = df['segment'].tolist()
    x = np.arange(len(segments))
    width = 0.35

    # absolute rewards
    ax1.bar(x - width/2, df['rl_reward'], width, label='Q-Learning',
            color='#2196F3', edgecolor='white')
    ax1.bar(x + width/2, df['random_reward'], width, label='Random',
            color='#9E9E9E', edgecolor='white')
    ax1.set_xticks(x)
    ax1.set_xticklabels(segments)
    ax1.set_ylabel('Mean Reward')
    ax1.set_title('Absolute Reward by Segment')
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)

    # improvement percentage
    colors = ['#81C784', '#4CAF50', '#2E7D32']
    bars = ax2.bar(segments, df['improvement_pct'], color=colors,
                   edgecolor='white', linewidth=1.5)
    ax2.set_ylabel('Improvement over Random (%)')
    ax2.set_title('RL Improvement by Runner Segment')
    ax2.grid(axis='y', alpha=0.3)

    for bar, val, n in zip(bars, df['improvement_pct'], df['n_users']):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                 f'{val:.0f}%\n(n={n:.0f})', ha='center', va='bottom', fontsize=10)

    fig.suptitle('Q-Learning Performance Across Runner Segments', fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(outdir / 'fig10_user_segments.png')
    plt.close(fig)
    logger.info("  ✓ fig10_user_segments.png")


# ═══════════════════════════════════════════════════════════════
# PLOT 11: Episode Length
# ═══════════════════════════════════════════════════════════════

def plot_episode_length(pdir, outdir):
    try:
        df = pd.read_parquet(pdir / 'exp_episode_length.parquet')
    except FileNotFoundError:
        logger.info("  ✗ No episode length data, skipping")
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    days = df['episode_length']

    # improvement over random
    ax = axes[0, 0]
    ax.plot(days, df['improvement'], 'o-', color='#2196F3', linewidth=2, markersize=8)
    ax.set_xlabel('Episode Length (days)')
    ax.set_ylabel('Δ Reward vs Random')
    ax.set_title('Absolute Improvement')
    ax.grid(alpha=0.3)
    for d, v in zip(days, df['improvement']):
        ax.text(d, v + 20, f'{v:.0f}', ha='center', fontsize=9)

    # reward per day
    ax = axes[0, 1]
    ax.plot(days, df['reward_per_day'], 'o-', color='#FF9800', linewidth=2, markersize=8)
    ax.set_xlabel('Episode Length (days)')
    ax.set_ylabel('Reward / Day')
    ax.set_title('Reward Efficiency')
    ax.grid(alpha=0.3)
    ax.axhline(y=0, color='black', linewidth=0.5, linestyle='--')

    # final CTL
    ax = axes[1, 0]
    ax.plot(days, df['mean_ctl'], 'o-', color='#4CAF50', linewidth=2, markersize=8)
    ax.set_xlabel('Episode Length (days)')
    ax.set_ylabel('Final CTL')
    ax.set_title('Fitness Achieved')
    ax.grid(alpha=0.3)

    # injury per day
    ax = axes[1, 1]
    ax.plot(days, df['injury_per_day'], 'o-', color='#F44336', linewidth=2, markersize=8)
    ax.set_xlabel('Episode Length (days)')
    ax.set_ylabel('Injury Days / Total Days')
    ax.set_title('Injury Rate')
    ax.grid(alpha=0.3)

    fig.suptitle('Effect of Planning Horizon on Q-Learning', fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(outdir / 'fig11_episode_length.png')
    plt.close(fig)
    logger.info("  ✓ fig11_episode_length.png")


# ═══════════════════════════════════════════════════════════════
# PLOT 12: Hyperparameter Sensitivity
# ═══════════════════════════════════════════════════════════════

def plot_hyperparams(pdir, outdir):
    try:
        df = pd.read_parquet(pdir / 'exp_hyperparams.parquet')
    except FileNotFoundError:
        logger.info("  ✗ No hyperparameter data, skipping")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    params = {
        'n_bins': ('State Discretization (n_bins)', axes[0]),
        'alpha': ('Learning Rate (α)', axes[1]),
        'epsilon_decay': ('Epsilon Decay', axes[2]),
    }

    for param, (title, ax) in params.items():
        means = df.groupby(param)['mean_reward'].agg(['mean', 'std']).reset_index()
        ax.bar(range(len(means)), means['mean'], yerr=means['std'],
               color='#2196F3', edgecolor='white', capsize=5, alpha=0.8)
        ax.set_xticks(range(len(means)))
        ax.set_xticklabels([str(v) for v in means[param]])
        ax.set_xlabel(param)
        ax.set_ylabel('Mean Reward')
        ax.set_title(title)
        ax.grid(axis='y', alpha=0.3)

        # highlight best
        best_idx = means['mean'].idxmax()
        ax.get_children()[best_idx].set_color('#4CAF50')

    fig.suptitle('Hyperparameter Sensitivity Analysis', fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(outdir / 'fig12_hyperparams.png')
    plt.close(fig)
    logger.info("  ✓ fig12_hyperparams.png")


# ═══════════════════════════════════════════════════════════════
# PLOT 13: LLM Model Comparison (if available)
# ═══════════════════════════════════════════════════════════════

def plot_llm_models(pdir, outdir):
    try:
        df = pd.read_parquet(pdir / 'exp_llm_all_models.parquet')
    except FileNotFoundError:
        logger.info("  ✗ No LLM comparison data, skipping")
        return

    easy_set = {'easy', 'long_run', 'rest'}
    models = df['model'].unique()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # agreement metrics per model
    exact_scores = []
    bucket_scores = []
    rest_pcts = []
    model_labels = []

    for model in models:
        md = df[df['model'] == model]
        exact = (md['actual_zone'] == md['llm_zone']).mean() * 100
        bucket = (md['actual_zone'].isin(easy_set) ==
                  md['llm_zone'].isin(easy_set)).mean() * 100
        rest_pct = (md['llm_zone'] == 'rest').mean() * 100

        exact_scores.append(exact)
        bucket_scores.append(bucket)
        rest_pcts.append(rest_pct)
        model_labels.append(model)

    x = np.arange(len(model_labels))
    width = 0.35

    ax1.bar(x - width/2, exact_scores, width, label='Exact Match',
            color='#2196F3', edgecolor='white')
    ax1.bar(x + width/2, bucket_scores, width, label='Easy/Hard Bucket',
            color='#4CAF50', edgecolor='white')
    ax1.set_xticks(x)
    ax1.set_xticklabels(model_labels, rotation=30, ha='right')
    ax1.set_ylabel('Agreement (%)')
    ax1.set_title('Zone Agreement by LLM Model')
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)

    for i, (e, b) in enumerate(zip(exact_scores, bucket_scores)):
        ax1.text(i - width/2, e + 1, f'{e:.0f}%', ha='center', fontsize=9)
        ax1.text(i + width/2, b + 1, f'{b:.0f}%', ha='center', fontsize=9)

    # zone distribution per model
    zones = ['rest', 'easy', 'long_run', 'tempo', 'threshold', 'interval']
    bottom = np.zeros(len(models))

    for zone in zones:
        vals = []
        for model in models:
            md = df[df['model'] == model]
            vals.append((md['llm_zone'] == zone).mean() * 100)
        ax2.bar(model_labels, vals, bottom=bottom, label=zone,
                color=ZONE_COLORS.get(zone, '#999'), edgecolor='white')
        bottom += vals

    ax2.set_ylabel('Percentage (%)')
    ax2.set_title('Zone Distribution by LLM Model')
    ax2.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
    ax2.set_xticklabels(model_labels, rotation=30, ha='right')

    fig.suptitle('LLM Model Comparison', fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(outdir / 'fig13_llm_models.png')
    plt.close(fig)
    logger.info("  ✓ fig13_llm_models.png")


# ═══════════════════════════════════════════════════════════════
# ADDITIONAL TABLES
# ═══════════════════════════════════════════════════════════════

def generate_experiment_tables(pdir, outdir):
    """Generate tables for experiment results."""

    # Table 5: Ablation
    try:
        df = pd.read_parquet(pdir / 'exp_ablation.parquet')
        baseline_r = df[df['label'] == 'full'].iloc[0]['mean_reward']
        df['delta_reward'] = df['mean_reward'] - baseline_r
        table = df[['label', 'mean_reward', 'delta_reward',
                     'mean_ctl', 'mean_injury_days']].copy()
        table.columns = ['Component', 'Reward', 'Δ Reward', 'CTL', 'Injury Days']
        table = table.round(1)
        table.to_csv(outdir / 'table5_ablation.csv', index=False)
        logger.info("  ✓ table5_ablation.csv")
    except FileNotFoundError:
        pass

    # Table 6: User segments
    try:
        df = pd.read_parquet(pdir / 'exp_user_segments.parquet')
        table = df[['segment', 'n_users', 'avg_workouts_week',
                     'rl_reward', 'random_reward', 'improvement_pct']].copy()
        table.columns = ['Segment', 'N Users', 'Workouts/Week',
                          'RL Reward', 'Random Reward', 'Improvement (%)']
        table = table.round(1)
        table.to_csv(outdir / 'table6_user_segments.csv', index=False)
        logger.info("  ✓ table6_user_segments.csv")
    except FileNotFoundError:
        pass

    # Table 7: Episode length
    try:
        df = pd.read_parquet(pdir / 'exp_episode_length.parquet')
        table = df[['episode_length', 'rl_reward', 'improvement',
                     'reward_per_day', 'mean_ctl', 'injury_per_day']].copy()
        table.columns = ['Days', 'RL Reward', 'vs Random', 'Reward/Day',
                          'Final CTL', 'Injury/Day']
        table = table.round(2)
        table.to_csv(outdir / 'table7_episode_length.csv', index=False)
        logger.info("  ✓ table7_episode_length.csv")
    except FileNotFoundError:
        pass

    # Table 8: Hyperparameters (top 10)
    try:
        df = pd.read_parquet(pdir / 'exp_hyperparams.parquet')
        top = df.nlargest(10, 'mean_reward')[
            ['n_bins', 'alpha', 'epsilon_decay', 'mean_reward', 'std_reward']
        ].copy()
        top.columns = ['n_bins', 'α', 'ε decay', 'Mean Reward', '± Std']
        top = top.round(1)
        top.to_csv(outdir / 'table8_hyperparams_top10.csv', index=False)
        logger.info("  ✓ table8_hyperparams_top10.csv")
    except FileNotFoundError:
        pass

if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(name)s | %(levelname)s | %(message)s',
    )
    run_summary()