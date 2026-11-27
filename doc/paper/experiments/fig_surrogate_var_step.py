#!/usr/bin/env python3
"""Generate per-step variance comparison figure for the paper.

Reads the per-step validation results and creates a figure showing:
  - Empirical vs model Var_step per config
  - Sample count per config
  - Censored/timeout configs marked separately

Output: doc/paper/figures/fig-surrogate-var-step.pdf
"""

import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

EXPERIMENTS = Path(__file__).resolve().parent
RESULTS_PATH = EXPERIMENTS / "exp3_surrogate/parsed/tail_latency_perstep_v2.json"
FIG_PATH = EXPERIMENTS.parent / "figures/fig-surrogate-var-step.pdf"


def config_label(r):
    algo = r['algo']
    size_str = f"{r['size']//1048576}MB" if r['size'] >= 1048576 else f"{r['size']//1024}KB"
    fec = "+FEC" if r['fec'] else ""
    return f"{algo}\n{size_str} {fec}\ncr={r['cr']}"


def censored_label(r):
    size_str = f"{r['size']//1048576}MB" if r['size'] >= 1048576 else f"{r['size']//1024}KB"
    return f"{r['algo']} {size_str} ber={r['ber']:.0e}"


def main():
    with open(RESULTS_PATH) as f:
        data = json.load(f)

    completed = data.get('completed', [])
    censored = data.get('censored', [])

    labels = [config_label(r) for r in completed]
    emp_var = [max(r['emp_var_step'], 1e-3) for r in completed]
    model_var = [max(r['model_var_step'], 1e-3) for r in completed]
    n_samples = [r['n_samples'] for r in completed]

    x = np.arange(len(labels))
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 5), gridspec_kw={'height_ratios': [3, 1]})

    # Top panel: Var_step comparison (log scale)
    ax1.bar(x - width/2, emp_var, width, label='Empirical', color='#2196F3', alpha=0.8)
    ax1.bar(x + width/2, model_var, width, label='Model', color='#FF5722', alpha=0.8)

    ax1.set_ylabel('Var_step (µs²)')
    ax1.set_yscale('log')
    ax1.set_title('Per-Step Variance: Empirical vs Theory-Derived Model')
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7)
    ax1.legend(loc='upper right')
    ax1.axhline(y=0.01, color='gray', linestyle=':', alpha=0.5)

    # Annotate variance ratio (emp/model; model-over = ratio < 1)
    for i, r in enumerate(completed):
        ratio = r['var_ratio']
        if ratio == float('inf'):
            txt = '∞'
            over_or_under = 'under'
        elif ratio == 0:
            txt = '0 (model over)'
            over_or_under = 'over'
        elif ratio >= 100:
            txt = f'{1/ratio:.0f}× under' if ratio > 1 else f'{ratio:.0f}× over'
            over_or_under = 'under' if ratio > 1 else 'over'
        elif ratio >= 1:
            txt = f'{1/ratio:.1f}× under' if ratio > 1 else f'{ratio:.1f}× over'
            over_or_under = 'under' if ratio > 1 else 'over'
        else:
            # ratio < 1 → model overestimates
            txt = f'{1/max(ratio,1e-9):.1f}× over'
            over_or_under = 'over'
        color = 'red' if over_or_under == 'over' and (1/max(ratio,1e-9) > 5) else \
                'red' if over_or_under == 'under' and ratio > 5 else 'green'
        ax1.annotate(txt, (x[i], max(emp_var[i], model_var[i]) * 1.3),
                     ha='center', fontsize=6, color=color, fontweight='bold')

    # Bottom panel: sample count
    colors = ['#4CAF50' if n >= 50 else '#FF9800' if n >= 10 else '#F44336' for n in n_samples]
    ax2.bar(x, n_samples, color=colors, alpha=0.8)
    ax2.set_ylabel('Samples')
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7)
    ax2.axhline(y=30, color='gray', linestyle='--', alpha=0.5)

    # Add censored config list
    censor_text = f"Censored (timeout): {len(censored)} configs\n" + \
                  "\n".join(f"  • {censored_label(c)}" for c in censored)
    ax2.text(0.98, 0.95, censor_text, transform=ax2.transAxes,
             fontsize=5, va='top', ha='right',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8))

    plt.tight_layout()
    plt.savefig(FIG_PATH, dpi=300, bbox_inches='tight')
    print(f"Figure saved to {FIG_PATH}")


if __name__ == '__main__':
    main()
