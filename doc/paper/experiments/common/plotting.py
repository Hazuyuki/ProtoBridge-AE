#!/usr/bin/env python3
"""Common plotting utilities for experiment figures.

Provides consistent style, size formatters, and figure saving.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# Consistent style
COLORS = {
    'nccl': '#2563eb',
    'ns3': '#dc2626',
    'baseline': '#6b7280',
    'surrogate': '#10b981',
    'ub': '#8b5cf6',
    'ualink': '#f59e0b',
    'ring': '#3b82f6',
    'tree': '#10b981',
    'nvls': '#f59e0b',
    'collnetdirect': '#8b5cf6',
    'fullmesh': '#ef4444',
}

FIGURE_DPI = 150


def size_formatter(x, pos):
    """Format byte sizes on axis labels."""
    if x >= 1024**3:
        return f'{x/1024**3:.0f}GB'
    elif x >= 1024**2:
        return f'{x/1024**2:.0f}MB'
    elif x >= 1024:
        return f'{x/1024:.0f}KB'
    return f'{int(x)}B'


def save_figure(fig, path, dpi=FIGURE_DPI):
    """Save figure to path."""
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def loglog_comparison(sizes, ref_vals, sim_vals, errors, title, ref_label, sim_label,
                      ref_color='nccl', sim_color='ns3'):
    """Create a log-log comparison plot with error annotations."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.loglog(sizes, ref_vals, 'o-', label=ref_label, color=COLORS[ref_color],
              linewidth=2, markersize=5)
    ax.loglog(sizes, sim_vals, 's--', label=sim_label, color=COLORS[sim_color],
              linewidth=2, markersize=5)

    for i, s in enumerate(sizes):
        ax.annotate(f'{errors[i]:.0f}%', (s, sim_vals[i]),
                    textcoords='offset points', xytext=(8, -4), fontsize=6.5, color='#666')

    ax.set_xlabel('Data Size (bytes)')
    ax.set_ylabel('Latency (µs)')
    ax.set_title(title, fontsize=11)
    ax.legend(loc='upper left')

    secax = ax.secondary_xaxis('top', functions=(lambda x: x, lambda x: x))
    secax.xaxis.set_major_formatter(mticker.FuncFormatter(size_formatter))
    ax.grid(True, alpha=0.3, which='both')

    return fig


def heatmap(data, x_labels, y_labels, title, xlabel, ylabel, cmap='RdYlGn_r',
            annotate=True, fmt='.1f'):
    """Create a heatmap figure."""
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(data, cmap=cmap, aspect='auto')

    ax.set_xticks(range(len(x_labels)))
    ax.set_xticklabels(x_labels, rotation=45, ha='right')
    ax.set_yticks(range(len(y_labels)))
    ax.set_yticklabels(y_labels)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    fig.colorbar(im, ax=ax)

    if annotate:
        for i in range(len(y_labels)):
            for j in range(len(x_labels)):
                val = data[i][j]
                if val is not None and not np.isnan(val):
                    ax.text(j, i, f'{val:{fmt}}', ha='center', va='center',
                            fontsize=7, color='black' if val < 50 else 'white')

    return fig
