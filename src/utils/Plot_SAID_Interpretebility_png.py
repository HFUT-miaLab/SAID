"""
Interpretability Figure Generator for SAID Model

This module generates visualizations showing meta-path effect sizes (Cohen's d)
for interpreting the SAID model's learned patterns.

Features:
- Displays meta-paths with |Cohen's d| > threshold and P_FDR < significance level
- X-axis shows actual Cohen's d values (not absolute values)
- Positive values (blue, right): Higher in Wild-type samples
- Negative values (red, left): Higher in Mutant samples
- Values displayed on bars for clarity
- Reference lines mark effect size thresholds

Usage:
    python Plot_SAID_Interpretebility_png.py --csv_path <path_to_csv>
    
    If --csv_path is not provided, it uses the default path.
"""

import argparse
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
import matplotlib

# Set global font configuration for English text
matplotlib.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif']
matplotlib.rcParams['axes.unicode_minus'] = False


def simplify_path(path):
    """
    Simplify meta-path names for display in figures.
    
    Converts full meta-path notation to compact form:
    - Inter-class: 'Tumor -> inter -> Immune' becomes 'Tumor->Immune'
    - Intra-class: 'Tumor -> intra -> Tumor' becomes 'Tumor<->Tumor'
    
    Args:
        path: Full meta-path string (e.g., 'Tumor → inter → Immune')
        
    Returns:
        Simplified meta-path string for visualization
    """
    parts = path.split(' → ')
    if len(parts) == 3:
        src, rel, tgt = parts
        if 'inter' in rel:
            return f"{src}→{tgt}"
        else:
            # Intra-class edges use bidirectional arrow
            return f"{src}↔{src}"
    return path


def create_interpretability_figure(csv_path, output_path='fig_interpretability.png',
                                    effect_threshold=0.2, p_threshold=0.05, dpi=800):
    """
    Create the interpretability figure showing meta-path effect sizes.
    
    This function generates a horizontal bar chart displaying Cohen's d values
    for significant meta-paths. Positive values indicate higher expression in
    Wild-type samples, while negative values indicate higher expression in
    Mutant samples.

    Args:
        csv_path: Path to the CSV file containing statistical analysis results
        output_path: Path for the output figure (default: 'fig_interpretability.png')
        effect_threshold: Minimum |Cohen's d| for inclusion (default: 0.2)
        p_threshold: Maximum P_FDR for inclusion (default: 0.05)
        dpi: Resolution for output figure (default: 800)
    """
    # Load data from CSV
    df = pd.read_csv(csv_path)

    # Validate required columns exist
    required_cols = ['MetaPath', 'Cohen_d']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' not found in CSV. Available columns: {df.columns.tolist()}")

    # Calculate absolute Cohen's d for filtering
    df['Abs_Cohen_d'] = df['Cohen_d'].abs()
    filtered_df = df[df['Abs_Cohen_d'] > effect_threshold].copy()

    # Filter by p-value if column exists
    if 'P_FDR' in df.columns:
        filtered_df = filtered_df[filtered_df['P_FDR'] < p_threshold]
    elif 'p_value_fdr' in df.columns:
        filtered_df = filtered_df[filtered_df['p_value_fdr'] < p_threshold]

    if len(filtered_df) == 0:
        print(f"Warning: No meta-paths found with |Cohen's d| > {effect_threshold}")
        print(f"Effect sizes in data: min={df['Abs_Cohen_d'].min():.3f}, max={df['Abs_Cohen_d'].max():.3f}")
        return

    # Sort by actual Cohen's d for visual grouping (negative to positive)
    filtered_df = filtered_df.sort_values('Cohen_d', ascending=True)

    # Prepare data for plotting
    meta_paths = [simplify_path(p) for p in filtered_df['MetaPath'].values]
    effect_sizes = filtered_df['Cohen_d'].values  # Use actual values, not absolute

    # Color coding: blue for positive d (Wild-type higher), red for negative d (Mutant higher)
    colors = ['#C0392B' if d < 0 else '#2980B9' for d in effect_sizes]

    # === Create figure ===
    fig, ax = plt.subplots(figsize=(4.5, 3.0))  # Slightly wider to accommodate bidirectional bars

    y_pos = np.arange(len(meta_paths))
    bars = ax.barh(y_pos, effect_sizes, color=colors,
                   edgecolor='white', linewidth=0.3, height=0.65)

    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, effect_sizes)):
        # Position label outside the bar
        label_x = val + 0.03 if val >= 0 else val - 0.03
        ha = 'left' if val >= 0 else 'right'
        ax.text(label_x, i, f'{val:.3f}', va='center', ha=ha,
                fontsize=5.5, color='black', fontweight='normal')

    # Y-axis: meta-path labels
    ax.set_yticks(y_pos)
    ax.set_yticklabels(meta_paths, fontsize=6.5)

    # X-axis label
    ax.set_xlabel("Cohen's d", fontsize=8)

    # Set symmetric x-axis limits centered at 0
    max_abs = max(abs(effect_sizes.min()), abs(effect_sizes.max()))
    x_limit = max_abs * 1.3  # Add margin for labels
    ax.set_xlim(-x_limit, x_limit)

    # Add vertical line at x=0 as reference
    ax.axvline(x=0, color='black', linewidth=0.8, linestyle='-')

    # Reference lines for effect size thresholds (both positive and negative)
    # Uncomment to show threshold lines
    # for threshold in [0.2, 0.5, 0.8]:
    #     ax.axvline(x=threshold, color='gray', linewidth=0.4, linestyle=':', alpha=0.6)
    #     ax.axvline(x=-threshold, color='gray', linewidth=0.4, linestyle=':', alpha=0.6)

    # Threshold labels (only on positive side for clarity)
    # Uncomment to show threshold labels
    # label_y = len(meta_paths) - 0.3
    # ax.text(0.2, label_y, 'Small', fontsize=5, color='gray', ha='center', style='italic')
    # ax.text(0.5, label_y, 'Medium', fontsize=5, color='gray', ha='center', style='italic')
    # ax.text(0.8, label_y, 'Large', fontsize=5, color='gray', ha='center', style='italic')

    # Legend with English labels
    legend_elements = [
        Patch(facecolor='#2980B9', edgecolor='white', label='Higher in Wild-type'),
        Patch(facecolor='#C0392B', edgecolor='white', label='Higher in Mutant')
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=6,
              framealpha=0.95, handlelength=1, handleheight=0.7, borderpad=0.3)

    # Clean up spines for publication-quality figure
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(0.5)
    ax.spines['bottom'].set_linewidth(0.5)

    ax.tick_params(axis='x', labelsize=7)
    ax.tick_params(axis='y', labelsize=6.5)

    plt.tight_layout()

    # Save figure in PNG format
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')

    # Also save PDF version for vector graphics
    pdf_path = output_path.rsplit('.', 1)[0] + '.pdf'
    plt.savefig(pdf_path, dpi=300, bbox_inches='tight')

    plt.close()

    print(f"Figure saved to {output_path} and {pdf_path}")
    print(f"Number of meta-paths shown: {len(filtered_df)}")
    print(f"Effect size range: [{effect_sizes.min():.3f}, {effect_sizes.max():.3f}]")

    # Print summary table
    print("\nMeta-path Effect Sizes (Cohen's d):")
    print("-" * 50)
    for mp, d in zip(meta_paths, effect_sizes):
        direction = "Wild-type ↑" if d > 0 else "Mutant ↑"
        size_category = "Small" if abs(d) < 0.5 else ("Medium" if abs(d) < 0.8 else "Large")
        print(f"  {mp:20s}: d = {d:+.3f} ({direction}, {size_category})")


def main():
    """
    Main function to parse arguments and generate interpretability figure.
    """
    parser = argparse.ArgumentParser(
        description='Generate interpretability figure for SAID model'
    )
    parser.add_argument(
        '--csv_path',
        type=str,
        default='../results/analysis/statistical_significance_all_paths.csv',
        help='Path to the CSV file containing statistical analysis results'
    )
    parser.add_argument(
        '--output_path',
        type=str,
        default='fig_interpretability.png',
        help='Path for the output figure (default: fig_interpretability.png)'
    )
    parser.add_argument(
        '--effect_threshold',
        type=float,
        default=0.2,
        help='Minimum |Cohen\'s d| for inclusion (default: 0.2)'
    )
    parser.add_argument(
        '--p_threshold',
        type=float,
        default=0.05,
        help='Maximum P_FDR for inclusion (default: 0.05)'
    )
    parser.add_argument(
        '--dpi',
        type=int,
        default=800,
        help='Resolution for output figure (default: 800)'
    )

    args = parser.parse_args()

    create_interpretability_figure(
        csv_path=args.csv_path,
        output_path=args.output_path,
        effect_threshold=args.effect_threshold,
        p_threshold=args.p_threshold,
        dpi=args.dpi
    )


if __name__ == '__main__':
    main()
