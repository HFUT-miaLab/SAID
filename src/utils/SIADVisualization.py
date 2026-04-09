"""
SIADVisualization for Binary EGFR Mutation Classification
Adapted from 3-class version for Wild Type (0) vs EGFR Mutant (1) prediction

Key Features:
1. Binary classification support (t-test instead of ANOVA)
2. Cohen's d effect size (instead of eta-squared)
3. Corrected interface to match model's actual return format
4. Pathological interpretation with clinical context
5. Directed edge analysis (unique to SAID framework)

Statistical Validity:
- Uses Welch's t-test (robust to unequal variances)
- Cohen's d for standardized effect sizes
- Bonferroni/FDR corrections available for multiple comparisons
- Non-parametric alternatives (Mann-Whitney U) for robustness

Interpretability Value:
- Identifies discriminative tissue interactions
- Reveals tumor microenvironment patterns
- Supports hypothesis generation for EGFR biology
- Provides quantitative evidence for pathological insights
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from scipy.stats import ttest_ind, mannwhitneyu
from scipy.stats import false_discovery_control
import os
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import warnings

warnings.filterwarnings('ignore')


class SIADVisualizer:
    """
    Visualization tool for Binary EGFR Mutation Analysis using SAID Framework
    
    The SAID framework models WSI as a
    directed heterogeneous graph where:
    - Nodes: Tissue patches (Tumor, Immune, Stroma, Normal, Necrotic)
    - Directed Edges: Spatial relationships between heterogeneous regions
    - Meta-paths: Specific interaction patterns (e.g., Tumor→Immune)
    
    This visualizer analyzes attention weights to understand which tissue
    interactions are discriminative for EGFR mutation prediction.
    
    For EGFR mutation prediction:
    - Label 0: Wild Type (no EGFR mutation)
    - Label 1: EGFR Mutant
    
    Clinical Context:
    - EGFR mutations occur in ~15% of lung adenocarcinomas (higher in Asian populations)
    - Associated with specific histological patterns and TME characteristics
    - Important for targeted therapy decisions (EGFR-TKIs)
    """

    def __init__(self, metadata, class_names=None):
        """
        Initialize visualizer
        
        Args:
            metadata: Tuple of (node_types, edge_types) from config
            class_names: Optional custom class names, default ['Wild Type', 'EGFR Mutant']
        """
        self.metadata = metadata
        self.class_names = class_names or ['Wild Type', 'EGFR Mutant']
        self.num_classes = 2
        
        # Key pathological interactions to highlight
        self.key_pathological_interactions = {
            ('Tumor', 'inter', 'Immune'): 'Tumor-immune crosstalk (immunotherapy relevance)',
            ('Immune', 'inter', 'Tumor'): 'Immune response to tumor (TIL infiltration)',
            ('Tumor', 'inter', 'Stroma'): 'Tumor-stroma interaction (desmoplasia)',
            ('Stroma', 'inter', 'Tumor'): 'Stromal support of tumor',
            ('Tumor', 'inter', 'Necrotic'): 'Tumor-necrosis boundary (hypoxia)',
            ('Tumor', 'intra', 'Tumor'): 'Tumor heterogeneity/cohesion',
            ('Immune', 'intra', 'Immune'): 'Immune clustering (tertiary lymphoid structures)',
        }

        # Set consistent style
        plt.style.use('seaborn-v0_8-whitegrid')
        self.colors = {
            'wild_type': '#2E86AB',      # Blue for wild type
            'mutant': '#E94F37',          # Red for EGFR mutant
            'inter': '#1B998B',           # Teal for inter-tissue
            'intra': '#FF9F1C',           # Orange for intra-tissue
            'significant': '#D62828',     # Red for significant
            'non_significant': '#8D99AE'  # Gray for non-significant
        }
        
        # Statistical thresholds
        self.alpha = 0.05  # Significance level
        self.effect_thresholds = {
            'small': 0.2,
            'medium': 0.5,
            'large': 0.8
        }

    def process_batch(self, meta_data_list, output_dir, true_labels=None, pred_labels=None):
        """
        Process dataset and generate visualization results
        
        Args:
            meta_data_list: List of tuples (slide_id, attention_weights, label, [prediction])
                - attention_weights: List of (meta_path_key, weight) tuples
                  from model's compute_class_conditional_attention
            output_dir: Output directory for saving visualizations
            true_labels: True labels for evaluation metrics
            pred_labels: Predicted labels for evaluation metrics
        """
        os.makedirs(output_dir, exist_ok=True)

        # Collect all sample meta-path weights
        results = self._collect_meta_path_weights(meta_data_list)

        print(f"Collected data from {len(results['sample_ids'])} samples")
        print(f"  - Wild Type samples: {sum(1 for l in results['labels'] if l == 0)}")
        print(f"  - EGFR Mutant samples: {sum(1 for l in results['labels'] if l == 1)}")
        print(f"Found {len(results['meta_path_weights'])} unique meta-paths")
        
        # Generate visualizations
        print("\nGenerating visualization outputs...")

        print("Creating statistical significance table...")
        self.create_significance_table(results, output_dir)

        print(f"\n✓ All visualizations saved to {output_dir}")

    def _collect_meta_path_weights(self, meta_data_list):
        """
        Collect meta-path weights from all samples
        
        Handles the actual model output format:
        - attention_weights is a list of (meta_path_key, weight) tuples
        """
        results = {
            'sample_ids': [],
            'labels': [],
            'predictions': [],
            'meta_path_weights': {},  # {mp_key: [weights for all samples]}
        }

        # First pass: collect all unique meta-paths
        all_meta_paths = set()
        for item in meta_data_list:
            # Handle both 3-tuple and 4-tuple formats
            if len(item) == 3:
                slide_id, attention_weights, label = item
                pred = None
            else:
                slide_id, attention_weights, label, pred = item
            
            # attention_weights is a list of (mp_type, weight) tuples
            if isinstance(attention_weights, list):
                for mp_key, weight in attention_weights:
                    all_meta_paths.add(self._normalize_mp_key(mp_key))
            elif isinstance(attention_weights, dict):
                # Handle dict format if present (legacy support)
                for class_key, mp_list in attention_weights.items():
                    if isinstance(mp_list, list):
                        for mp_key, weight in mp_list:
                            all_meta_paths.add(self._normalize_mp_key(mp_key))

        # Initialize storage
        for mp_key in all_meta_paths:
            results['meta_path_weights'][mp_key] = []

        # Second pass: collect weights
        for item in meta_data_list:
            if len(item) == 3:
                slide_id, attention_weights, label = item
                pred = None
            else:
                slide_id, attention_weights, label, pred = item
            
            results['sample_ids'].append(slide_id)
            results['labels'].append(int(label) if hasattr(label, 'item') else int(label))
            results['predictions'].append(pred)

            # Build weight dict for this sample
            sample_weights = {}
            if isinstance(attention_weights, list):
                for mp_key, weight in attention_weights:
                    normalized_key = self._normalize_mp_key(mp_key)
                    w = float(weight) if hasattr(weight, 'item') else float(weight)
                    sample_weights[normalized_key] = w
            elif isinstance(attention_weights, dict):
                # Use first available class view or merge
                for class_key, mp_list in attention_weights.items():
                    if isinstance(mp_list, list):
                        for mp_key, weight in mp_list:
                            normalized_key = self._normalize_mp_key(mp_key)
                            sample_weights[normalized_key] = float(weight)
                        break  # Use first class view

            # Fill in weights for this sample
            for mp_key in all_meta_paths:
                weight = sample_weights.get(mp_key, 0.0)
                results['meta_path_weights'][mp_key].append(weight)

        return results

    def _normalize_mp_key(self, mp_key):
        """Normalize meta-path key to consistent format"""
        if isinstance(mp_key, tuple):
            return f"{mp_key[0]}__{mp_key[1]}__{mp_key[2]}"
        return mp_key.replace('→', '__').replace('-', '__')

    def _mp_to_display(self, mp_key):
        """Convert meta-path key to display format"""
        return mp_key.replace('__', ' → ')

    def _get_path_type(self, mp_key):
        """Determine if path is inter or intra"""
        if 'inter' in mp_key.lower():
            return 'inter'
        elif 'intra' in mp_key.lower():
            return 'intra'
        return 'unknown'
    
    def _get_source_target(self, mp_key):
        """Extract source and target tissue types from meta-path key"""
        parts = mp_key.split('__')
        if len(parts) >= 3:
            return parts[0], parts[2]
        return None, None

    def _calculate_cohens_d(self, group1, group2):
        """
        Calculate Cohen's d effect size for two groups
        
        Interpretation:
        - |d| < 0.2: Negligible
        - 0.2 ≤ |d| < 0.5: Small
        - 0.5 ≤ |d| < 0.8: Medium
        - |d| ≥ 0.8: Large
        """
        n1, n2 = len(group1), len(group2)
        if n1 < 2 or n2 < 2:
            return 0.0
            
        var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
        
        # Pooled standard deviation
        pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
        
        if pooled_std == 0:
            return 0.0
        
        return (np.mean(group1) - np.mean(group2)) / pooled_std

    def create_significance_table(self, data, output_dir):
        """
        Create statistical significance analysis table using t-test for binary classification
        
        Statistical Methods:
        - Welch's t-test: Robust to unequal variances between groups
        - Mann-Whitney U: Non-parametric alternative for non-normal distributions
        - Cohen's d: Standardized effect size for interpretability
        - FDR correction: Controls false discovery rate for multiple comparisons
        """
        results = []

        for mp_key, weights in data['meta_path_weights'].items():
            if not weights or all(w == 0 for w in weights):
                continue

            # Group by mutation status (binary)
            wild_weights = [w for w, l in zip(weights, data['labels']) if l == 0]
            mutant_weights = [w for w, l in zip(weights, data['labels']) if l == 1]

            if len(wild_weights) < 2 or len(mutant_weights) < 2:
                continue

            # Welch's t-test (does not assume equal variances)
            t_stat, p_val = ttest_ind(wild_weights, mutant_weights, equal_var=False)
            
            # Mann-Whitney U test (non-parametric alternative)
            try:
                _, p_val_mw = mannwhitneyu(wild_weights, mutant_weights, alternative='two-sided')
            except:
                p_val_mw = 1.0

            # Cohen's d effect size
            cohens_d = self._calculate_cohens_d(wild_weights, mutant_weights)

            # Determine path type
            path_type = self._get_path_type(mp_key)

            # Direction of effect
            direction = 'Mutant↑' if np.mean(mutant_weights) > np.mean(wild_weights) else 'Wild↑'

            results.append({
                'MetaPath': self._mp_to_display(mp_key),
                'MetaPath_Key': mp_key,
                'Type': path_type,
                't_stat': t_stat,
                'P_value': p_val,
                'P_MW': p_val_mw,
                'Cohen_d': cohens_d,
                'Wild_Mean': np.mean(wild_weights),
                'Wild_Std': np.std(wild_weights),
                'Mutant_Mean': np.mean(mutant_weights),
                'Mutant_Std': np.std(mutant_weights),
                'Direction': direction,
                'Effect_Size': 'Large' if abs(cohens_d) >= 0.8 else 'Medium' if abs(cohens_d) >= 0.5 else 'Small' if abs(cohens_d) >= 0.2 else 'Negligible'
            })

        # Create DataFrame
        df = pd.DataFrame(results)
        
        if len(df) == 0:
            print("Warning: No valid meta-paths for statistical analysis")
            return df
        
        # Apply FDR correction for multiple comparisons
        df['P_FDR'] = false_discovery_control(df['P_value'].values)
        
        # Significance markers
        df['Significant'] = df['P_value'].apply(
            lambda p: '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
        )
        df['Significant_FDR'] = df['P_FDR'].apply(
            lambda p: '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
        )
        
        # Sort by absolute effect size
        df['abs_d'] = df['Cohen_d'].abs()
        df = df.sort_values('abs_d', ascending=False).drop(columns=['abs_d'])

        # Save full CSV
        df.to_csv(f"{output_dir}/statistical_significance_all_paths.csv", index=False)

        # Create table visualization (top 20)
        self._create_significance_table_figure(df, output_dir)

        return df

    def _create_significance_table_figure(self, df, output_dir):
        """Create visual table of significance results"""
        fig, ax = plt.subplots(figsize=(18, 14))
        ax.axis('tight')
        ax.axis('off')

        # Prepare table data (top 20)
        table_df = df.head(20)
        cell_data = []
        for _, row in table_df.iterrows():
            path_display = row['MetaPath'][:28] + '...' if len(row['MetaPath']) > 28 else row['MetaPath']
            cell_data.append([
                path_display,
                row['Type'],
                f"{row['t_stat']:.2f}",
                f"{row['P_value']:.2e}" if row['P_value'] < 0.01 else f"{row['P_value']:.4f}",
                f"{row['P_FDR']:.3f}",
                f"{row['Cohen_d']:.3f}",
                f"{row['Wild_Mean']:.4f}",
                f"{row['Mutant_Mean']:.4f}",
                row['Direction'],
                row['Significant']
            ])

        table = ax.table(
            cellText=cell_data,
            colLabels=['Meta-Path', 'Type', 't-stat', 'P-value', 'P(FDR)', "Cohen's d", 
                      'Wild Type', 'Mutant', 'Direction', 'Sig.'],
            cellLoc='center',
            loc='center',
            colWidths=[0.20, 0.05, 0.07, 0.09, 0.07, 0.08, 0.09, 0.09, 0.07, 0.05]
        )

        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1, 2.2)

        # Color coding
        for i in range(len(table_df)):
            row = table_df.iloc[i]
            # Background by significance
            if row['Significant'] == '***':
                bg_color = '#FFE6E6'
            elif row['Significant'] == '**':
                bg_color = '#FFF0E6'
            elif row['Significant'] == '*':
                bg_color = '#FFFCE6'
            else:
                bg_color = '#FFFFFF'

            for j in range(10):
                table[(i + 1, j)].set_facecolor(bg_color)

            # Type highlighting
            if row['Type'] == 'inter':
                table[(i + 1, 1)].set_text_props(weight='bold', color=self.colors['inter'])
            else:
                table[(i + 1, 1)].set_text_props(weight='bold', color=self.colors['intra'])

        # Header styling
        for j in range(10):
            table[(0, j)].set_facecolor('#2E86AB')
            table[(0, j)].set_text_props(weight='bold', color='white')

        # Summary
        total_paths = len(df)
        sig_paths = len(df[df['P_value'] < 0.05])
        sig_fdr = len(df[df['P_FDR'] < 0.05])
        large_effect = len(df[df['Cohen_d'].abs() > 0.8])
        
        summary = (f'Total: {total_paths} paths | Significant (p<0.05): {sig_paths} | '
                  f'Significant (FDR<0.05): {sig_fdr} | Large Effect (|d|>0.8): {large_effect}')

        plt.title(
            f'Statistical Significance: Meta-Path Attention in EGFR Mutation Prediction\n'
            f'(Wild Type vs EGFR Mutant, Welch\'s t-test with FDR correction)\n{summary}',
            fontsize=11, fontweight='bold', pad=20
        )
        plt.tight_layout()
        plt.savefig(f"{output_dir}/significance_table.png", dpi=300, bbox_inches='tight')
        plt.close()


def visualize_egfr_results(meta_data_list, output_dir, metadata, true_labels=None, pred_labels=None):
    visualizer = SIADVisualizer(metadata)
    visualizer.process_batch(
        meta_data_list,
        output_dir=output_dir,
        true_labels=true_labels,
        pred_labels=pred_labels
    )
