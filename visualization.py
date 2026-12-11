"""
Visualization Module
Generates publication-quality figures for unsupervised clustering,
PCA feature spaces, geospatial risk zoning, and carrying-capacity validation.
"""

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from src.clustering import RISK_TIER_ORDER

# Color palette mapped strictly to risk severity
TIER_COLORS = {
    'Tier 1 (Red Zone)': '#d62728',     # Crimson Red
    'Tier 2 (Orange Zone)': '#ff7f0e',  # Amber Orange
    'Tier 3 (Yellow Zone)': '#bcbd22',  # Olive Yellow
    'Tier 4 (Green Zone)': '#2ca02c'    # Emerald Green
}

def setup_style():
    sns.set_theme(style="whitegrid", font="sans-serif")
    plt.rcParams.update({
        'font.size': 11,
        'axes.labelsize': 12,
        'axes.titlesize': 14,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'figure.titlesize': 15,
        'figure.dpi': 300
    })

def plot_optimal_k_metrics(eval_df: pd.DataFrame, output_dir: str = "reports/figures") -> str:
    """Generates dual-axis plot for Elbow Method and Silhouette Analysis."""
    setup_style()
    os.makedirs(output_dir, exist_ok=True)
    
    fig, ax1 = plt.subplots(figsize=(9, 5))
    
    color1 = '#1f77b4'
    ax1.set_xlabel('Number of Clusters (k)', fontweight='bold')
    ax1.set_ylabel('Inertia (Within-Cluster Sum of Squares)', color=color1, fontweight='bold')
    line1 = ax1.plot(eval_df['k'], eval_df['inertia_wcss'], marker='o', linewidth=2.5, color=color1, label='Inertia (WCSS)')
    ax1.tick_params(axis='y', labelcolor=color1)
    
    # Highlight optimal k=4 with vertical dashed line
    ax1.axvline(x=4, color='crimson', linestyle='--', linewidth=1.8, label='Optimal k=4 (NDMA Zoning)')
    
    ax2 = ax1.twinx()
    color2 = '#2ca02c'
    ax2.set_ylabel('Silhouette Score', color=color2, fontweight='bold')
    line2 = ax2.plot(eval_df['k'], eval_df['silhouette_score'], marker='s', linewidth=2.5, color=color2, label='Silhouette Score')
    ax2.tick_params(axis='y', labelcolor=color2)
    
    lines = line1 + line2 + [plt.Line2D([0], [0], color='crimson', linestyle='--', linewidth=1.8, label='Selected k=4')]
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='center right', frameon=True)
    
    plt.title("Optimal Cluster Determination: Elbow Curve & Silhouette Analysis", fontweight='bold', pad=15)
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, "01_optimal_k_elbow_silhouette.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    return save_path

def plot_pca_cluster_space(df: pd.DataFrame, output_dir: str = "reports/figures") -> str:
    """Plots habitations projected onto first two Principal Components."""
    setup_style()
    os.makedirs(output_dir, exist_ok=True)
    
    plt.figure(figsize=(10, 7))
    for tier in RISK_TIER_ORDER:
        sub = df[df['predicted_risk_tier'] == tier]
        plt.scatter(
            sub['PCA_1'], sub['PCA_2'],
            c=TIER_COLORS[tier],
            label=f"{tier} (n={len(sub)})",
            alpha=0.75,
            edgecolors='none',
            s=45
        )
        
    plt.xlabel("Principal Component 1 (Hazard Exposure & Population Stress Axis)", fontweight='bold')
    plt.ylabel("Principal Component 2 (Infrastructure Coping Capacity Axis)", fontweight='bold')
    plt.title("Habitation Segmentation in Latent PCA Space across Red-Zone Risk Tiers", fontweight='bold', pad=15)
    plt.legend(frameon=True, facecolor='white', framealpha=0.9)
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, "02_pca_cluster_space.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    return save_path

def plot_geospatial_risk_distribution(df: pd.DataFrame, output_dir: str = "reports/figures") -> str:
    """Simulated geospatial map showing habitations colored by Risk Tier."""
    setup_style()
    os.makedirs(output_dir, exist_ok=True)
    
    plt.figure(figsize=(11, 8))
    for tier in RISK_TIER_ORDER:
        sub = df[df['predicted_risk_tier'] == tier]
        plt.scatter(
            sub['longitude'], sub['latitude'],
            c=TIER_COLORS[tier],
            label=tier,
            alpha=0.82,
            edgecolors='black',
            linewidths=0.4,
            s=np.clip(sub['population_density_per_sqkm'] / 180, 20, 220)
        )
        
    plt.xlabel("Longitude (°E)", fontweight='bold')
    plt.ylabel("Latitude (°N)", fontweight='bold')
    plt.title("Spatial Habitation Vulnerability Map: Unsupervised Red-Zone Risk Tiers", fontweight='bold', pad=15)
    
    # Legend for tiers and marker size note
    leg = plt.legend(title="Risk Tier (Bubble Size ~ Population Density)", loc='upper left', frameon=True)
    leg.get_title().set_fontweight('bold')
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, "03_geospatial_risk_tiers_map.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    return save_path

def plot_confusion_matrix_heatmap(cm_df: pd.DataFrame, output_dir: str = "reports/figures") -> str:
    """Plots annotated confusion matrix heatmap comparing ML Tiers vs Authority Assessment."""
    setup_style()
    os.makedirs(output_dir, exist_ok=True)
    
    plt.figure(figsize=(9, 7))
    sns.heatmap(
        cm_df,
        annot=True,
        fmt='d',
        cmap='YlOrRd',
        cbar=True,
        square=True,
        linewidths=1.2,
        linecolor='white'
    )
    plt.xlabel("Predicted Unsupervised Tier (K-Means++)", fontweight='bold', labelpad=10)
    plt.ylabel("Disaster Authority Ground-Truth Assessment", fontweight='bold', labelpad=10)
    plt.title("Validation Matrix: K-Means Risk Tiers vs Authority Benchmarks", fontweight='bold', pad=15)
    plt.xticks(rotation=20, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, "04_confusion_matrix_validation.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    return save_path

def plot_carrying_capacity_distribution(df: pd.DataFrame, output_dir: str = "reports/figures") -> str:
    """Plots carrying-capacity score distribution across predicted tiers."""
    setup_style()
    os.makedirs(output_dir, exist_ok=True)
    
    plt.figure(figsize=(9, 6))
    palette = [TIER_COLORS[t] for t in RISK_TIER_ORDER]
    
    ax = sns.boxplot(
        x='predicted_risk_tier',
        y='authority_carrying_capacity_score',
        data=df,
        order=RISK_TIER_ORDER,
        hue='predicted_risk_tier',
        legend=False,
        palette=palette,
        boxprops=dict(alpha=0.85)
    )
    sns.stripplot(
        x='predicted_risk_tier',
        y='authority_carrying_capacity_score',
        data=df,
        order=RISK_TIER_ORDER,
        color='black',
        alpha=0.25,
        jitter=0.2,
        size=4
    )
    
    # Critical Carrying-Capacity threshold lines
    plt.axhline(y=46.5, color='red', linestyle='--', linewidth=1.8, label='Critical Deficit Threshold (<46.5)')
    plt.axhline(y=52.5, color='orange', linestyle=':', linewidth=1.5, label='Constrained Capacity Threshold (<52.5)')
    
    plt.xlabel("Predicted Unsupervised Risk Tier", fontweight='bold')
    plt.ylabel("Disaster Authority Carrying-Capacity Score (0-100)", fontweight='bold')
    plt.title("Carrying-Capacity Stress Validation Across Predicted Risk Tiers", fontweight='bold', pad=15)
    plt.legend(loc='lower right', frameon=True)
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, "05_carrying_capacity_stress_boxplot.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    return save_path

def plot_cluster_centroid_comparison(profile_summary: pd.DataFrame, output_dir: str = "reports/figures") -> str:
    """Bar chart contrasting Red-Zone (Tier 1) vs Green-Zone (Tier 4) feature profiles."""
    setup_style()
    os.makedirs(output_dir, exist_ok=True)
    
    key_features = [
        ('flood_susceptibility_index', 'Flood Susceptibility (0-1)'),
        ('landslide_hazard_score', 'Landslide Hazard (0-1)'),
        ('cyclone_surge_risk', 'Cyclone Surge Risk (0-1)'),
        ('informal_kutcha_housing_ratio', 'Informal Housing Ratio'),
        ('all_weather_road_connectivity_pct', 'Paved Road Connect (%)'),
        ('emergency_response_time_minutes', 'EMS Response Time (min)'),
        ('authority_carrying_capacity_score', 'Authority Capacity Score')
    ]
    
    labels = [k[1] for k in key_features]
    tier1_vals = [profile_summary.loc['Tier 1 (Red Zone)', k[0]] for k in key_features]
    tier4_vals = [profile_summary.loc['Tier 4 (Green Zone)', k[0]] for k in key_features]
    
    x = np.arange(len(labels))
    width = 0.38
    
    fig, ax = plt.subplots(figsize=(12, 6))
    rects1 = ax.bar(x - width/2, tier1_vals, width, label='Tier 1 (Red Zone - Critical)', color=TIER_COLORS['Tier 1 (Red Zone)'], alpha=0.9)
    rects2 = ax.bar(x + width/2, tier4_vals, width, label='Tier 4 (Green Zone - Resilient)', color=TIER_COLORS['Tier 4 (Green Zone)'], alpha=0.9)
    
    ax.set_ylabel('Mean Metric Value', fontweight='bold')
    ax.set_title('Feature Contrasts: Critical Red-Zone vs Resilient Green-Zone Habitations', fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha='right', fontweight='bold')
    ax.legend(frameon=True)
    
    # Add values on top of bars
    for rect in rects1:
        h = rect.get_height()
        ax.annotate(f'{h:.1f}', xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3),
                    textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold')
    for rect in rects2:
        h = rect.get_height()
        ax.annotate(f'{h:.1f}', xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3),
                    textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold')
                    
    plt.tight_layout()
    save_path = os.path.join(output_dir, "06_red_vs_green_feature_profiles.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    return save_path

def generate_all_visualizations(clustered_csv: str = "data/processed/habitations_clustered.csv",
                                eval_csv: str = "data/processed/optimal_k_evaluation.csv",
                                cm_csv: str = "data/processed/validation_confusion_matrix.csv",
                                profile_csv: str = "data/processed/risk_tier_profile_summary.csv",
                                output_dir: str = "reports/figures") -> list[str]:
    """Generates all project visualizations and returns saved filepaths."""
    df = pd.read_csv(clustered_csv)
    eval_df = pd.read_csv(eval_csv)
    cm_df = pd.read_csv(cm_csv, index_col=0)
    profile_summary = pd.read_csv(profile_csv, index_col=0)
    
    saved_files = []
    saved_files.append(plot_optimal_k_metrics(eval_df, output_dir))
    saved_files.append(plot_pca_cluster_space(df, output_dir))
    saved_files.append(plot_geospatial_risk_distribution(df, output_dir))
    saved_files.append(plot_confusion_matrix_heatmap(cm_df, output_dir))
    saved_files.append(plot_carrying_capacity_distribution(df, output_dir))
    saved_files.append(plot_cluster_centroid_comparison(profile_summary, output_dir))
    
    print(f"\n[Visualizations] Successfully generated {len(saved_files)} publication figures in {output_dir}")
    return saved_files

if __name__ == "__main__":
    generate_all_visualizations()
