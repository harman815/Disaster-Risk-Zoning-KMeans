"""
End-to-End Pipeline Execution Script
Disaster Risk Habitation Clustering & Carrying-Capacity Validation System
"""

import os
import sys
import time
import pandas as pd
from src.data_generator import generate_habitation_disaster_dataset, save_habitation_dataset
from src.feature_engineering import process_and_save_features
from src.clustering import run_clustering_pipeline
from src.validation import run_validation_pipeline
from src.visualization import generate_all_visualizations

def run_pipeline():
    start_time = time.time()
    print("=" * 70)
    print(" DISASTER RISK HABITATION CLUSTERING & CARRYING-CAPACITY VALIDATION ")
    print(" Unsupervised Machine Learning for Spatial Vulnerability Assessment ")
    print("=" * 70)
    
    # 1. Data Compilation
    print("\n[Stage 1/5] Compiling Multi-Hazard, Demographic, and Infrastructure Features...")
    df_raw = generate_habitation_disaster_dataset(n_samples=1500, random_state=42)
    raw_path = save_habitation_dataset(df_raw, "data/raw")
    
    # 2. Feature Engineering & Scaling
    print("\n[Stage 2/5] Engineering Feature Space, Skew Transformations & Robust Scaling...")
    df_proc, X_scaled, pipeline = process_and_save_features(raw_path, "data/processed")
    
    # 3. K-Means Clustering & Red-Zone Tier Mapping
    print("\n[Stage 3/5] Evaluating Optimal k and Fitting K-Means++ Clustering Model...")
    df_clustered, analyzer, eval_df = run_clustering_pipeline(
        "data/processed/habitations_processed.csv",
        "data/processed/X_scaled.npy",
        "data/processed"
    )
    
    # 4. Carrying-Capacity Stress Validation
    print("\n[Stage 4/5] Validating Tiers Against Disaster-Authority Carrying Capacity...")
    val_results = run_validation_pipeline(
        "data/processed/habitations_clustered.csv",
        "data/processed"
    )
    
    # 5. Visualization Suite
    print("\n[Stage 5/5] Generating Publication-Quality Figures & Analytics Plots...")
    figures = generate_all_visualizations(
        "data/processed/habitations_clustered.csv",
        "data/processed/optimal_k_evaluation.csv",
        "data/processed/validation_confusion_matrix.csv",
        "data/processed/risk_tier_profile_summary.csv",
        "reports/figures"
    )
    
    elapsed = time.time() - start_time
    print("\n" + "=" * 70)
    print(f" PIPELINE COMPLETED SUCCESSFULLY IN {elapsed:.2f} SECONDS ")
    print("=" * 70)
    print(f" Raw Data               : data/raw/habitations_disaster_risk.csv")
    print(f" Processed Features     : data/processed/habitations_processed.csv")
    print(f" Clustered Results      : data/processed/habitations_clustered.csv")
    print(f" Evaluation Metrics     : data/processed/optimal_k_evaluation.csv")
    print(f" Validation Agreement   : data/processed/validation_agreement_metrics.csv")
    print(f" Visualizations ({len(figures)}): reports/figures/")
    print("=" * 70)

if __name__ == "__main__":
    run_pipeline()
