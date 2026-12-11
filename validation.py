"""
Disaster Authority Carrying-Capacity Validation Module
Validates unsupervised K-Means risk tiers against empirical disaster authority
assessments, carrying-capacity stress scores, and coping deficits.
"""

import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    homogeneity_completeness_v_measure,
    confusion_matrix,
    classification_report,
    cohen_kappa_score
)
from src.clustering import RISK_TIER_ORDER

class CarryingCapacityValidator:
    def __init__(self, df_clustered: pd.DataFrame):
        self.df = df_clustered.copy()
        self.results = {}

    def compute_clustering_agreement_metrics(self) -> dict:
        """
        Computes formal external cluster validity metrics comparing
        unsupervised risk tiers against authority ground-truth tiers.
        """
        y_true = self.df['authority_risk_tier']
        y_pred = self.df['predicted_risk_tier']
        
        ari = adjusted_rand_score(y_true, y_pred)
        nmi = normalized_mutual_info_score(y_true, y_pred)
        homo, comp, v_meas = homogeneity_completeness_v_measure(y_true, y_pred)
        
        # Quadratic weighted kappa for ordinal disaster tiers
        tier_mapping = {tier: idx for idx, tier in enumerate(RISK_TIER_ORDER)}
        y_true_ord = y_true.map(tier_mapping)
        y_pred_ord = y_pred.map(tier_mapping)
        
        kappa = cohen_kappa_score(y_true_ord, y_pred_ord, weights='quadratic')
        
        self.results['agreement_metrics'] = {
            'Adjusted_Rand_Index_ARI': np.round(ari, 4),
            'Normalized_Mutual_Info_NMI': np.round(nmi, 4),
            'Homogeneity_Score': np.round(homo, 4),
            'Completeness_Score': np.round(comp, 4),
            'V_Measure_Score': np.round(v_meas, 4),
            'Quadratic_Weighted_Kappa': np.round(kappa, 4)
        }
        return self.results['agreement_metrics']

    def generate_confusion_matrix_and_report(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Builds confusion matrix and per-tier classification report
        evaluating tier alignment accuracy.
        """
        y_true = self.df['authority_risk_tier']
        y_pred = self.df['predicted_risk_tier']
        
        # Confusion Matrix
        cm = confusion_matrix(y_true, y_pred, labels=RISK_TIER_ORDER)
        cm_df = pd.DataFrame(
            cm,
            index=[f"Authority: {t}" for t in RISK_TIER_ORDER],
            columns=[f"KMeans: {t}" for t in RISK_TIER_ORDER]
        )
        
        # Classification report dict
        clf_dict = classification_report(y_true, y_pred, labels=RISK_TIER_ORDER, output_dict=True, zero_division=0)
        report_rows = []
        for tier in RISK_TIER_ORDER:
            report_rows.append({
                'Risk_Tier': tier,
                'Precision': np.round(clf_dict[tier]['precision'], 4),
                'Recall': np.round(clf_dict[tier]['recall'], 4),
                'F1_Score': np.round(clf_dict[tier]['f1-score'], 4),
                'Support': int(clf_dict[tier]['support'])
            })
            
        report_df = pd.DataFrame(report_rows)
        return cm_df, report_df

    def validate_carrying_capacity_correlation(self) -> dict:
        """
        Evaluates monotonic relationship between predicted risk tiers and
        continuous Disaster Authority Carrying-Capacity scores.
        """
        # Assign numeric rank: Tier 1 (Red Zone) = 4 (highest risk), Tier 4 = 1 (lowest risk)
        rank_map = {
            'Tier 1 (Red Zone)': 4,
            'Tier 2 (Orange Zone)': 3,
            'Tier 3 (Yellow Zone)': 2,
            'Tier 4 (Green Zone)': 1
        }
        pred_ranks = self.df['predicted_risk_tier'].map(rank_map)
        capacity_scores = self.df['authority_carrying_capacity_score']
        
        # Spearman correlation (Expected strong negative: Higher risk tier -> Lower carrying capacity)
        rho, p_val = spearmanr(pred_ranks, capacity_scores)
        
        # Carrying capacity distribution per tier
        tier_stats = self.df.groupby('predicted_risk_tier')['authority_carrying_capacity_score'].agg(
            ['count', 'mean', 'std', 'min', 'median', 'max']
        ).loc[RISK_TIER_ORDER].round(2)
        
        # Red-Zone Deficit Capture Rate (Sensitivity for carrying capacity deficit)
        red_zone_mask = (self.df['predicted_risk_tier'] == 'Tier 1 (Red Zone)')
        actual_deficits = (self.df['carrying_capacity_deficit_flag'] == 1)
        
        true_pos_deficits = (red_zone_mask & actual_deficits).sum()
        total_deficits = actual_deficits.sum()
        deficit_recall = true_pos_deficits / total_deficits if total_deficits > 0 else 0.0
        
        red_zone_precision = true_pos_deficits / red_zone_mask.sum() if red_zone_mask.sum() > 0 else 0.0
        
        capacity_validation = {
            'Spearman_Rank_Correlation': np.round(rho, 4),
            'Spearman_P_Value': float(p_val),
            'Red_Zone_Deficit_Recall': np.round(deficit_recall, 4),
            'Red_Zone_Deficit_Precision': np.round(red_zone_precision, 4),
            'Tier_Capacity_Distribution': tier_stats
        }
        self.results['capacity_validation'] = capacity_validation
        return capacity_validation

    def identify_hidden_vulnerability_discrepancies(self) -> pd.DataFrame:
        """
        Isolates habitations with significant discrepancies between
        Unsupervised ML Tiers and Disaster Authority Assessments.
        High-Value findings: Habitations where ML flags Red-Zone Tier 1 but Authority
        rated them as Moderate (Tier 2/3) due to overlooked floating density or compounded hazards.
        """
        rank_map = {
            'Tier 1 (Red Zone)': 4,
            'Tier 2 (Orange Zone)': 3,
            'Tier 3 (Yellow Zone)': 2,
            'Tier 4 (Green Zone)': 1
        }
        self.df['ml_risk_rank'] = self.df['predicted_risk_tier'].map(rank_map)
        self.df['auth_risk_rank'] = self.df['authority_risk_tier'].map(rank_map)
        self.df['tier_discrepancy'] = self.df['ml_risk_rank'] - self.df['auth_risk_rank']
        
        # Discrepancy classification
        conditions = [
            (self.df['tier_discrepancy'] > 0),
            (self.df['tier_discrepancy'] < 0),
            (self.df['tier_discrepancy'] == 0)
        ]
        labels = [
            'Under-Assessed by Authority (Hidden Risk Detected)',
            'Over-Assessed by Authority (Resilience Buffer)',
            'Perfect Tier Alignment'
        ]
        self.df['discrepancy_category'] = np.select(conditions, labels, default='Aligned')
        
        discrepancies_df = self.df[self.df['tier_discrepancy'] != 0].copy()
        return discrepancies_df

def run_validation_pipeline(clustered_csv: str = "data/processed/habitations_clustered.csv",
                            output_dir: str = "data/processed") -> dict:
    """Executes carrying-capacity validation suite and saves reports."""
    df = pd.read_csv(clustered_csv)
    validator = CarryingCapacityValidator(df)
    
    # 1. External Validity & Agreement
    agreement_metrics = validator.compute_clustering_agreement_metrics()
    cm_df, report_df = validator.generate_confusion_matrix_and_report()
    
    # 2. Carrying-Capacity Stress Validation
    cap_val = validator.validate_carrying_capacity_correlation()
    
    # 3. Discrepancy Audit
    discrepancies_df = validator.identify_hidden_vulnerability_discrepancies()
    
    # Save files
    os.makedirs(output_dir, exist_ok=True)
    pd.DataFrame([agreement_metrics]).to_csv(os.path.join(output_dir, "validation_agreement_metrics.csv"), index=False)
    cm_df.to_csv(os.path.join(output_dir, "validation_confusion_matrix.csv"))
    report_df.to_csv(os.path.join(output_dir, "validation_classification_report.csv"), index=False)
    cap_val['Tier_Capacity_Distribution'].to_csv(os.path.join(output_dir, "validation_tier_capacity_stats.csv"))
    discrepancies_df.to_csv(os.path.join(output_dir, "validation_hidden_vulnerabilities.csv"), index=False)
    
    print("\n" + "="*55)
    print(" DISASTER AUTHORITY CARRYING-CAPACITY VALIDATION SUITE ")
    print("="*55)
    print("\n--- Agreement Metrics (Ground-Truth vs K-Means Tiers) ---")
    for k, v in agreement_metrics.items():
        print(f"  {k:30s}: {v}")
        
    print("\n--- Confusion Matrix ---")
    print(cm_df.to_string())
    
    print("\n--- Per-Tier Performance Report ---")
    print(report_df.to_string(index=False))
    
    print("\n--- Carrying-Capacity Validation ---")
    print(f"  Spearman Rank Correlation (Risk vs Capacity) : {cap_val['Spearman_Rank_Correlation']} (p={cap_val['Spearman_P_Value']:.2e})")
    print(f"  Red-Zone Capacity Deficit Recall             : {cap_val['Red_Zone_Deficit_Recall']*100:.2f}%")
    print(f"  Red-Zone Capacity Deficit Precision          : {cap_val['Red_Zone_Deficit_Precision']*100:.2f}%")
    print("\n--- Mean Carrying-Capacity Score by Predicted Tier ---")
    print(cap_val['Tier_Capacity_Distribution'].to_string())
    
    print(f"\n[Audit] Discrepancies identified: {len(discrepancies_df)} habitations ({len(discrepancies_df)/len(df)*100:.1f}%).")
    hidden_risks = (discrepancies_df['discrepancy_category'] == 'Under-Assessed by Authority (Hidden Risk Detected)').sum()
    print(f"[Audit] Habitations with Undetected Hidden Risk: {hidden_risks}")
    
    return {
        'agreement_metrics': agreement_metrics,
        'confusion_matrix': cm_df,
        'report': report_df,
        'capacity_validation': cap_val,
        'discrepancies': discrepancies_df
    }

if __name__ == "__main__":
    run_validation_pipeline()
