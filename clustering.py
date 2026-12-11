"""
K-Means Clustering and Red-Zone Risk Tier Profiling Module
Segments habitations into disaster risk tiers using K-Means++
and maps clusters to ordered administrative Red-Zone risk categories.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from src.feature_engineering import FEATURE_GROUPS, ALL_MODEL_FEATURES

RISK_TIER_ORDER = [
    'Tier 1 (Red Zone)',
    'Tier 2 (Orange Zone)',
    'Tier 3 (Yellow Zone)',
    'Tier 4 (Green Zone)'
]

class DisasterClusterAnalyzer:
    def __init__(self, n_clusters: int = 4, random_state: int = 42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.model = KMeans(
            n_clusters=n_clusters,
            init='k-means++',
            n_init=25,
            max_iter=500,
            random_state=random_state
        )
        self.cluster_to_tier_map = {}
        self.tier_to_cluster_map = {}
        self.centroid_cvdi_scores = {}
        self.fitted = False

    def evaluate_optimal_k(self, X: np.ndarray, k_range: range = range(2, 9)) -> pd.DataFrame:
        """
        Calculates WCSS (Inertia), Silhouette, Davies-Bouldin, and Calinski-Harabasz metrics
        across candidate k cluster sizes to empirically justify optimal k.
        """
        metrics = []
        for k in k_range:
            km = KMeans(n_clusters=k, init='k-means++', n_init=15, max_iter=300, random_state=self.random_state)
            labels = km.fit_predict(X)
            
            inertia = km.inertia_
            sil = silhouette_score(X, labels)
            db = davies_bouldin_score(X, labels)
            ch = calinski_harabasz_score(X, labels)
            
            metrics.append({
                'k': k,
                'inertia_wcss': np.round(inertia, 2),
                'silhouette_score': np.round(sil, 4),
                'davies_bouldin_index': np.round(db, 4),
                'calinski_harabasz_index': np.round(ch, 2)
            })
            
        return pd.DataFrame(metrics)

    def fit_predict(self, X: np.ndarray, df_original: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        """
        Fits KMeans++, calculates cluster centroids, computes the Cluster Vulnerability-Deficit Index (CVDI),
        and maps arbitrary cluster IDs to ordered Red-Zone risk tiers.
        """
        raw_labels = self.model.fit_predict(X)
        self.fitted = True
        
        # Calculate Cluster Vulnerability-Deficit Index (CVDI) for each centroid in scaled space
        centroids = self.model.cluster_centers_
        
        hazard_idx = [ALL_MODEL_FEATURES.index(f) for f in FEATURE_GROUPS['hazard_exposure']]
        pop_idx = [ALL_MODEL_FEATURES.index(f) for f in FEATURE_GROUPS['population_vulnerability']]
        infra_idx = [ALL_MODEL_FEATURES.index(f) for f in FEATURE_GROUPS['infrastructure_capacity']]
        
        # For each cluster centroid, calculate net vulnerability score
        cvdi_values = {}
        for c_id in range(self.n_clusters):
            c_vec = centroids[c_id]
            # Higher hazard and population density increase risk (+), higher infrastructure capacity decreases risk (-)
            # Note: emergency_response_time_minutes in infrastructure is higher = worse, so invert its sign
            resp_time_idx = ALL_MODEL_FEATURES.index('emergency_response_time_minutes')
            
            h_mean = np.mean(c_vec[hazard_idx])
            p_mean = np.mean(c_vec[pop_idx])
            
            # Infra score: shelters, beds, roads, power, drainage (+) minus response time (+)
            positive_infra_idx = [i for i in infra_idx if i != resp_time_idx]
            i_mean = np.mean(c_vec[positive_infra_idx]) - 0.5 * c_vec[resp_time_idx]
            
            # Net vulnerability: Hazard + Pop Vulnerability - Coping Capacity
            cvdi = (0.45 * h_mean) + (0.40 * p_mean) - (0.50 * i_mean)
            cvdi_values[c_id] = cvdi
            
        self.centroid_cvdi_scores = cvdi_values
        
        # Sort cluster IDs by CVDI descending: highest CVDI = Tier 1 (Red Zone)
        sorted_clusters = sorted(cvdi_values.keys(), key=lambda c: cvdi_values[c], reverse=True)
        
        self.cluster_to_tier_map = {c_id: RISK_TIER_ORDER[rank] for rank, c_id in enumerate(sorted_clusters)}
        self.tier_to_cluster_map = {tier: c_id for c_id, tier in self.cluster_to_tier_map.items()}
        
        risk_tier_labels = [self.cluster_to_tier_map[c] for c in raw_labels]
        return raw_labels, risk_tier_labels

    def get_cluster_centroids_summary(self, df_original: pd.DataFrame, risk_tier_labels: list[str]) -> pd.DataFrame:
        """Computes human-interpretable mean feature values per assigned risk tier."""
        df_temp = df_original.copy()
        df_temp['predicted_risk_tier'] = risk_tier_labels
        
        numeric_cols = ALL_MODEL_FEATURES + [
            'composite_hazard_exposure',
            'composite_infrastructure_capacity',
            'authority_carrying_capacity_score'
        ]
        
        summary = df_temp.groupby('predicted_risk_tier')[numeric_cols].mean().loc[RISK_TIER_ORDER]
        return summary

    def save_model(self, output_dir: str = "data/processed") -> None:
        """Saves fitted KMeans model and tier mappings."""
        os.makedirs(output_dir, exist_ok=True)
        joblib.dump(self.model, os.path.join(output_dir, "kmeans_model.joblib"))
        mapping_df = pd.DataFrame([
            {'cluster_id': k, 'risk_tier': v, 'cvdi_score': self.centroid_cvdi_scores[k]}
            for k, v in self.cluster_to_tier_map.items()
        ])
        mapping_df.to_csv(os.path.join(output_dir, "cluster_tier_mapping.csv"), index=False)
        print(f"[Clustering] Saved KMeans model and tier mappings to {output_dir}")

def run_clustering_pipeline(processed_csv: str = "data/processed/habitations_processed.csv",
                            scaled_npy: str = "data/processed/X_scaled.npy",
                            output_dir: str = "data/processed") -> tuple[pd.DataFrame, DisasterClusterAnalyzer, pd.DataFrame]:
    """Runs k-evaluation, fits 4-tier K-Means, and appends cluster predictions."""
    df = pd.read_csv(processed_csv)
    X_scaled = np.load(scaled_npy)
    
    analyzer = DisasterClusterAnalyzer(n_clusters=4, random_state=42)
    
    # 1. Evaluate optimal k across 2..8
    eval_df = analyzer.evaluate_optimal_k(X_scaled, range(2, 9))
    eval_df.to_csv(os.path.join(output_dir, "optimal_k_evaluation.csv"), index=False)
    print("\n=== Optimal k Clustering Evaluation Metrics ===")
    print(eval_df.to_string(index=False))
    
    # 2. Fit 4-cluster model & assign Red-Zone tiers
    raw_clusters, risk_tiers = analyzer.fit_predict(X_scaled, df)
    df['kmeans_cluster_id'] = raw_clusters
    df['predicted_risk_tier'] = risk_tiers
    
    # 3. Compute distance to Red-Zone centroid for each habitation
    red_cluster_id = analyzer.tier_to_cluster_map['Tier 1 (Red Zone)']
    red_centroid = analyzer.model.cluster_centers_[red_cluster_id]
    dist_to_red = np.linalg.norm(X_scaled - red_centroid, axis=1)
    df['dist_to_red_zone_centroid'] = np.round(dist_to_red, 4)
    
    # Save enriched dataframe
    clustered_path = os.path.join(output_dir, "habitations_clustered.csv")
    df.to_csv(clustered_path, index=False)
    analyzer.save_model(output_dir)
    
    # Summary of cluster profiles
    profile_summary = analyzer.get_cluster_centroids_summary(df, risk_tiers)
    profile_summary.to_csv(os.path.join(output_dir, "risk_tier_profile_summary.csv"))
    
    print("\n=== Segmented Habitations Count per Risk Tier ===")
    print(df['predicted_risk_tier'].value_counts()[RISK_TIER_ORDER].to_string())
    
    return df, analyzer, eval_df

if __name__ == "__main__":
    run_clustering_pipeline()
