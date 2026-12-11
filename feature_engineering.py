"""
Feature Engineering and Preprocessing Pipeline
Normalizes, transforms, and prepares habitation multi-hazard, demographic,
and infrastructure vectors for unsupervised clustering.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.decomposition import PCA

FEATURE_GROUPS = {
    'hazard_exposure': [
        'flood_susceptibility_index',
        'seismic_hazard_pga',
        'landslide_hazard_score',
        'cyclone_surge_risk',
        'drought_aridity_index'
    ],
    'population_vulnerability': [
        'population_density_per_sqkm',
        'elderly_child_dependency_ratio',
        'informal_kutcha_housing_ratio',
        'nighttime_floating_pop_density'
    ],
    'infrastructure_capacity': [
        'evacuation_shelter_capacity_per_1k',
        'hospital_beds_per_10k',
        'all_weather_road_connectivity_pct',
        'emergency_response_time_minutes',
        'backup_power_telecom_resilience_pct',
        'drainage_clearance_capacity_pct'
    ]
}

ALL_MODEL_FEATURES = (
    FEATURE_GROUPS['hazard_exposure'] +
    FEATURE_GROUPS['population_vulnerability'] +
    FEATURE_GROUPS['infrastructure_capacity']
)

class DisasterFeaturePipeline:
    def __init__(self, scaler_type: str = 'robust', n_pca_components: int = 3):
        """
        scaler_type: 'robust' (RobustScaler, resilient to spatial density outliers) or 'standard'
        n_pca_components: number of PCA components to extract for visualization/analysis
        """
        self.scaler_type = scaler_type
        self.n_pca_components = n_pca_components
        self.scaler = RobustScaler() if scaler_type == 'robust' else StandardScaler()
        self.pca = PCA(n_components=n_pca_components, random_state=42)
        self.feature_names = ALL_MODEL_FEATURES
        self.fitted = False

    def transform_skewed_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Applies log1p transformations to heavy-tailed features."""
        df_transformed = df.copy()
        
        # Log-transform highly skewed population densities and response times
        skewed_cols = [
            'population_density_per_sqkm',
            'nighttime_floating_pop_density',
            'emergency_response_time_minutes'
        ]
        for col in skewed_cols:
            if col in df_transformed.columns:
                df_transformed[col] = np.log1p(np.maximum(df_transformed[col], 0))
                
        return df_transformed

    def fit_transform(self, df: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
        """Fits scaler and PCA on features and returns scaled matrix & PCA dataframe."""
        df_tf = self.transform_skewed_features(df)
        X_raw = df_tf[self.feature_names].values
        
        X_scaled = self.scaler.fit_transform(X_raw)
        X_pca = self.pca.fit_transform(X_scaled)
        
        pca_cols = [f"PCA_{i+1}" for i in range(self.n_pca_components)]
        df_pca = pd.DataFrame(X_pca, columns=pca_cols, index=df.index)
        
        self.fitted = True
        return X_scaled, df_pca

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
        """Transforms unseen data using fitted scaler and PCA."""
        if not self.fitted:
            raise ValueError("Pipeline must be fitted before calling transform.")
        df_tf = self.transform_skewed_features(df)
        X_raw = df_tf[self.feature_names].values
        X_scaled = self.scaler.transform(X_raw)
        X_pca = self.pca.transform(X_scaled)
        pca_cols = [f"PCA_{i+1}" for i in range(self.n_pca_components)]
        df_pca = pd.DataFrame(X_pca, columns=pca_cols, index=df.index)
        return X_scaled, df_pca

    def get_pca_loadings(self) -> pd.DataFrame:
        """Returns feature loadings for each principal component."""
        if not self.fitted:
            raise ValueError("Pipeline must be fitted first.")
        loadings = pd.DataFrame(
            self.pca.components_.T,
            columns=[f"PCA_{i+1}" for i in range(self.n_pca_components)],
            index=self.feature_names
        )
        return loadings

    def save_pipeline(self, output_dir: str = "data/processed") -> None:
        """Saves scaler and PCA objects."""
        os.makedirs(output_dir, exist_ok=True)
        joblib.dump(self.scaler, os.path.join(output_dir, "feature_scaler.joblib"))
        joblib.dump(self.pca, os.path.join(output_dir, "pca_transformer.joblib"))
        print(f"[Pipeline] Saved scaler and PCA models to {output_dir}")

def process_and_save_features(input_path: str = "data/raw/habitations_disaster_risk.csv",
                              output_dir: str = "data/processed") -> tuple[pd.DataFrame, np.ndarray, DisasterFeaturePipeline]:
    """Loads raw data, processes feature space, saves scaled matrices and metadata."""
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(input_path)
    
    pipeline = DisasterFeaturePipeline(scaler_type='robust', n_pca_components=3)
    X_scaled, df_pca = pipeline.fit_transform(df)
    
    # Save processed dataframe with PCA coordinates
    df_processed = df.copy()
    for col in df_pca.columns:
        df_processed[col] = df_pca[col]
        
    processed_filepath = os.path.join(output_dir, "habitations_processed.csv")
    df_processed.to_csv(processed_filepath, index=False)
    
    # Save scaled numpy matrix
    np.save(os.path.join(output_dir, "X_scaled.npy"), X_scaled)
    pipeline.save_pipeline(output_dir)
    
    print(f"[Features] Scaled matrix shape: {X_scaled.shape}")
    print(f"[Features] PCA Explained Variance Ratio: {pipeline.pca.explained_variance_ratio_}")
    print(f"[Features] Saved processed feature dataset to {processed_filepath}")
    
    return df_processed, X_scaled, pipeline

if __name__ == "__main__":
    process_and_save_features()
