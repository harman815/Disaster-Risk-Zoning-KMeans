"""
Full-Fledged FastAPI Backend Server
Disaster Risk Habitation Zoning & Carrying-Capacity Web Application
"""

import os
import io
import webbrowser
import threading
import joblib
import numpy as np
import pandas as pd
from typing import Optional, List
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

from src.clustering import RISK_TIER_ORDER
from src.feature_engineering import ALL_MODEL_FEATURES, FEATURE_GROUPS

app = FastAPI(
    title="Disaster Risk Habitation DSS API",
    description="Backend API for Unsupervised Spatial Vulnerability Assessment & Carrying-Capacity Audits",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model & data cache
MODELS = {}

def load_cached_models():
    if MODELS.get('loaded'):
        return
    base_dir = "data/processed"
    MODELS['scaler'] = joblib.load(os.path.join(base_dir, "feature_scaler.joblib"))
    MODELS['pca'] = joblib.load(os.path.join(base_dir, "pca_transformer.joblib"))
    MODELS['kmeans'] = joblib.load(os.path.join(base_dir, "kmeans_model.joblib"))
    
    mapping_df = pd.read_csv(os.path.join(base_dir, "cluster_tier_mapping.csv"))
    MODELS['cluster_to_tier'] = dict(zip(mapping_df['cluster_id'], mapping_df['risk_tier']))
    MODELS['tier_to_cluster'] = dict(zip(mapping_df['risk_tier'], mapping_df['cluster_id']))
    
    red_id = MODELS['tier_to_cluster']['Tier 1 (Red Zone)']
    MODELS['red_centroid'] = MODELS['kmeans'].cluster_centers_[red_id]
    
    # Load dataset
    MODELS['dataset'] = pd.read_csv(os.path.join(base_dir, "habitations_clustered.csv"))
    MODELS['loaded'] = True
    print("[Server] Successfully loaded all models, transformers, and habitation dataset.")

@app.on_event("startup")
def on_startup():
    load_cached_models()

# Ensure models are loaded immediately upon module import
load_cached_models()

# Pydantic Schemas
class HabitationInput(BaseModel):
    habitation_name: Optional[str] = "Zone-Custom"
    typology: Optional[str] = "Dense Urban Ward"
    flood_susceptibility_index: float = Field(..., ge=0.0, le=1.0)
    seismic_hazard_pga: float = Field(..., ge=0.01, le=0.60)
    landslide_hazard_score: float = Field(..., ge=0.0, le=1.0)
    cyclone_surge_risk: float = Field(..., ge=0.0, le=1.0)
    drought_aridity_index: float = Field(..., ge=0.0, le=1.0)
    population_density_per_sqkm: float = Field(..., ge=10.0, le=100000.0)
    elderly_child_dependency_ratio: float = Field(..., ge=0.01, le=0.60)
    informal_kutcha_housing_ratio: float = Field(..., ge=0.0, le=1.0)
    nighttime_floating_pop_density: float = Field(..., ge=0.0, le=100000.0)
    evacuation_shelter_capacity_per_1k: float = Field(..., ge=0.0, le=100.0)
    hospital_beds_per_10k: float = Field(..., ge=0.0, le=100.0)
    all_weather_road_connectivity_pct: float = Field(..., ge=0.0, le=100.0)
    emergency_response_time_minutes: float = Field(..., ge=1.0, le=300.0)
    backup_power_telecom_resilience_pct: float = Field(..., ge=0.0, le=100.0)
    drainage_clearance_capacity_pct: float = Field(..., ge=0.0, le=100.0)

def predict_single_record(data: dict) -> dict:
    # Skew transformation
    data_tf = data.copy()
    data_tf['population_density_per_sqkm'] = np.log1p(max(0, data['population_density_per_sqkm']))
    data_tf['nighttime_floating_pop_density'] = np.log1p(max(0, data['nighttime_floating_pop_density']))
    data_tf['emergency_response_time_minutes'] = np.log1p(max(0, data['emergency_response_time_minutes']))
    
    feature_vector = np.array([[data_tf[f] for f in ALL_MODEL_FEATURES]])
    X_scaled = MODELS['scaler'].transform(feature_vector)
    
    cluster_id = int(MODELS['kmeans'].predict(X_scaled)[0])
    risk_tier = MODELS['cluster_to_tier'][cluster_id]
    dist_to_red = float(np.linalg.norm(X_scaled - MODELS['red_centroid']))
    
    pca_coords = MODELS['pca'].transform(X_scaled)[0]
    
    # Calculate Hazard, Vulnerability, and Coping metrics
    mhei = (
        0.30 * data['flood_susceptibility_index'] +
        0.20 * (data['seismic_hazard_pga'] / 0.45) +
        0.20 * data['landslide_hazard_score'] +
        0.18 * data['cyclone_surge_risk'] +
        0.12 * data['drought_aridity_index']
    )
    
    log_pop_norm = (np.log1p(data['population_density_per_sqkm']) - np.log1p(150)) / (np.log1p(48000) - np.log1p(150))
    pvi = (
        0.40 * np.clip(log_pop_norm, 0, 1) +
        0.30 * data['informal_kutcha_housing_ratio'] +
        0.20 * (data['elderly_child_dependency_ratio'] / 0.50) +
        0.10 * np.clip(data['nighttime_floating_pop_density'] / (data['population_density_per_sqkm'] + 1e-5), 0, 1)
    )
    
    icci = (
        0.22 * np.clip(data['evacuation_shelter_capacity_per_1k'] / 35.0, 0, 1) +
        0.20 * np.clip(data['hospital_beds_per_10k'] / 40.0, 0, 1) +
        0.18 * np.clip(data['all_weather_road_connectivity_pct'] / 100.0, 0, 1) +
        0.16 * np.clip((140.0 - data['emergency_response_time_minutes']) / 120.0, 0, 1) +
        0.12 * np.clip(data['backup_power_telecom_resilience_pct'] / 100.0, 0, 1) +
        0.12 * np.clip(data['drainage_clearance_capacity_pct'] / 100.0, 0, 1)
    )
    
    hazard_stress = 0.55 * mhei + 0.45 * pvi
    capacity_score = float(np.clip(100.0 * (0.60 * icci - 0.40 * hazard_stress + 0.40), 5.0, 98.0))
    carrying_capacity_gap = float(hazard_stress - icci)
    deficit_flag = bool(carrying_capacity_gap > 0.02)
    
    # Priority recommendations
    recommendations = []
    if data['emergency_response_time_minutes'] > 60:
        recommendations.append("Establish a localized SDRF/NDRF forward dispatch post to reduce EMS response lag under 45 minutes.")
    if data['evacuation_shelter_capacity_per_1k'] < 10:
        recommendations.append("Immediate construction or designation of multi-purpose cyclone/flood evacuation shelters.")
    if data['informal_kutcha_housing_ratio'] > 0.40:
        recommendations.append("Prioritize structural retrofitting of unreinforced masonry dwellings under state disaster mitigation funds.")
    if data['all_weather_road_connectivity_pct'] < 50:
        recommendations.append("Elevate and pave primary arterial evacuation roads above 100-year flood inundation levels.")
    if data['backup_power_telecom_resilience_pct'] < 50:
        recommendations.append("Deploy solar-diesel hybrid backup microgrids at primary health centers and telecom towers.")
    if not recommendations:
        recommendations.append("Maintain routine emergency drill preparedness and seasonal drainage clearance protocols.")

    return {
        'habitation_name': data.get('habitation_name', 'Custom-Loc'),
        'typology': data.get('typology', 'General'),
        'cluster_id': cluster_id,
        'predicted_risk_tier': risk_tier,
        'dist_to_red_zone_centroid': round(dist_to_red, 4),
        'authority_carrying_capacity_score': round(capacity_score, 2),
        'carrying_capacity_deficit_flag': deficit_flag,
        'composite_hazard_exposure': round(float(mhei), 4),
        'composite_infrastructure_capacity': round(float(icci), 4),
        'pca_1': round(float(pca_coords[0]), 4),
        'pca_2': round(float(pca_coords[1]), 4),
        'recommendations': recommendations
    }

# API Endpoints
@app.get("/api/stats")
def get_system_stats():
    df = MODELS['dataset']
    total_habitations = len(df)
    red_habs = int((df['predicted_risk_tier'] == 'Tier 1 (Red Zone)').sum())
    red_population = int(df[df['predicted_risk_tier'] == 'Tier 1 (Red Zone)']['total_population'].sum())
    total_population = int(df['total_population'].sum())
    deficits = int((df['carrying_capacity_deficit_flag'] == 1).sum())
    
    tier_counts = df['predicted_risk_tier'].value_counts().to_dict()
    typology_counts = df['typology'].value_counts().to_dict()
    
    return {
        'total_habitations': total_habitations,
        'red_zone_count': red_habs,
        'red_zone_percentage': round(red_habs / total_habitations * 100, 1),
        'red_zone_population': red_population,
        'total_population': total_population,
        'total_deficits': deficits,
        'tier_distribution': tier_counts,
        'typology_distribution': typology_counts
    }

@app.get("/api/habitations")
def get_habitations(tier: Optional[str] = None, typology: Optional[str] = None, limit: int = 1500):
    df = MODELS['dataset'].copy()
    if tier and tier != "All":
        df = df[df['predicted_risk_tier'] == tier]
    if typology and typology != "All":
        df = df[df['typology'] == typology]
        
    records = df.head(limit)[[
        'habitation_id', 'habitation_name', 'typology', 'latitude', 'longitude',
        'predicted_risk_tier', 'authority_risk_tier', 'total_population',
        'population_density_per_sqkm', 'authority_carrying_capacity_score',
        'carrying_capacity_deficit_flag', 'dist_to_red_zone_centroid'
    ]].to_dict(orient='records')
    
    return {'count': len(records), 'habitations': records}

@app.post("/api/predict")
def predict_habitation(input_data: HabitationInput):
    res = predict_single_record(input_data.dict())
    return res

@app.post("/api/predict/batch")
async def predict_batch(file: UploadFile = File(...)):
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Uploaded file must be a CSV format.")
        
    contents = await file.read()
    try:
        df_upload = pd.read_csv(io.StringIO(contents.decode('utf-8')))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {str(e)}")
        
    required_cols = [
        'flood_susceptibility_index', 'seismic_hazard_pga', 'landslide_hazard_score',
        'cyclone_surge_risk', 'drought_aridity_index', 'population_density_per_sqkm',
        'elderly_child_dependency_ratio', 'informal_kutcha_housing_ratio',
        'nighttime_floating_pop_density', 'evacuation_shelter_capacity_per_1k',
        'hospital_beds_per_10k', 'all_weather_road_connectivity_pct',
        'emergency_response_time_minutes', 'backup_power_telecom_resilience_pct',
        'drainage_clearance_capacity_pct'
    ]
    
    missing = [c for c in required_cols if c not in df_upload.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing required columns in CSV: {missing}")
        
    results = []
    for _, row in df_upload.iterrows():
        row_dict = row.to_dict()
        pred = predict_single_record(row_dict)
        results.append({
            'habitation_name': row_dict.get('habitation_name', f"Batch-Loc-{len(results)+1}"),
            'predicted_risk_tier': pred['predicted_risk_tier'],
            'authority_carrying_capacity_score': pred['authority_carrying_capacity_score'],
            'carrying_capacity_deficit': 'YES' if pred['carrying_capacity_deficit_flag'] else 'NO',
            'dist_to_red_centroid': pred['dist_to_red_zone_centroid'],
            'composite_hazard': pred['composite_hazard_exposure'],
            'composite_infrastructure': pred['composite_infrastructure_capacity']
        })
        
    summary_counts = pd.Series([r['predicted_risk_tier'] for r in results]).value_counts().to_dict()
    
    return {
        'total_processed': len(results),
        'tier_summary': summary_counts,
        'predictions': results
    }

@app.get("/api/template")
def download_sample_template():
    df_sample = MODELS['dataset'].head(10)[ALL_MODEL_FEATURES + ['habitation_name', 'typology']]
    stream = io.StringIO()
    df_sample.to_csv(stream, index=False)
    
    response = StreamingResponse(iter([stream.getvalue()]), media_type="text/csv")
    response.headers["Content-Disposition"] = "attachment; filename=habitation_risk_prediction_template.csv"
    return response

@app.get("/api/model/insights")
def get_model_insights():
    base_dir = "data/processed"
    k_eval = pd.read_csv(os.path.join(base_dir, "optimal_k_evaluation.csv")).to_dict(orient='records')
    cm = pd.read_csv(os.path.join(base_dir, "validation_confusion_matrix.csv"), index_col=0).to_dict()
    agreement = pd.read_csv(os.path.join(base_dir, "validation_agreement_metrics.csv")).to_dict(orient='records')[0]
    profiles = pd.read_csv(os.path.join(base_dir, "risk_tier_profile_summary.csv"), index_col=0).round(2).to_dict(orient='index')
    
    return {
        'optimal_k_evaluation': k_eval,
        'confusion_matrix': cm,
        'agreement_metrics': agreement,
        'tier_profiles': profiles,
        'pca_explained_variance': [round(float(v), 4) for v in MODELS['pca'].explained_variance_ratio_]
    }

# Mount static web directory
app.mount("/", StaticFiles(directory="static", html=True), name="static")

def open_browser():
    webbrowser.open_new_tab("http://127.0.0.1:8000")

if __name__ == "__main__":
    load_cached_models()
    print("=" * 70)
    print(" 🚀 STARTING DISASTER RISK HABITATION ZONING WEB APPLICATION ")
    print(" Backend: FastAPI + Uvicorn | Frontend: Modern Glassmorphic SPA ")
    print(" Web Address: http://127.0.0.1:8000 ")
    print("=" * 70)
    
    # Auto-open browser in a separate thread
    threading.Timer(1.5, open_browser).start()
    
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=False)
