"""
Habitation Disaster Feature Dataset Generator
Compiles multi-hazard exposure, population density & vulnerability, and infrastructure capacity features
along with Disaster Authority carrying-capacity benchmarks.
"""

import numpy as np
import pandas as pd
import os

def generate_habitation_disaster_dataset(n_samples: int = 1500, random_state: int = 42) -> pd.DataFrame:
    """
    Synthesizes a realistic geospatial dataset of habitations across 5 geographical typologies.
    
    Features compiled:
    1. Hazard Exposure:
       - flood_susceptibility_index (0.0 to 1.0)
       - seismic_hazard_pga (0.05g to 0.45g)
       - landslide_hazard_score (0.0 to 1.0)
       - cyclone_surge_risk (0.0 to 1.0)
       - drought_aridity_index (0.0 to 1.0)
    2. Population Density & Social Vulnerability:
       - population_density_per_sqkm (people/km^2)
       - total_population (count)
       - area_sqkm (km^2)
       - elderly_child_dependency_ratio (ratio 0-1)
       - informal_kutcha_housing_ratio (ratio 0-1)
       - nighttime_floating_pop_density (people/km^2)
    3. Infrastructure & Coping Capacity:
       - evacuation_shelter_capacity_per_1k (beds/spaces per 1000 residents)
       - hospital_beds_per_10k (critical care beds per 10000 residents within reach)
       - all_weather_road_connectivity_pct (% of all-weather paved roads)
       - emergency_response_time_minutes (time for NDRF/SDRF/EMS dispatch in mins)
       - backup_power_telecom_resilience_pct (% of vital nodes with microgrid/generator)
       - drainage_clearance_capacity_pct (% capacity to evacuate 100mm/hr precipitation)
    4. Disaster Authority Carrying-Capacity Benchmark:
       - authority_carrying_capacity_score (0 - 100)
       - authority_risk_tier ('Red-Zone Tier 1', 'Orange-Zone Tier 2', 'Yellow-Zone Tier 3', 'Green-Zone Tier 4')
       - carrying_capacity_deficit_flag (1 if hazard load exceeds coping capacity, 0 otherwise)
    """
    np.random.seed(random_state)
    
    typologies = ['Coastal Marine', 'Riverine Basin', 'Highland Slopes', 'Dense Urban Ward', 'Arid Plains']
    typo_probs = [0.22, 0.28, 0.18, 0.20, 0.12]
    
    selected_typo = np.random.choice(typologies, size=n_samples, p=typo_probs)
    
    # Initialize arrays
    habitation_ids = [f"HAB-{i+1:05d}" for i in range(n_samples)]
    habitation_names = [f"{typo[:4].upper()}-Loc-{i+1:04d}" for i, typo in enumerate(selected_typo)]
    
    # Coordinates (Simulated regional district bounded bounding box)
    base_lat, base_lon = 18.5, 78.5
    lats = base_lat + np.random.uniform(-3.5, 3.5, size=n_samples)
    lons = base_lon + np.random.uniform(-3.5, 3.5, size=n_samples)
    
    # Feature vectors initialized
    flood_susceptibility = np.zeros(n_samples)
    seismic_pga = np.zeros(n_samples)
    landslide_score = np.zeros(n_samples)
    cyclone_risk = np.zeros(n_samples)
    drought_index = np.zeros(n_samples)
    
    pop_density = np.zeros(n_samples)
    area_sqkm = np.zeros(n_samples)
    dependency_ratio = np.zeros(n_samples)
    informal_housing = np.zeros(n_samples)
    floating_pop_density = np.zeros(n_samples)
    
    shelter_cap = np.zeros(n_samples)
    hospital_beds = np.zeros(n_samples)
    road_conn = np.zeros(n_samples)
    response_time = np.zeros(n_samples)
    power_resilience = np.zeros(n_samples)
    drainage_cap = np.zeros(n_samples)
    
    for i, typo in enumerate(selected_typo):
        if typo == 'Coastal Marine':
            flood_susceptibility[i] = np.clip(np.random.beta(5, 3), 0.05, 0.98)
            seismic_pga[i] = np.clip(np.random.normal(0.16, 0.04), 0.05, 0.35)
            landslide_score[i] = np.clip(np.random.beta(1.5, 8), 0.01, 0.30)
            cyclone_risk[i] = np.clip(np.random.beta(7, 2), 0.40, 0.99)
            drought_index[i] = np.clip(np.random.beta(2, 6), 0.02, 0.45)
            
            pop_density[i] = np.clip(np.random.lognormal(7.8, 0.7), 400, 16000)
            area_sqkm[i] = np.clip(np.random.gamma(4, 2.5), 1.5, 35.0)
            dependency_ratio[i] = np.clip(np.random.normal(0.24, 0.06), 0.10, 0.45)
            informal_housing[i] = np.clip(np.random.beta(4, 4), 0.15, 0.75)
            floating_pop_density[i] = pop_density[i] * np.random.uniform(0.10, 0.35)
            
            shelter_cap[i] = np.clip(np.random.normal(16, 6), 1.0, 42.0)
            hospital_beds[i] = np.clip(np.random.normal(18, 7), 3.0, 40.0)
            road_conn[i] = np.clip(np.random.normal(64, 15), 15.0, 95.0)
            response_time[i] = np.clip(np.random.normal(45, 14), 18.0, 110.0)
            power_resilience[i] = np.clip(np.random.normal(55, 18), 10.0, 92.0)
            drainage_cap[i] = np.clip(np.random.normal(48, 16), 12.0, 90.0)
            
        elif typo == 'Riverine Basin':
            flood_susceptibility[i] = np.clip(np.random.beta(8, 2), 0.55, 0.99)
            seismic_pga[i] = np.clip(np.random.normal(0.20, 0.06), 0.08, 0.38)
            landslide_score[i] = np.clip(np.random.beta(2, 5), 0.05, 0.50)
            cyclone_risk[i] = np.clip(np.random.beta(3, 5), 0.05, 0.60)
            drought_index[i] = np.clip(np.random.beta(1.8, 6), 0.01, 0.40)
            
            pop_density[i] = np.clip(np.random.lognormal(8.1, 0.65), 800, 22000)
            area_sqkm[i] = np.clip(np.random.gamma(5, 2.0), 2.0, 30.0)
            dependency_ratio[i] = np.clip(np.random.normal(0.28, 0.05), 0.12, 0.48)
            informal_housing[i] = np.clip(np.random.beta(5, 3), 0.25, 0.85)
            floating_pop_density[i] = pop_density[i] * np.random.uniform(0.15, 0.40)
            
            shelter_cap[i] = np.clip(np.random.normal(11, 5), 0.5, 30.0)
            hospital_beds[i] = np.clip(np.random.normal(14, 6), 2.0, 35.0)
            road_conn[i] = np.clip(np.random.normal(52, 18), 10.0, 90.0)
            response_time[i] = np.clip(np.random.normal(58, 18), 22.0, 130.0)
            power_resilience[i] = np.clip(np.random.normal(45, 16), 10.0, 85.0)
            drainage_cap[i] = np.clip(np.random.normal(38, 14), 8.0, 80.0)
            
        elif typo == 'Highland Slopes':
            flood_susceptibility[i] = np.clip(np.random.beta(2, 6), 0.02, 0.45)
            seismic_pga[i] = np.clip(np.random.normal(0.32, 0.06), 0.15, 0.45)
            landslide_score[i] = np.clip(np.random.beta(8, 2), 0.60, 0.99)
            cyclone_risk[i] = np.clip(np.random.beta(1.5, 7), 0.01, 0.35)
            drought_index[i] = np.clip(np.random.beta(2, 5), 0.02, 0.48)
            
            pop_density[i] = np.clip(np.random.lognormal(6.2, 0.6), 150, 3500)
            area_sqkm[i] = np.clip(np.random.gamma(6, 3.5), 4.0, 50.0)
            dependency_ratio[i] = np.clip(np.random.normal(0.31, 0.06), 0.14, 0.50)
            informal_housing[i] = np.clip(np.random.beta(4.5, 3.5), 0.20, 0.78)
            floating_pop_density[i] = pop_density[i] * np.random.uniform(0.05, 0.25)
            
            shelter_cap[i] = np.clip(np.random.normal(8, 4), 0.2, 24.0)
            hospital_beds[i] = np.clip(np.random.normal(9, 4), 1.0, 22.0)
            road_conn[i] = np.clip(np.random.normal(38, 14), 10.0, 75.0)
            response_time[i] = np.clip(np.random.normal(82, 22), 35.0, 150.0)
            power_resilience[i] = np.clip(np.random.normal(35, 15), 5.0, 78.0)
            drainage_cap[i] = np.clip(np.random.normal(62, 16), 18.0, 95.0)
            
        elif typo == 'Dense Urban Ward':
            flood_susceptibility[i] = np.clip(np.random.beta(4, 4), 0.15, 0.85)
            seismic_pga[i] = np.clip(np.random.normal(0.22, 0.05), 0.10, 0.38)
            landslide_score[i] = np.clip(np.random.beta(1.2, 9), 0.01, 0.20)
            cyclone_risk[i] = np.clip(np.random.beta(3, 4), 0.10, 0.70)
            drought_index[i] = np.clip(np.random.beta(3, 5), 0.08, 0.55)
            
            pop_density[i] = np.clip(np.random.lognormal(9.6, 0.5), 4500, 48000)
            area_sqkm[i] = np.clip(np.random.gamma(2.5, 1.2), 0.6, 8.5)
            dependency_ratio[i] = np.clip(np.random.normal(0.20, 0.04), 0.08, 0.36)
            informal_housing[i] = np.clip(np.random.beta(3.5, 4.5), 0.10, 0.68)
            floating_pop_density[i] = pop_density[i] * np.random.uniform(0.30, 0.75)
            
            shelter_cap[i] = np.clip(np.random.normal(7, 3), 0.5, 20.0)
            hospital_beds[i] = np.clip(np.random.normal(28, 8), 8.0, 50.0)
            road_conn[i] = np.clip(np.random.normal(82, 10), 45.0, 99.0)
            response_time[i] = np.clip(np.random.normal(28, 9), 10.0, 65.0)
            power_resilience[i] = np.clip(np.random.normal(74, 12), 35.0, 98.0)
            drainage_cap[i] = np.clip(np.random.normal(42, 16), 10.0, 85.0)
            
        else: # Arid Plains
            flood_susceptibility[i] = np.clip(np.random.beta(1.5, 8), 0.01, 0.30)
            seismic_pga[i] = np.clip(np.random.normal(0.12, 0.03), 0.05, 0.22)
            landslide_score[i] = np.clip(np.random.beta(1.1, 9), 0.01, 0.15)
            cyclone_risk[i] = np.clip(np.random.beta(1.8, 7), 0.01, 0.35)
            drought_index[i] = np.clip(np.random.beta(8, 2), 0.62, 0.99)
            
            pop_density[i] = np.clip(np.random.lognormal(6.5, 0.5), 250, 4500)
            area_sqkm[i] = np.clip(np.random.gamma(7, 4.0), 6.0, 60.0)
            dependency_ratio[i] = np.clip(np.random.normal(0.26, 0.05), 0.10, 0.42)
            informal_housing[i] = np.clip(np.random.beta(3.8, 4.2), 0.15, 0.70)
            floating_pop_density[i] = pop_density[i] * np.random.uniform(0.05, 0.20)
            
            shelter_cap[i] = np.clip(np.random.normal(14, 5), 1.0, 32.0)
            hospital_beds[i] = np.clip(np.random.normal(12, 5), 2.0, 28.0)
            road_conn[i] = np.clip(np.random.normal(68, 14), 25.0, 95.0)
            response_time[i] = np.clip(np.random.normal(52, 16), 20.0, 115.0)
            power_resilience[i] = np.clip(np.random.normal(58, 16), 18.0, 92.0)
            drainage_cap[i] = np.clip(np.random.normal(70, 14), 25.0, 98.0)

    total_pop = np.round(pop_density * area_sqkm).astype(int)
    
    # -------------------------------------------------------------
    # Multi-Hazard Exposure Composite Index (MHEI)
    # Weights based on disaster damage propensity (UNDRR baseline)
    # -------------------------------------------------------------
    mhei = (
        0.30 * flood_susceptibility +
        0.20 * (seismic_pga / 0.45) +
        0.20 * landslide_score +
        0.18 * cyclone_risk +
        0.12 * drought_index
    )
    
    # -------------------------------------------------------------
    # Population Vulnerability Index (PVI)
    # Scaled logarithmically for high-density habitations
    # -------------------------------------------------------------
    log_pop_norm = (np.log1p(pop_density) - np.log1p(150)) / (np.log1p(48000) - np.log1p(150))
    pvi = (
        0.40 * np.clip(log_pop_norm, 0, 1) +
        0.30 * informal_housing +
        0.20 * (dependency_ratio / 0.50) +
        0.10 * np.clip(floating_pop_density / (pop_density + 1e-5), 0, 1)
    )
    
    # -------------------------------------------------------------
    # Infrastructure Coping Capacity Index (ICCI)
    # Measures the protective and evacuation threshold
    # -------------------------------------------------------------
    shelter_norm = np.clip(shelter_cap / 35.0, 0, 1)
    hospital_norm = np.clip(hospital_beds / 40.0, 0, 1)
    road_norm = np.clip(road_conn / 100.0, 0, 1)
    response_norm = np.clip((140.0 - response_time) / 120.0, 0, 1)
    power_norm = np.clip(power_resilience / 100.0, 0, 1)
    drainage_norm = np.clip(drainage_cap / 100.0, 0, 1)
    
    icci = (
        0.22 * shelter_norm +
        0.20 * hospital_norm +
        0.18 * road_norm +
        0.16 * response_norm +
        0.12 * power_norm +
        0.12 * drainage_norm
    )
    
    # -------------------------------------------------------------
    # Disaster Authority Carrying-Capacity Stress Assessment
    # Carrying capacity score = Capacity - Hazard Demand Shock
    # High score = High resilience, Low score = High vulnerability / Deficit
    # -------------------------------------------------------------
    # Hazard stress demand
    hazard_stress = 0.55 * mhei + 0.45 * pvi
    
    # Authority Carrying Capacity Score (0 to 100)
    # Higher = safer/more resilient capacity; Lower = overwhelmed capacity
    raw_capacity_score = 100.0 * (0.60 * icci - 0.40 * hazard_stress + 0.40)
    # Add minor institutional assessment noise
    authority_score = np.clip(raw_capacity_score + np.random.normal(0, 3.5, size=n_samples), 5.0, 98.0)
    
    # Risk-Capacity Gap: Stress exceeding capacity indicates carrying-capacity deficit
    stress_capacity_gap = hazard_stress - icci
    deficit_flag = (stress_capacity_gap > 0.02).astype(int)
    
    # Authority Risk Tiers (Calibrated 4-Tier Assessment Distribution):
    # Tier 1 (Red Zone): Critical Carrying-Capacity Deficit, High multi-hazard load, Low resilience
    # Tier 2 (Orange Zone): High Risk, Constrained Coping Capacity
    # Tier 3 (Yellow Zone): Moderate Risk, Balanced Capacity
    # Tier 4 (Green Zone): Low Risk, High Carrying-Capacity Reserve
    q25 = np.percentile(authority_score, 25)
    q50 = np.percentile(authority_score, 50)
    q75 = np.percentile(authority_score, 75)
    
    tier_conditions = [
        (authority_score < q25),
        (authority_score >= q25) & (authority_score < q50),
        (authority_score >= q50) & (authority_score < q75),
        (authority_score >= q75)
    ]
    tier_labels = ['Tier 1 (Red Zone)', 'Tier 2 (Orange Zone)', 'Tier 3 (Yellow Zone)', 'Tier 4 (Green Zone)']
    authority_risk_tier = np.select(tier_conditions, tier_labels, default='Tier 3 (Yellow Zone)')
    
    df = pd.DataFrame({
        'habitation_id': habitation_ids,
        'habitation_name': habitation_names,
        'typology': selected_typo,
        'latitude': np.round(lats, 4),
        'longitude': np.round(lons, 4),
        'area_sqkm': np.round(area_sqkm, 2),
        'total_population': total_pop,
        # Hazard features
        'flood_susceptibility_index': np.round(flood_susceptibility, 4),
        'seismic_hazard_pga': np.round(seismic_pga, 4),
        'landslide_hazard_score': np.round(landslide_score, 4),
        'cyclone_surge_risk': np.round(cyclone_risk, 4),
        'drought_aridity_index': np.round(drought_index, 4),
        # Population features
        'population_density_per_sqkm': np.round(pop_density, 1),
        'elderly_child_dependency_ratio': np.round(dependency_ratio, 4),
        'informal_kutcha_housing_ratio': np.round(informal_housing, 4),
        'nighttime_floating_pop_density': np.round(floating_pop_density, 1),
        # Infrastructure features
        'evacuation_shelter_capacity_per_1k': np.round(shelter_cap, 2),
        'hospital_beds_per_10k': np.round(hospital_beds, 2),
        'all_weather_road_connectivity_pct': np.round(road_conn, 2),
        'emergency_response_time_minutes': np.round(response_time, 1),
        'backup_power_telecom_resilience_pct': np.round(power_resilience, 2),
        'drainage_clearance_capacity_pct': np.round(drainage_cap, 2),
        # Derived synthetic composites
        'composite_hazard_exposure': np.round(mhei, 4),
        'composite_infrastructure_capacity': np.round(icci, 4),
        # Authority Carrying-Capacity benchmark
        'authority_carrying_capacity_score': np.round(authority_score, 2),
        'carrying_capacity_deficit_flag': deficit_flag,
        'authority_risk_tier': authority_risk_tier
    })
    
    return df

def save_habitation_dataset(df: pd.DataFrame, output_dir: str = "data/raw") -> str:
    """Saves generated dataset to raw data folder."""
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, "habitations_disaster_risk.csv")
    df.to_csv(filepath, index=False)
    print(f"[Dataset] Generated {len(df)} habitations across {df['typology'].nunique()} typologies.")
    print(f"[Dataset] Saved raw dataset successfully to {filepath}")
    return filepath

if __name__ == "__main__":
    df = generate_habitation_disaster_dataset(1500)
    save_habitation_dataset(df)
