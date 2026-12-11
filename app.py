"""
Interactive Streamlit Dashboard
Disaster Risk Habitation Clustering & Carrying-Capacity Validation System
"""

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from src.clustering import RISK_TIER_ORDER
from src.feature_engineering import ALL_MODEL_FEATURES, FEATURE_GROUPS

# Set page configuration
st.set_page_config(
    page_title="Disaster Risk Habitation Zoning & Carrying-Capacity DSS",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1e293b;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #64748b;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    .stAlert {
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    data_path = "data/processed/habitations_clustered.csv"
    if not os.path.exists(data_path):
        return None
    return pd.read_csv(data_path)

@st.cache_resource
def load_models():
    scaler_path = "data/processed/feature_scaler.joblib"
    pca_path = "data/processed/pca_transformer.joblib"
    kmeans_path = "data/processed/kmeans_model.joblib"
    mapping_path = "data/processed/cluster_tier_mapping.csv"
    
    if not (os.path.exists(scaler_path) and os.path.exists(kmeans_path)):
        return None, None, None, None
        
    scaler = joblib.load(scaler_path)
    pca = joblib.load(pca_path)
    kmeans = joblib.load(kmeans_path)
    mapping_df = pd.read_csv(mapping_path)
    cluster_to_tier = dict(zip(mapping_df['cluster_id'], mapping_df['risk_tier']))
    return scaler, pca, kmeans, cluster_to_tier

df = load_data()
scaler, pca, kmeans, cluster_to_tier = load_models()

if df is None or kmeans is None:
    st.error("Dataset and models not found. Please run `python main.py` first to generate models and data.")
    st.stop()

# Sidebar Navigation
st.sidebar.title("🚨 Navigation & Controls")
page = st.sidebar.radio(
    "Select Analysis Module:",
    ["1. Executive Overview & KPIs",
     "2. Spatial Risk Tier Mapping",
     "3. Cluster Profiling & PCA Space",
     "4. Carrying-Capacity Validation Audit",
     "5. Real-Time Habitation Risk Simulator"]
)

TIER_COLORS = {
    'Tier 1 (Red Zone)': '#d62728',
    'Tier 2 (Orange Zone)': '#ff7f0e',
    'Tier 3 (Yellow Zone)': '#bcbd22',
    'Tier 4 (Green Zone)': '#2ca02c'
}

# -------------------------------------------------------------
# Module 1: Executive Overview & KPIs
# -------------------------------------------------------------
if page == "1. Executive Overview & KPIs":
    st.markdown('<div class="main-header">Disaster Risk Habitation Clustering & Carrying-Capacity DSS</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Unsupervised Machine Learning for Spatial Vulnerability Zoning (NDMA/UNDRR Framework)</div>', unsafe_allow_html=True)
    
    # KPI Row
    col1, col2, col3, col4, col5 = st.columns(5)
    total_habs = len(df)
    red_habs = (df['predicted_risk_tier'] == 'Tier 1 (Red Zone)').sum()
    red_pop = df[df['predicted_risk_tier'] == 'Tier 1 (Red Zone)']['total_population'].sum()
    deficits = (df['carrying_capacity_deficit_flag'] == 1).sum()
    red_deficit_recall = ((df['predicted_risk_tier'] == 'Tier 1 (Red Zone)') & (df['carrying_capacity_deficit_flag'] == 1)).sum() / deficits * 100
    
    col1.metric("Habitations Assessed", f"{total_habs:,}")
    col2.metric("Red-Zone Critical Habitats", f"{red_habs:,}", f"{red_habs/total_habs*100:.1f}%")
    col3.metric("Population at Critical Risk", f"{red_pop:,}")
    col4.metric("Capacity Deficits Identified", f"{deficits:,}", f"{deficits/total_habs*100:.1f}%")
    col5.metric("Red-Zone Deficit Capture", f"{red_deficit_recall:.1f}%", "Sensitivity")
    
    st.divider()
    
    col_left, col_right = st.columns([1, 1])
    
    with col_left:
        st.subheader("📊 Habitation Breakdown by Risk Tier")
        tier_counts = df['predicted_risk_tier'].value_counts()[RISK_TIER_ORDER].reset_index()
        tier_counts.columns = ['Risk Tier', 'Habitation Count']
        
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.barplot(
            data=tier_counts,
            x='Risk Tier',
            y='Habitation Count',
            palette=[TIER_COLORS[t] for t in RISK_TIER_ORDER],
            ax=ax
        )
        ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha='right')
        for p in ax.patches:
            ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2., p.get_height()),
                        ha='center', va='bottom', fontsize=10, fontweight='bold', xytext=(0, 3),
                        textcoords='offset points')
        st.pyplot(fig)
        
    with col_right:
        st.subheader("🗺️ Typology Vulnerability Distribution")
        typo_tier = pd.crosstab(df['typology'], df['predicted_risk_tier'])[RISK_TIER_ORDER]
        fig2, ax2 = plt.subplots(figsize=(8, 4.5))
        typo_tier.plot(kind='bar', stacked=True, color=[TIER_COLORS[t] for t in RISK_TIER_ORDER], ax=ax2)
        ax2.set_xlabel("Geographic Typology", fontweight='bold')
        ax2.set_ylabel("Habitations Count", fontweight='bold')
        ax2.legend(title="Risk Tier", loc='upper right')
        plt.xticks(rotation=20, ha='right')
        st.pyplot(fig2)
        
    st.info("💡 **Core Project Objective**: Automatically segment habitations across heterogeneous multi-hazard, demographic, and infrastructure features without manual subjective bias, and validate the resulting Red-Zone tiers against administrative carrying capacity.")

# -------------------------------------------------------------
# Module 2: Spatial Risk Tier Mapping
# -------------------------------------------------------------
elif page == "2. Spatial Risk Tier Mapping":
    st.subheader("🗺️ Geospatial Risk Zoning & Habitation Inspection")
    
    col_filter1, col_filter2, col_filter3 = st.columns(3)
    selected_tiers = col_filter1.multiselect("Filter Risk Tiers:", RISK_TIER_ORDER, default=RISK_TIER_ORDER)
    selected_typos = col_filter2.multiselect("Filter Typologies:", df['typology'].unique(), default=df['typology'].unique())
    only_deficit = col_filter3.checkbox("Show Only Carrying-Capacity Deficits (Critical Overload)", value=False)
    
    filtered_df = df[
        df['predicted_risk_tier'].isin(selected_tiers) &
        df['typology'].isin(selected_typos)
    ]
    if only_deficit:
        filtered_df = filtered_df[filtered_df['carrying_capacity_deficit_flag'] == 1]
        
    st.write(f"Showing **{len(filtered_df)}** of {len(df)} habitations based on active filters.")
    
    fig, ax = plt.subplots(figsize=(11, 7))
    for tier in RISK_TIER_ORDER:
        sub = filtered_df[filtered_df['predicted_risk_tier'] == tier]
        if not sub.empty:
            ax.scatter(
                sub['longitude'], sub['latitude'],
                c=TIER_COLORS[tier],
                label=f"{tier} ({len(sub)})",
                alpha=0.8,
                edgecolors='black',
                linewidths=0.5,
                s=np.clip(sub['population_density_per_sqkm'] / 180, 20, 250)
            )
            
    ax.set_xlabel("Longitude (°E)", fontweight='bold')
    ax.set_ylabel("Latitude (°N)", fontweight='bold')
    ax.set_title("Geospatial Habitation Scatter (Bubble Size ~ Population Density)", fontweight='bold')
    ax.legend(title="Risk Tier", loc='upper left')
    st.pyplot(fig)
    
    st.subheader("📋 Filtered Habitations Registry")
    display_cols = [
        'habitation_id', 'habitation_name', 'typology', 'predicted_risk_tier',
        'authority_risk_tier', 'total_population', 'population_density_per_sqkm',
        'authority_carrying_capacity_score', 'dist_to_red_zone_centroid'
    ]
    st.dataframe(filtered_df[display_cols].sort_values(by='dist_to_red_zone_centroid'), use_container_width=True)

# -------------------------------------------------------------
# Module 3: Cluster Profiling & PCA Space
# -------------------------------------------------------------
elif page == "3. Cluster Profiling & PCA Space":
    st.subheader("🔬 Cluster Profiling & PCA Latent Space Analysis")
    
    col_pca1, col_pca2 = st.columns([1, 1])
    
    with col_pca1:
        st.markdown("**PCA Projection of Habitations**")
        fig, ax = plt.subplots(figsize=(8, 6))
        for tier in RISK_TIER_ORDER:
            sub = df[df['predicted_risk_tier'] == tier]
            ax.scatter(sub['PCA_1'], sub['PCA_2'], c=TIER_COLORS[tier], label=tier, alpha=0.75, s=40)
        ax.set_xlabel("PCA 1 (Hazard & Demographic Stress)", fontweight='bold')
        ax.set_ylabel("PCA 2 (Infrastructure Coping Capacity)", fontweight='bold')
        ax.set_title("Latent Clustering Space", fontweight='bold')
        ax.legend()
        st.pyplot(fig)
        
    with col_pca2:
        st.markdown("**Centroid Feature Contrasts**")
        summary_path = "data/processed/risk_tier_profile_summary.csv"
        if os.path.exists(summary_path):
            summary_df = pd.read_csv(summary_path, index_col=0)
            st.dataframe(summary_df.round(2).T, use_container_width=True)
            
    st.divider()
    st.subheader("📈 Optimal k Evaluation Metrics (Elbow & Silhouette)")
    eval_path = "data/processed/optimal_k_evaluation.csv"
    if os.path.exists(eval_path):
        eval_df = pd.read_csv(eval_path)
        col_t1, col_t2 = st.columns([1, 2])
        col_t1.dataframe(eval_df, use_container_width=True)
        with col_t2:
            fig_el, ax_el1 = plt.subplots(figsize=(8, 4))
            ax_el1.plot(eval_df['k'], eval_df['inertia_wcss'], 'b-o', label='Inertia (WCSS)')
            ax_el1.set_xlabel('k clusters')
            ax_el1.set_ylabel('Inertia', color='b')
            ax_el2 = ax_el1.twinx()
            ax_el2.plot(eval_df['k'], eval_df['silhouette_score'], 'g-s', label='Silhouette Score')
            ax_el2.set_ylabel('Silhouette', color='g')
            ax_el1.axvline(4, color='crimson', linestyle='--', label='k=4 (Selected)')
            st.pyplot(fig_el)

# -------------------------------------------------------------
# Module 4: Carrying-Capacity Validation Audit
# -------------------------------------------------------------
elif page == "4. Carrying-Capacity Validation Audit":
    st.subheader("⚖️ Validation Against Disaster Authority Assessments")
    
    col_cm, col_rep = st.columns([1, 1])
    
    with col_cm:
        st.markdown("**Ground-Truth Confusion Matrix**")
        cm_path = "data/processed/validation_confusion_matrix.csv"
        if os.path.exists(cm_path):
            cm_df = pd.read_csv(cm_path, index_col=0)
            fig_cm, ax_cm = plt.subplots(figsize=(7, 6))
            sns.heatmap(cm_df, annot=True, fmt='d', cmap='YlOrRd', ax=ax_cm, square=True)
            ax_cm.set_xlabel("Unsupervised Predicted Tier", fontweight='bold')
            ax_cm.set_ylabel("Disaster Authority Assessment", fontweight='bold')
            plt.xticks(rotation=20, ha='right')
            st.pyplot(fig_cm)
            
    with col_rep:
        st.markdown("**Agreement Metrics & Carrying-Capacity Stress**")
        agr_path = "data/processed/validation_agreement_metrics.csv"
        if os.path.exists(agr_path):
            agr_df = pd.read_csv(agr_path)
            st.dataframe(agr_df.T.rename(columns={0: 'Metric Value'}), use_container_width=True)
            
        fig_bx, ax_bx = plt.subplots(figsize=(7, 4))
        sns.boxplot(x='predicted_risk_tier', y='authority_carrying_capacity_score', data=df,
                    order=RISK_TIER_ORDER, palette=[TIER_COLORS[t] for t in RISK_TIER_ORDER], ax=ax_bx)
        ax_bx.axhline(36.0, color='red', linestyle='--', label='Critical Deficit (<36)')
        ax_bx.set_title("Carrying-Capacity Distribution Across Tiers", fontweight='bold')
        ax_bx.set_ylabel("Capacity Score (0-100)")
        plt.xticks(rotation=15, ha='right')
        st.pyplot(fig_bx)
        
    st.divider()
    st.subheader("🔍 Hidden Vulnerability Audit")
    st.caption("Habitations where unsupervised ML detected critical multi-hazard stress overlooked by standard authority checklists.")
    disc_path = "data/processed/validation_hidden_vulnerabilities.csv"
    if os.path.exists(disc_path):
        disc_df = pd.read_csv(disc_path)
        under_assessed = disc_df[disc_df['discrepancy_category'] == 'Under-Assessed by Authority (Hidden Risk Detected)']
        st.warning(f"Found **{len(under_assessed)} habitations** with latent Red-Zone risks requiring urgent NDRF/SDMA re-inspection.")
        st.dataframe(under_assessed[[
            'habitation_id', 'habitation_name', 'typology', 'predicted_risk_tier', 'authority_risk_tier',
            'population_density_per_sqkm', 'emergency_response_time_minutes', 'evacuation_shelter_capacity_per_1k',
            'authority_carrying_capacity_score'
        ]], use_container_width=True)

# -------------------------------------------------------------
# Module 5: Real-Time Habitation Risk Simulator
# -------------------------------------------------------------
elif page == "5. Real-Time Habitation Risk Simulator":
    st.subheader("🧪 Real-Time Habitation Risk Simulator & What-If Stress Testing")
    st.markdown("Input parameter profile for a custom or proposed habitation settlement to evaluate its unsupervised risk tier and carrying-capacity safety threshold.")
    
    with st.form("habitation_simulator_form"):
        col_s1, col_s2, col_s3 = st.columns(3)
        
        with col_s1:
            st.markdown("### 🌊 Multi-Hazard Exposure")
            f_flood = st.slider("Flood Susceptibility Index (0-1)", 0.0, 1.0, 0.65, 0.01)
            f_pga = st.slider("Seismic Hazard PGA (g)", 0.05, 0.45, 0.25, 0.01)
            f_landslide = st.slider("Landslide Hazard Score (0-1)", 0.0, 1.0, 0.40, 0.01)
            f_cyclone = st.slider("Cyclone Surge Risk (0-1)", 0.0, 1.0, 0.50, 0.01)
            f_drought = st.slider("Drought Aridity Index (0-1)", 0.0, 1.0, 0.20, 0.01)
            
        with col_s2:
            st.markdown("### 👥 Demographic Vulnerability")
            f_pop_density = st.number_input("Population Density (people/km²)", 100, 50000, 6500, step=100)
            f_dependency = st.slider("Elderly/Child Dependency Ratio", 0.05, 0.50, 0.25, 0.01)
            f_housing = st.slider("Informal/Kutcha Housing Ratio", 0.05, 0.85, 0.45, 0.01)
            f_floating_ratio = st.slider("Floating / Commuter Ratio", 0.0, 1.0, 0.25, 0.05)
            f_floating = f_pop_density * f_floating_ratio
            
        with col_s3:
            st.markdown("### 🏥 Infrastructure Coping Capacity")
            f_shelter = st.slider("Shelter Spaces per 1,000 residents", 0.0, 40.0, 8.0, 0.5)
            f_beds = st.slider("Hospital Beds per 10,000 residents", 1.0, 50.0, 12.0, 0.5)
            f_roads = st.slider("All-Weather Road Connectivity (%)", 10.0, 100.0, 50.0, 1.0)
            f_resp_time = st.slider("EMS / NDRF Response Time (minutes)", 10.0, 150.0, 65.0, 1.0)
            f_power = st.slider("Backup Power Resilience (%)", 10.0, 100.0, 45.0, 1.0)
            f_drainage = st.slider("Drainage Clearance Capacity (%)", 10.0, 100.0, 40.0, 1.0)
            
        submit = st.form_submit_button("Run Unsupervised Risk Classification", use_container_width=True)
        
    if submit:
        # Construct feature vector
        sample_dict = {
            'flood_susceptibility_index': f_flood,
            'seismic_hazard_pga': f_pga,
            'landslide_hazard_score': f_landslide,
            'cyclone_surge_risk': f_cyclone,
            'drought_aridity_index': f_drought,
            'population_density_per_sqkm': np.log1p(f_pop_density),
            'elderly_child_dependency_ratio': f_dependency,
            'informal_kutcha_housing_ratio': f_housing,
            'nighttime_floating_pop_density': np.log1p(f_floating),
            'evacuation_shelter_capacity_per_1k': f_shelter,
            'hospital_beds_per_10k': f_beds,
            'all_weather_road_connectivity_pct': f_roads,
            'emergency_response_time_minutes': np.log1p(f_resp_time),
            'backup_power_telecom_resilience_pct': f_power,
            'drainage_clearance_capacity_pct': f_drainage
        }
        
        sample_raw = np.array([[sample_dict[col] for col in ALL_MODEL_FEATURES]])
        sample_scaled = scaler.transform(sample_raw)
        
        # Predict cluster
        pred_cluster = kmeans.predict(sample_scaled)[0]
        pred_tier = cluster_to_tier[pred_cluster]
        
        # Distance to Red Zone centroid
        mapping_df = pd.read_csv("data/processed/cluster_tier_mapping.csv")
        red_c_id = mapping_df[mapping_df['risk_tier'] == 'Tier 1 (Red Zone)']['cluster_id'].values[0]
        red_centroid = kmeans.cluster_centers_[red_c_id]
        dist_to_red = float(np.linalg.norm(sample_scaled - red_centroid))
        
        st.divider()
        st.subheader("🎯 Model Prediction Results")
        
        res_col1, res_col2, res_col3 = st.columns(3)
        res_col1.metric("Predicted Disaster Risk Tier", pred_tier)
        res_col2.metric("Proximity to Red-Zone Centroid (d)", f"{dist_to_red:.3f}")
        
        # Carrying Capacity Deficit Alert
        if pred_tier == 'Tier 1 (Red Zone)':
            res_col3.error("CRITICAL DEFICIT: Overwhelmed Capacity")
            st.error("""
            🚨 **RED-ZONE EMERGENCY WARNING**: The input habitation demonstrates critical multi-hazard exposure and demographic strain that drastically outstrips its evacuation and medical infrastructure. Immediate structural retrofitting and pre-disaster evacuation protocol required.
            """)
        elif pred_tier == 'Tier 2 (Orange Zone)':
            res_col3.warning("CONSTRAINED: Vulnerability Alert")
            st.warning("⚠️ **ORANGE-ZONE HIGH VULNERABILITY**: Moderate-to-high coping deficit. Infrastructure will be strained under peak hazard impact.")
        elif pred_tier == 'Tier 3 (Yellow Zone)':
            res_col3.info("MONITORED: Standard Resilience")
            st.info("ℹ️ **YELLOW-ZONE MONITORED**: Infrastructure is sufficient for moderate hazards, but response protocols must be maintained.")
        else:
            res_col3.success("RESILIENT: High Carrying Capacity")
            st.success("✅ **GREEN-ZONE RESILIENT**: High coping capacity and low hazard vulnerability.")
