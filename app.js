/* Client-Side JavaScript Logic for AegisRisk AI Web Application */

let leafletMap = null;
let mapMarkers = [];
let habitationsData = [];
let tierChart = null;
let typoChart = null;
let radarChart = null;
let optimalKChart = null;
let lastBatchPredictions = [];

const TIER_COLORS = {
    'Tier 1 (Red Zone)': '#ef4444',
    'Tier 2 (Orange Zone)': '#f59e0b',
    'Tier 3 (Yellow Zone)': '#eab308',
    'Tier 4 (Green Zone)': '#10b981'
};

document.addEventListener('DOMContentLoaded', async () => {
    await fetchSystemStats();
    await fetchHabitationsData();
    await fetchModelInsights();
    runPrediction(); // Initial prediction with default form values
});

// Tab Navigation
function switchTab(tabName) {
    document.querySelectorAll('.nav-tab').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.tab-view').forEach(v => v.classList.add('hidden'));

    const tabBtn = document.getElementById(`tab-${tabName}`);
    const tabView = document.getElementById(`view-${tabName}`);
    if (tabBtn) tabBtn.classList.add('active');
    if (tabView) tabView.classList.remove('hidden');

    if (tabName === 'map' && leafletMap) {
        setTimeout(() => { leafletMap.invalidateSize(); }, 200);
    }
}

// -------------------------------------------------------------
// 1. Fetch System Stats & Overview Charts
// -------------------------------------------------------------
async function fetchSystemStats() {
    try {
        const res = await fetch('/api/stats');
        const data = await res.json();

        document.getElementById('stat-total-habs').innerText = data.total_habitations.toLocaleString();
        document.getElementById('stat-red-habs').innerText = data.red_zone_count.toLocaleString();
        document.getElementById('stat-red-pct').innerText = `${data.red_zone_percentage}%`;
        document.getElementById('stat-red-pop').innerText = `${(data.red_zone_population / 1e6).toFixed(1)}M`;

        renderTierChart(data.tier_distribution);
        renderTypologyChart(data.typology_distribution);
    } catch (e) {
        console.error("Failed to load stats:", e);
    }
}

function renderTierChart(tierDist) {
    const ctx = document.getElementById('chart-tier-distribution').getContext('2d');
    const labels = Object.keys(tierDist);
    const counts = Object.values(tierDist);
    const colors = labels.map(l => TIER_COLORS[l] || '#94a3b8');

    if (tierChart) tierChart.destroy();
    tierChart = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: labels,
            datasets: [{
                data: counts,
                backgroundColor: colors,
                borderWidth: 0,
                hoverOffset: 6
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: { color: '#94a3b8', font: { family: 'Plus Jakarta Sans', size: 11 } }
                }
            },
            cutout: '72%'
        }
    });
}

function renderTypologyChart(typoDist) {
    const ctx = document.getElementById('chart-typology-distribution').getContext('2d');
    const labels = Object.keys(typoDist);
    const counts = Object.values(typoDist);

    if (typoChart) typoChart.destroy();
    typoChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                data: counts,
                backgroundColor: '#3b82f6',
                borderRadius: 8
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                x: { ticks: { color: '#94a3b8', font: { size: 10 } }, grid: { display: false } },
                y: { ticks: { color: '#64748b', font: { size: 10 } }, grid: { color: '#1e293b' } }
            }
        }
    });
}

// -------------------------------------------------------------
// 2. Interactive Leaflet GIS Map
// -------------------------------------------------------------
async function fetchHabitationsData() {
    try {
        const res = await fetch('/api/habitations?limit=1500');
        const json = await res.json();
        habitationsData = json.habitations;
        initMap();
    } catch (e) {
        console.error("Failed to load habitations:", e);
    }
}

function initMap() {
    if (!habitationsData.length) return;

    if (!leafletMap) {
        leafletMap = L.map('gis-map', {
            center: [18.5, 78.5],
            zoom: 7,
            zoomControl: true
        });

        L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png', {
            attribution: '&copy; CartoDB & OpenStreetMap',
            maxZoom: 18
        }).addTo(leafletMap);
    }

    renderMarkers(habitationsData);
}

function renderMarkers(records) {
    mapMarkers.forEach(m => leafletMap.removeLayer(m));
    mapMarkers = [];

    records.forEach(hab => {
        const color = TIER_COLORS[hab.predicted_risk_tier] || '#94a3b8';
        const radius = Math.min(Math.max(hab.population_density_per_sqkm / 800, 4), 16);

        const circle = L.circleMarker([hab.latitude, hab.longitude], {
            radius: radius,
            fillColor: color,
            color: '#ffffff',
            weight: 0.5,
            opacity: 0.8,
            fillOpacity: 0.75
        });

        const popupContent = `
            <div style="font-family: 'Plus Jakarta Sans', sans-serif; color: #0f172a; min-width: 180px;">
                <div style="font-size: 11px; font-weight: 800; text-transform: uppercase; color: ${color};">${hab.predicted_risk_tier}</div>
                <div style="font-size: 14px; font-weight: 700; margin-bottom: 4px;">${hab.habitation_name}</div>
                <div style="font-size: 11px; color: #475569; margin-bottom: 2px;"><strong>Typology:</strong> ${hab.typology}</div>
                <div style="font-size: 11px; color: #475569; margin-bottom: 2px;"><strong>Population:</strong> ${hab.total_population.toLocaleString()}</div>
                <div style="font-size: 11px; color: #475569; margin-bottom: 2px;"><strong>Capacity Score:</strong> ${hab.authority_carrying_capacity_score}/100</div>
                <div style="font-size: 11px; color: #475569;"><strong>Red Dist:</strong> ${hab.dist_to_red_zone_centroid}</div>
            </div>
        `;

        circle.bindPopup(popupContent);
        circle.addTo(leafletMap);
        mapMarkers.push(circle);
    });

    document.getElementById('map-marker-count').innerText = `Showing ${records.length} habitations`;
}

function filterMapMarkers() {
    const tierFilter = document.getElementById('map-filter-tier').value;
    const typoFilter = document.getElementById('map-filter-typo').value;
    const searchVal = document.getElementById('map-search').value.toLowerCase().trim();

    const filtered = habitationsData.filter(h => {
        const matchTier = (tierFilter === "All" || h.predicted_risk_tier === tierFilter);
        const matchTypo = (typoFilter === "All" || h.typology === typoFilter);
        const matchSearch = (!searchVal || h.habitation_name.toLowerCase().includes(searchVal) || h.habitation_id.toLowerCase().includes(searchVal));
        return matchTier && matchTypo && matchSearch;
    });

    renderMarkers(filtered);
}

// -------------------------------------------------------------
// 3. Real-Time Risk Simulator Logic
// -------------------------------------------------------------
function updateVal(id, val, suffix = '') {
    const el = document.getElementById(`val-${id}`);
    if (el) el.innerText = val + suffix;
}

const PRESETS = {
    coastal_storm: {
        flood: 0.85, pga: 0.15, landslide: 0.10, cyclone: 0.95, drought: 0.10,
        pop_density: 12000, dependency: 0.28, housing: 0.60, floating: 0.35,
        shelter: 8.0, beds: 10.0, roads: 40, response: 80, power: 35, drainage: 30,
        name: "Coastal-Barrier-Ward"
    },
    urban_slum: {
        flood: 0.78, pga: 0.22, landslide: 0.05, cyclone: 0.40, drought: 0.15,
        pop_density: 38000, dependency: 0.22, housing: 0.75, floating: 0.50,
        shelter: 4.0, beds: 18.0, roads: 55, response: 50, power: 45, drainage: 20,
        name: "Riverbank-Informal-Settlement"
    },
    highland_quake: {
        flood: 0.20, pga: 0.38, landslide: 0.90, cyclone: 0.05, drought: 0.25,
        pop_density: 1800, dependency: 0.35, housing: 0.55, floating: 0.15,
        shelter: 6.0, beds: 8.0, roads: 25, response: 110, power: 30, drainage: 60,
        name: "Highland-Gorge-Hamlets"
    },
    resilient_smart: {
        flood: 0.15, pga: 0.12, landslide: 0.05, cyclone: 0.20, drought: 0.15,
        pop_density: 4500, dependency: 0.18, housing: 0.12, floating: 0.20,
        shelter: 28.0, beds: 36.0, roads: 95, response: 22, power: 85, drainage: 85,
        name: "Greenfield-Resilient-Town"
    }
};

function loadPreset(key) {
    const p = PRESETS[key];
    if (!p) return;

    document.getElementById('input-flood').value = p.flood;
    document.getElementById('input-pga').value = p.pga;
    document.getElementById('input-landslide').value = p.landslide;
    document.getElementById('input-cyclone').value = p.cyclone;
    document.getElementById('input-drought').value = p.drought;
    document.getElementById('input-pop-density').value = p.pop_density;
    document.getElementById('input-dependency').value = p.dependency;
    document.getElementById('input-housing').value = p.housing;
    document.getElementById('input-floating').value = p.floating;
    document.getElementById('input-shelter').value = p.shelter;
    document.getElementById('input-beds').value = p.beds;
    document.getElementById('input-roads').value = p.roads;
    document.getElementById('input-response').value = p.response;
    document.getElementById('input-power').value = p.power;
    document.getElementById('input-drainage').value = p.drainage;
    document.getElementById('input-hab-name').value = p.name;

    updateVal('flood', p.flood);
    updateVal('pga', p.pga, ' g');
    updateVal('landslide', p.landslide);
    updateVal('cyclone', p.cyclone);
    updateVal('drought', p.drought);
    updateVal('pop-density', p.pop_density.toLocaleString());
    updateVal('dependency', p.dependency);
    updateVal('housing', p.housing);
    updateVal('floating', Math.round(p.floating * 100) + '%');
    updateVal('shelter', p.shelter);
    updateVal('beds', p.beds);
    updateVal('roads', p.roads + '%');
    updateVal('response', p.response + ' min');
    updateVal('power', p.power + '%');
    updateVal('drainage', p.drainage + '%');

    runPrediction();
}

async function runPrediction() {
    const popDensity = parseFloat(document.getElementById('input-pop-density').value);
    const floatingRatio = parseFloat(document.getElementById('input-floating').value);

    const payload = {
        habitation_name: document.getElementById('input-hab-name').value,
        typology: "Custom Simulation",
        flood_susceptibility_index: parseFloat(document.getElementById('input-flood').value),
        seismic_hazard_pga: parseFloat(document.getElementById('input-pga').value),
        landslide_hazard_score: parseFloat(document.getElementById('input-landslide').value),
        cyclone_surge_risk: parseFloat(document.getElementById('input-cyclone').value),
        drought_aridity_index: parseFloat(document.getElementById('input-drought').value),
        population_density_per_sqkm: popDensity,
        elderly_child_dependency_ratio: parseFloat(document.getElementById('input-dependency').value),
        informal_kutcha_housing_ratio: parseFloat(document.getElementById('input-housing').value),
        nighttime_floating_pop_density: popDensity * floatingRatio,
        evacuation_shelter_capacity_per_1k: parseFloat(document.getElementById('input-shelter').value),
        hospital_beds_per_10k: parseFloat(document.getElementById('input-beds').value),
        all_weather_road_connectivity_pct: parseFloat(document.getElementById('input-roads').value),
        emergency_response_time_minutes: parseFloat(document.getElementById('input-response').value),
        backup_power_telecom_resilience_pct: parseFloat(document.getElementById('input-power').value),
        drainage_clearance_capacity_pct: parseFloat(document.getElementById('input-drainage').value)
    };

    try {
        const res = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        const out = await res.json();
        renderPredictionOutput(out, payload);
    } catch (e) {
        console.error("Prediction failed:", e);
    }
}

function renderPredictionOutput(out, input) {
    document.getElementById('out-hab-name').innerText = out.habitation_name;
    const badge = document.getElementById('out-tier-badge');
    const title = document.getElementById('out-tier-title');
    const desc = document.getElementById('out-tier-desc');
    const capScore = document.getElementById('out-capacity-score');
    const defBadge = document.getElementById('out-deficit-badge');

    badge.innerText = out.predicted_risk_tier;
    capScore.innerText = `${out.authority_carrying_capacity_score} / 100`;
    document.getElementById('out-dist-red').innerText = out.dist_to_red_zone_centroid;

    const tier = out.predicted_risk_tier;
    const color = TIER_COLORS[tier] || '#ef4444';

    if (tier === 'Tier 1 (Red Zone)') {
        badge.className = "px-3 py-1 text-xs font-extrabold rounded-full bg-red-500/20 text-red-400 border border-red-500/40";
        title.innerText = "Critical Emergency Risk Priority";
        desc.innerText = "Immediate pre-disaster evacuation protocol required; hazard load overwhelms local infrastructure.";
        capScore.className = "text-2xl font-extrabold text-red-400 font-mono";
    } else if (tier === 'Tier 2 (Orange Zone)') {
        badge.className = "px-3 py-1 text-xs font-extrabold rounded-full bg-amber-500/20 text-amber-400 border border-amber-500/40";
        title.innerText = "High Vulnerability & Strained Capacity";
        desc.innerText = "Severe coping deficit under peak hazard impact; forward emergency pre-positioning advised.";
        capScore.className = "text-2xl font-extrabold text-amber-400 font-mono";
    } else if (tier === 'Tier 3 (Yellow Zone)') {
        badge.className = "px-3 py-1 text-xs font-extrabold rounded-full bg-yellow-500/20 text-yellow-400 border border-yellow-500/40";
        title.innerText = "Moderate Risk / Monitored Status";
        desc.innerText = "Balanced infrastructure capacity; standard district preparedness and seasonal vigilance required.";
        capScore.className = "text-2xl font-extrabold text-yellow-400 font-mono";
    } else {
        badge.className = "px-3 py-1 text-xs font-extrabold rounded-full bg-emerald-500/20 text-emerald-400 border border-emerald-500/40";
        title.innerText = "Resilient / Low Risk Status";
        desc.innerText = "High protective carrying-capacity reserve; robust road connectivity and rapid emergency access.";
        capScore.className = "text-2xl font-extrabold text-emerald-400 font-mono";
    }

    if (out.carrying_capacity_deficit_flag) {
        defBadge.innerText = "CAPACITY DEFICIT SHOCK";
        defBadge.className = "text-[10px] text-red-400 font-bold uppercase";
    } else {
        defBadge.innerText = "CAPACITY ADEQUATE";
        defBadge.className = "text-[10px] text-emerald-400 font-bold uppercase";
    }

    // Directives
    const list = document.getElementById('out-recommendations-list');
    list.innerHTML = '';
    out.recommendations.forEach(r => {
        const li = document.createElement('li');
        li.className = "flex items-start space-x-2";
        li.innerHTML = `<i class="fa-solid fa-angle-right text-rose-500 mt-0.5"></i><span>${r}</span>`;
        list.appendChild(li);
    });

    // Radar Chart
    renderRadarChart(input);
}

function renderRadarChart(input) {
    const ctx = document.getElementById('chart-radar-profile').getContext('2d');

    const dataVals = [
        input.flood_susceptibility_index * 100,
        (input.seismic_hazard_pga / 0.45) * 100,
        input.landslide_hazard_score * 100,
        input.cyclone_surge_risk * 100,
        (Math.min(input.population_density_per_sqkm, 25000) / 25000) * 100,
        input.all_weather_road_connectivity_pct,
        input.backup_power_telecom_resilience_pct,
        input.drainage_clearance_capacity_pct
    ];

    if (radarChart) radarChart.destroy();
    radarChart = new Chart(ctx, {
        type: 'radar',
        data: {
            labels: ['Flood', 'Seismic', 'Landslide', 'Cyclone', 'Density', 'Roads', 'Microgrids', 'Drainage'],
            datasets: [{
                label: 'Custom Habitation',
                data: dataVals,
                backgroundColor: 'rgba(239, 68, 68, 0.25)',
                borderColor: '#ef4444',
                pointBackgroundColor: '#ef4444',
                borderWidth: 2
            }, {
                label: 'District Average',
                data: [50, 45, 30, 35, 40, 60, 55, 50],
                backgroundColor: 'rgba(148, 163, 184, 0.1)',
                borderColor: '#94a3b8',
                borderDash: [4, 4],
                pointBackgroundColor: '#94a3b8',
                borderWidth: 1.5
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { position: 'bottom', labels: { color: '#94a3b8', font: { size: 10 } } }
            },
            scales: {
                r: {
                    angleLines: { color: '#1e293b' },
                    grid: { color: '#1e293b' },
                    pointLabels: { color: '#cbd5e1', font: { size: 10 } },
                    ticks: { display: false, max: 100, min: 0 }
                }
            }
        }
    });
}

// -------------------------------------------------------------
// 4. Batch CSV Audit
// -------------------------------------------------------------
const dropZone = document.getElementById('drop-zone');
['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
    dropZone.addEventListener(eventName, e => { e.preventDefault(); e.stopPropagation(); }, false);
});
['dragenter', 'dragover'].forEach(eventName => {
    dropZone.addEventListener(eventName, () => dropZone.classList.add('border-red-500'), false);
});
['dragleave', 'drop'].forEach(eventName => {
    dropZone.addEventListener(eventName, () => dropZone.classList.remove('border-red-500'), false);
});
dropZone.addEventListener('drop', e => {
    const dt = e.dataTransfer;
    const files = dt.files;
    if (files.length) uploadCSVFile(files[0]);
});

function handleFileUpload(event) {
    const file = event.target.files[0];
    if (file) uploadCSVFile(file);
}

async function uploadCSVFile(file) {
    const formData = new FormData();
    formData.append('file', file);

    try {
        const res = await fetch('/api/predict/batch', {
            method: 'POST',
            body: formData
        });
        const data = await res.json();
        lastBatchPredictions = data.predictions;
        renderBatchTable(data);
    } catch (e) {
        alert("Batch upload failed: " + e.message);
    }
}

function renderBatchTable(data) {
    document.getElementById('batch-results-container').classList.remove('hidden');
    document.getElementById('batch-summary-title').innerText = `Batch Classification Completed: ${data.total_processed} Habitations`;

    const tbody = document.getElementById('batch-table-body');
    tbody.innerHTML = '';

    data.predictions.forEach(r => {
        const color = TIER_COLORS[r.predicted_risk_tier] || '#94a3b8';
        const tr = document.createElement('tr');
        tr.className = "hover:bg-slate-900/40 transition-colors";
        tr.innerHTML = `
            <td class="p-3.5 font-bold text-white">${r.habitation_name}</td>
            <td class="p-3.5"><span class="px-2 py-0.5 rounded text-[11px] font-bold" style="color: ${color}; background: ${color}15; border: 1px solid ${color}30;">${r.predicted_risk_tier}</span></td>
            <td class="p-3.5">${r.authority_carrying_capacity_score}/100</td>
            <td class="p-3.5 ${r.carrying_capacity_deficit === 'YES' ? 'text-red-400 font-bold' : 'text-slate-400'}">${r.carrying_capacity_deficit}</td>
            <td class="p-3.5 text-slate-300">${r.dist_to_red_centroid}</td>
            <td class="p-3.5 text-slate-300">${r.composite_hazard}</td>
        `;
        tbody.appendChild(tr);
    });
}

function downloadEnrichedCSV() {
    if (!lastBatchPredictions.length) return;
    const headers = Object.keys(lastBatchPredictions[0]).join(',');
    const rows = lastBatchPredictions.map(r => Object.values(r).join(',')).join('\n');
    const csvContent = "data:text/csv;charset=utf-8," + headers + "\n" + rows;

    const encodedUri = encodeURI(csvContent);
    const link = document.createElement("a");
    link.setAttribute("href", encodedUri);
    link.setAttribute("download", "habitation_risk_predictions_enriched.csv");
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
}

// -------------------------------------------------------------
// 5. Model Validation & Ground Truth Insights
// -------------------------------------------------------------
async function fetchModelInsights() {
    try {
        const res = await fetch('/api/model/insights');
        const data = await res.json();

        // CM Table
        const cm = data.confusion_matrix;
        const tbody = document.getElementById('table-cm-body');
        tbody.innerHTML = '';

        const rows = ['Tier 1 (Red Zone)', 'Tier 2 (Orange Zone)', 'Tier 3 (Yellow Zone)', 'Tier 4 (Green Zone)'];
        rows.forEach(r => {
            const tr = document.createElement('tr');
            tr.innerHTML = `
                <td class="p-2 text-left font-semibold text-slate-300">${r.replace(' (Red Zone)', '').replace(' (Orange Zone)', '').replace(' (Yellow Zone)', '').replace(' (Green Zone)', '')}</td>
                <td class="p-2 text-red-400 font-bold bg-red-500/5">${cm['KMeans: Tier 1 (Red Zone)'][`Authority: ${r}`] || 0}</td>
                <td class="p-2 text-amber-400 bg-amber-500/5">${cm['KMeans: Tier 2 (Orange Zone)'][`Authority: ${r}`] || 0}</td>
                <td class="p-2 text-yellow-400 bg-yellow-500/5">${cm['KMeans: Tier 3 (Yellow Zone)'][`Authority: ${r}`] || 0}</td>
                <td class="p-2 text-emerald-400 font-bold bg-emerald-500/5">${cm['KMeans: Tier 4 (Green Zone)'][`Authority: ${r}`] || 0}</td>
            `;
            tbody.appendChild(tr);
        });

        // Optimal K Chart
        renderOptimalKChart(data.optimal_k_evaluation);
    } catch (e) {
        console.error("Failed to load insights:", e);
    }
}

function renderOptimalKChart(kEval) {
    const ctx = document.getElementById('chart-optimal-k').getContext('2d');
    const ks = kEval.map(d => d.k);
    const inertias = kEval.map(d => d.inertia_wcss);
    const sils = kEval.map(d => d.silhouette_score);

    if (optimalKChart) optimalKChart.destroy();
    optimalKChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: ks,
            datasets: [{
                label: 'Silhouette Score',
                data: sils,
                borderColor: '#10b981',
                backgroundColor: '#10b981',
                yAxisID: 'y1',
                tension: 0.2
            }, {
                label: 'Inertia (WCSS)',
                data: inertias,
                borderColor: '#3b82f6',
                backgroundColor: '#3b82f6',
                yAxisID: 'y',
                tension: 0.2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { labels: { color: '#94a3b8' } } },
            scales: {
                x: { ticks: { color: '#94a3b8' }, grid: { color: '#1e293b' } },
                y: { type: 'linear', position: 'left', ticks: { color: '#3b82f6' }, grid: { color: '#1e293b' } },
                y1: { type: 'linear', position: 'right', ticks: { color: '#10b981' }, grid: { display: false } }
            }
        }
    });
}
