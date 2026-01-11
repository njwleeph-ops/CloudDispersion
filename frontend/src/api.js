// =============================================================================
// Fragment Cloud Dispersion Simulator - API Client
// =============================================================================

const API_URL = 'http://localhost:5000';

// =============================================================================
// Health Check
// =============================================================================

export async function checkHealth() {
    const response = await fetch(`${API_URL}/api/status`);
    if (!response.ok) throw new Error('Backend not responding');
    return response.json();
}

// =============================================================================
// Configuration
// =============================================================================

export async function getDefaults() {
    const response = await fetch(`${API_URL}/api/defaults`);
    if (!response.ok) throw new Error('Failed to fetch defaults');
    return response.json();
}

export async function validateConfig(config) {
    const response = await fetch(`${API_URL}/api/validate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(config)
    });
    return response.json();
}

// =============================================================================
// Simulation
// =============================================================================

export async function runSimulation(params) {
    const config = buildConfig(params);

    const response = await fetch(`${API_URL}/api/simulate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(config)
    });

    if (!response.ok) {
        const errData = await response.json();
        throw new Error(errData.error || 'Simulation failed');
    }

    return response.json();
}

export async function runQuickSimulation(params) {
    const config = buildConfig(params);
    config.record_trajectories = false;

    const response = await fetch(`${API_URL}/api/simulate/quick`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(config)
    });

    if (!response.ok) {
        const errData = await response.json();
        throw new Error(errData.error || 'Simulation failed');
    }

    return response.json();
}

// =============================================================================
// Analysis
// =============================================================================

export async function getAtmosphereProfile(model = 'exponential', hMax = 100000) {
    const response = await fetch(
        `${API_URL}/api/atmosphere?model=${model}&h_max=${hMax}`
    );
    if (!response.ok) throw new Error('Failed to fetch atmosphere profile');
    return response.json();
}

export async function computeHitProbability(params) {
    const config = buildConfig(params);
    config.record_trajectories = false;
    config.simulation.n_fragments = Math.max(params.n_fragments, 500);

    const response = await fetch(`${API_URL}/api/hit-probability`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(config)
    });

    if (!response.ok) {
        const errData = await response.json();
        throw new Error(errData.error || 'Hit probability calculation failed');
    }

    return response.json();
}

// =============================================================================
// Config Builder
// =============================================================================

function buildConfig(params) {
    return {
        simulation: {
            n_fragments: params.n_fragments,
            origin: [0, 0, params.origin_z],
            atmosphere_model: params.atmosphere,
            max_time: params.max_time,
            dt_output: 1.0,
            target_altitudes: [0, 1000, 2000, 5000, 8000],
            seed: params.seed || null
        },
        sampler: {
            velocity: {
                speed_mean: params.speed_mean,
                speed_std: params.speed_std,
                cone_half_angle_deg: params.cone_angle,
                direction: [params.direction_x, params.direction_y, params.direction_z]
            },
            mass: {
                distribution: 'lognormal',
                mass_mean: params.mass_mean,
                mass_std: params.mass_std,
                mass_min: 0.01,
                mass_max: 1.0
            },
            drag: {
                cd_mean: 0.8,
                cd_std: 0.2
            },
            area: {
                mode: 'scaled',
                area_per_mass: 0.01
            }
        },
        record_trajectories: true
    };
}

// =============================================================================
// Export URL for debugging
// =============================================================================

export { API_URL };