"""
Flask API for Fragment Cloud Dispersion Simulator

REST API endpoints for running simulations and retrieving results.

Endpoints:
    GET  /api/status           Health check
    GET  /api/defaults         Default configuration
    GET  /api/atmosphere       Atmospheric density profile
    POST /api/simulate         Run full simulation
    POST /api/simulate/quick   Run without trajectory data
    POST /api/validate         Validate configuration
    POST /api/hit-probability  Hit probability analysis
"""

import traceback
import logging

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np

from simulator import run_simulation, FragmentCloudSimulator, SimulationConfig
from sampling import create_sampler_from_config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)


# -----------------------------------------------------------------------------
# Force JSON Serialize
# -----------------------------------------------------------------------------

def convert_json(obj):
    """Too lazy to trace what object needs to json serialized so just use this wrapper. lol"""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    
    if isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    
    if isinstance(obj, np.bool_):
        return bool(obj)
    
    if isinstance(obj, dict):
        return {k: convert_json(v) for k, v in obj.items()}
    
    if isinstance(obj, (list, tuple)):
        return [convert_json(item) for item in obj]
    
    return obj


# -----------------------------------------------------------------------------
# Health Check
# -----------------------------------------------------------------------------

@app.route('/api/status', methods=['GET'])
def status():
    """Health check endpoint."""
    return jsonify({
        'status': 'ok',
        'service': 'fragment-cloud-simulator',
        'version': '1.0.0'
    })


# -----------------------------------------------------------------------------
# Configuration Endpoints
# -----------------------------------------------------------------------------

@app.route('/api/defaults', methods=['GET'])
def get_defaults():
    """Return default configuration."""
    return jsonify({
        'simulation': {
            'n_fragments': 100,
            'origin': [0, 0, 10000],
            'atmosphere_model': 'exponential',
            'max_time': 300,
            'dt_output': 1.0,
            'target_altitudes': [0, 1000, 5000],
            'lethal_radius': 10,
            'seed': None
        },
        'sampler': {
            'velocity': {
                'speed_mean': 500,
                'speed_std': 50,
                'cone_half_angle_deg': 15,
                'direction': [1, 0, 0]
            },
            'mass': {
                'distribution': 'lognormal',
                'mass_mean': 0.1,
                'mass_std': 0.05,
                'mass_min': 0.01,
                'mass_max': 1.0
            },
            'drag': {
                'cd_mean': 0.8,
                'cd_std': 0.2,
                'cd_min': 0.3,
                'cd_max': 1.5
            },
            'area': {
                'mode': 'scaled',
                'area_per_mass': 0.01
            }
        },
        'record_trajectories': True
    })


@app.route('/api/atmosphere', methods=['GET'])
def get_atmosphere_profile():
    """
    Return atmospheric density profile for visualization.
    
    Query params:
        model: 'exponential' or 'standard1976'
        h_max: Maximum altitude [m] (default 100000)
    """
    from atmosphere import create_atmosphere
    
    model = request.args.get('model', 'exponential')
    h_max = float(request.args.get('h_max', 100000))
    
    atm = create_atmosphere(model)
    
    altitudes = np.linspace(0, h_max, 200)
    densities = [atm.density(h) for h in altitudes]
    
    return jsonify({
        'model': model,
        'altitudes': altitudes.tolist(),
        'densities': densities,
        'sea_level_density': atm.density(0)
    })


# -----------------------------------------------------------------------------
# Simulation Endpoints
# -----------------------------------------------------------------------------

@app.route('/api/simulate', methods=['POST'])
def simulate():
    """
    Run fragment cloud simulation.
    
    Request body: JSON configuration (see /api/defaults for schema)
    Returns: Full simulation results including trajectories
    """
    try:
        config = request.get_json()
        
        if config is None:
            return jsonify({'error': 'No JSON body provided'}), 400
        
        # Validate fragment count
        sim_params = config.get('simulation', {})
        n_fragments = sim_params.get('n_fragments', 100)
        
        if n_fragments > 10000:
            return jsonify({'error': 'n_fragments exceeds maximum (10000)'}), 400
        
        logger.info(f"Simulation request: n={n_fragments}")
        
        # Run simulation
        results = run_simulation(config)
        
        return jsonify(convert_json(results))
    except Exception as e:
        logger.error(f"Simulation error: {str(e)}")
        traceback.print_exc()
        return jsonify({
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500


@app.route('/api/simulate/quick', methods=['POST'])
def simulate_quick():
    """
    Quick simulation without trajectory data.
    
    Returns only summary statistics for faster response.
    """
    try:
        config = request.get_json() or {}
        config['record_trajectories'] = False
        
        results = run_simulation(config)
        
        return jsonify(convert_json(results))   
    except Exception as e:
        logger.error(f"Quick simulation error: {str(e)}")
        return jsonify({'error': str(e)}), 500


# -----------------------------------------------------------------------------
# Analysis Endpoints
# -----------------------------------------------------------------------------

@app.route('/api/validate', methods=['POST'])
def validate_config():
    """
    Validate configuration without running simulation.
    
    Returns validation errors if any.
    """
    try:
        config = request.get_json()
        errors = []
        
        sim = config.get('simulation', {})
        
        # Validate n_fragments
        n = sim.get('n_fragments', 100)

        if not isinstance(n, int) or n < 1:
            errors.append('n_fragments must be positive integer')

        if n > 10000:
            errors.append('n_fragments exceeds maximum (10000)')
        
        # Validate origin
        origin = sim.get('origin', [0, 0, 10000])

        if not isinstance(origin, list) or len(origin) != 3:
            errors.append('origin must be [x, y, z] array')
        
        # Validate atmosphere model
        atm = sim.get('atmosphere_model', 'exponential')

        if atm not in ['exponential', 'standard1976']:
            errors.append(f'Unknown atmosphere model: {atm}')
        
        # Validate sampler
        sampler = config.get('sampler', {})
        vel = sampler.get('velocity', {})
        
        if vel.get('speed_mean', 500) <= 0:
            errors.append('speed_mean must be positive')
        
        cone = vel.get('cone_half_angle_deg', 15)

        if cone < 0 or cone > 90:
            errors.append('cone_half_angle_deg must be in [0, 90]')
        
        if errors:
            return jsonify({'valid': False, 'errors': errors}), 400
        
        return jsonify({'valid': True, 'errors': []})
    except Exception as e:
        return jsonify({'valid': False, 'errors': [str(e)]}), 400


@app.route('/api/hit-probability', methods=['POST'])
def compute_hit_probability():
    """
    Compute hit probability for various radii.
    
    Runs quick simulation and returns P(hit) vs radius curve.
    """
    try:
        config = request.get_json() or {}
        config['record_trajectories'] = False
        
        # Increase fragments for better statistics
        if 'simulation' not in config:
            config['simulation'] = {}

        config['simulation']['n_fragments'] = config['simulation'].get('n_fragments', 500)
        
        results = run_simulation(config)
        
        return jsonify(convert_json({
            'hit_probabilities': results['hit_probabilities'],
            'summary': results['summary'],
            'config': results['config']
        }))
    except Exception as e:
        logger.error(f"Hit probability error: {str(e)}")
        return jsonify({'error': str(e)}), 500


# -----------------------------------------------------------------------------
# Error Handlers
# -----------------------------------------------------------------------------

@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Endpoint not found'}), 404


@app.errorhandler(500)
def server_error(e):
    return jsonify({'error': 'Internal server error'}), 500


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

if __name__ == '__main__':
    print("=" * 60)
    print("Fragment Cloud Dispersion Simulator API")
    print("=" * 60)
    print("\nEndpoints:")
    print("  GET  /api/status           Health check")
    print("  GET  /api/defaults         Default configuration")
    print("  GET  /api/atmosphere       Atmospheric profile")
    print("  POST /api/simulate         Run simulation")
    print("  POST /api/simulate/quick   Quick simulation (no trajectories)")
    print("  POST /api/validate         Validate configuration")
    print("  POST /api/hit-probability  Hit probability analysis")
    print()
    
    app.run(host='0.0.0.0', port=5000, debug=True)