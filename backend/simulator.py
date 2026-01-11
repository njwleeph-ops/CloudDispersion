"""
Fragment Cloud Dispersion Simulator

Monte Carlo simulation of fragment cloud dispersion through atmosphere.

Workflow:
    1. Sample N fragments with stochastic initial conditions
    2. Propagate each trajectory under gravity + drag
    3. Compute ensemble statistics at target altitudes
    4. Calculate hit probabilities vs lethal radius

Physical Model:
    - Fragments ejected from point source with velocity dispersion
    - Each fragment has unique mass, Cd, area → ballistic coefficient
    - Trajectories integrated with atmospheric drag
    - Statistics computed as cloud expands and descends

Output:
    - Trajectory data for visualization
    - Cloud statistics (centroid, dispersion) vs time
    - Hit probability curves P(hit) vs radius
    - Lethality envelope contours
"""

import time
import logging

import numpy as np

from atmosphere import ExponentialAtmosphere, StandardAtmosphere1976, create_atmosphere
from fragment import Fragment, FragmentCloud
from propagator import PropagatorConfig, FragmentPropagator
from sampling import (
    FragmentSampler,
    VelocityDistribution,
    MassDistribution,
    DragDistribution,
    AreaDistribution,
    create_sampler_from_config
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# =============================================================================
# Simulation Configuration
# =============================================================================

class SimulationConfig:
    """
    Complete simulation configuration.
    
    Collects all simulation parameters into one object.
    """
    
    def __init__(self, n_fragments: int = 100,
                 origin: np.ndarray = None,
                 atmosphere_model: str = 'exponential',
                 max_time: float = 300.0,
                 dt_output: float = 1.0,
                 target_altitudes: list = None,
                 lethal_radius: float = 10.0,
                 seed: int = None):
        """
        Initialize simulation configuration.
        
        Args:
            n_fragments: Number of fragments in Monte Carlo ensemble
            origin: Ejection point [x, y, z] in meters
            atmosphere_model: 'exponential' or 'standard1976'
            max_time: Maximum propagation time [s]
            dt_output: Time step for trajectory output [s]
            target_altitudes: Altitudes for statistics [m]
            lethal_radius: Default radius for hit counting [m]
            seed: Random seed for reproducibility
        """
        self.n_fragments = n_fragments
        
        if origin is None:
            self.origin = np.array([0.0, 0.0, 10000.0])
        else:
            self.origin = np.asarray(origin, dtype=float)
        
        self.atmosphere_model = atmosphere_model
        self.max_time = max_time
        self.dt_output = dt_output
        
        if target_altitudes is None:
            self.target_altitudes = [0.0, 1000.0, 5000.0]
        else:
            self.target_altitudes = target_altitudes
        
        self.lethal_radius = lethal_radius
        self.seed = seed
        
        logger.info(f"SimulationConfig: n={n_fragments}, origin={self.origin}, "
                    f"atm={atmosphere_model}")


# =============================================================================
# Fragment Cloud Simulator
# =============================================================================

class FragmentCloudSimulator:
    """
    Monte Carlo fragment cloud dispersion simulator.
    
    Orchestrates the full simulation workflow:
        1. Create sampler with configured distributions
        2. Sample N fragments
        3. Propagate each through atmosphere
        4. Record statistics at target altitudes
        5. Return JSON-ready results
    """
    
    def __init__(self, sim_config: SimulationConfig, sampler: FragmentSampler = None):
        """
        Initialize simulator.
        
        Args:
            sim_config: Simulation parameters
            sampler: Fragment sampler (creates default if None)
        """
        self.config = sim_config
        
        # Create atmosphere
        self.atmosphere = create_atmosphere(sim_config.atmosphere_model)
        
        # Create propagator
        prop_config = PropagatorConfig(
            atmosphere=self.atmosphere,
            max_time=sim_config.max_time
        )
        self.propagator = FragmentPropagator(prop_config)
        
        # Create sampler
        if sampler is not None:
            self.sampler = sampler
        else:
            self.sampler = FragmentSampler(seed=sim_config.seed)
        
        # Results storage
        self.cloud = None
        self.results = None
        
        logger.info("FragmentCloudSimulator initialized")
    
    # =========================================================================
    # Main Simulation
    # =========================================================================
    
    def run(self, record_trajectories: bool = True) -> dict:
        """
        Run the full Monte Carlo simulation.
        
        Args:
            record_trajectories: If True, return full trajectory data
            
        Returns:
            Dictionary with simulation results (JSON-serializable)
        """
        t_start = time.time()
        
        # Sample fragment cloud
        self.cloud = self.sampler.sample_cloud(
            n_fragments=self.config.n_fragments,
            origin=self.config.origin
        )
        
        # Time points for output
        t_eval = np.arange(0, self.config.max_time + self.config.dt_output,
                          self.config.dt_output)
        
        # Propagate all fragments
        all_trajectories = []
        impact_data = []
        
        for i, fragment in enumerate(self.cloud.fragments):
            result = self.propagator.propagate_fragment(
                fragment,
                t_span=(0, self.config.max_time),
                t_eval=t_eval if record_trajectories else None,
                record_trajectory=record_trajectories
            )
            
            if record_trajectories:
                all_trajectories.append({
                    'id': fragment.id,
                    'mass': fragment.mass,
                    'beta': fragment.beta,
                    'trajectory': result.get('trajectory')
                })
            
            if result['hit_ground']:
                impact_data.append({
                    'id': fragment.id,
                    't_impact': result['t_final'],
                    'position': result['final_state'][:3],
                    'velocity': result['final_state'][3:],
                    'speed': np.linalg.norm(result['final_state'][3:])
                })
        
        t_elapsed = time.time() - t_start
        
        # Store data for statistics computation
        self._trajectory_data = all_trajectories if record_trajectories else []
        self._impact_data = impact_data
        
        # Compute statistics
        altitude_stats = self._compute_altitude_statistics()
        hit_probs = self._compute_hit_probabilities()
        
        # Compile results
        self.results = {
            'config': {
                'n_fragments': self.config.n_fragments,
                'origin': self.config.origin.tolist(),
                'atmosphere': self.config.atmosphere_model,
                'max_time': self.config.max_time,
                'lethal_radius': self.config.lethal_radius,
                'seed': self.config.seed
            },
            'sampler_config': self.sampler.config_summary(),
            'timing': {
                'elapsed_seconds': t_elapsed,
                'fragments_per_second': self.config.n_fragments / t_elapsed
            },
            'summary': {
                'n_impacted': len(impact_data),
                'n_active': self.cloud.n_active,
                'impact_fraction': len(impact_data) / self.config.n_fragments
            },
            'altitude_statistics': altitude_stats,
            'hit_probabilities': hit_probs,
            'impacts': impact_data
        }
        
        if record_trajectories:
            self.results['trajectories'] = all_trajectories
        
        logger.info(f"Simulation complete: {t_elapsed:.2f}s, "
                    f"{len(impact_data)}/{self.config.n_fragments} impacted")
        
        return self.results
    
    # =========================================================================
    # Statistics Computation
    # =========================================================================
    
    def _compute_altitude_statistics(self) -> list:
        """
        Compute cloud statistics at each target altitude.
        
        Uses trajectory data to interpolate positions at the moment
        each fragment crosses each altitude level.
        """
        stats = []
        
        # Need trajectory data
        if not hasattr(self, '_trajectory_data') or not self._trajectory_data:
            return stats
        
        for h_target in sorted(self.config.target_altitudes, reverse=True):
            positions_at_altitude = []
            
            for traj in self._trajectory_data:
                z_arr = np.array(traj['trajectory']['z'])
                x_arr = np.array(traj['trajectory']['x'])
                y_arr = np.array(traj['trajectory']['y'])
                
                # Find where trajectory crosses this altitude (descending)
                # Look for first index where z <= h_target
                crossing_indices = np.where(z_arr <= h_target)[0]
                
                if len(crossing_indices) == 0:
                    continue  # Never reached this altitude
                
                idx = crossing_indices[0]
                
                # Interpolate for more accurate position
                if idx > 0 and z_arr[idx-1] > h_target:
                    # Linear interpolation between idx-1 and idx
                    z0, z1 = z_arr[idx-1], z_arr[idx]
                    t_frac = (h_target - z0) / (z1 - z0) if z1 != z0 else 0
                    x_interp = x_arr[idx-1] + t_frac * (x_arr[idx] - x_arr[idx-1])
                    y_interp = y_arr[idx-1] + t_frac * (y_arr[idx] - y_arr[idx-1])
                else:
                    x_interp = x_arr[idx]
                    y_interp = y_arr[idx]
                
                positions_at_altitude.append([x_interp, y_interp, h_target])
            
            if not positions_at_altitude:
                stats.append({
                    'altitude': h_target,
                    'n_passed': 0,
                    'fraction_passed': 0,
                    'centroid': None,
                    'rms_radius': None,
                    'dispersion_radii': [0, 0]
                })
                continue
            
            positions = np.array(positions_at_altitude)
            centroid = np.mean(positions, axis=0)
            
            # RMS radius in xy-plane from centroid
            r_sq = np.sum((positions[:, :2] - centroid[:2]) ** 2, axis=1)
            rms_r = np.sqrt(np.mean(r_sq))
            
            # Dispersion ellipse eigenvalues
            if len(positions) > 2:
                cov = np.cov(positions[:, :2].T)
                eigvals = np.linalg.eigvalsh(cov)
                radii = np.sqrt(np.maximum(eigvals, 0))
            else:
                radii = [0, 0]
            
            stats.append({
                'altitude': h_target,
                'n_passed': len(positions),
                'fraction_passed': len(positions) / self.config.n_fragments,
                'centroid': centroid.tolist(),
                'rms_radius': rms_r,
                'dispersion_radii': sorted(radii, reverse=True)
            })
        
        return stats
    
    def _compute_hit_probabilities(self) -> dict:
        """
        Compute hit probability vs lethal radius.
        
        Uses recorded impact positions (from propagator ground detection).
        Centers on the impact centroid.
        Auto-scales radii based on actual fragment spread.
        """
        # Get impact positions from impact_data (set during run())
        if not hasattr(self, '_impact_data') or not self._impact_data:
            return {
                'radii': [1, 10, 100, 1000],
                'hit_counts': [0, 0, 0, 0],
                'probabilities': [0.0, 0.0, 0.0, 0.0],
                'target_centroid': [0, 0],
                'n_impacted': 0
            }
        
        # Extract xy positions from impacts
        impact_positions = np.array([[imp['position'][0], imp['position'][1]] 
                                      for imp in self._impact_data])
        
        if len(impact_positions) == 0:
            return {
                'radii': [1, 10, 100, 1000],
                'hit_counts': [0, 0, 0, 0],
                'probabilities': [0.0, 0.0, 0.0, 0.0],
                'target_centroid': [0, 0],
                'n_impacted': 0
            }
        
        # Compute impact centroid
        centroid = np.mean(impact_positions, axis=0)
        
        # Compute distances from centroid
        distances = np.linalg.norm(impact_positions - centroid, axis=1)
        max_dist = float(np.max(distances))
        mean_dist = float(np.mean(distances))
        
        # Auto-scale radii based on actual spread
        # Create ~10 points from near zero to just beyond max distance
        if max_dist < 10:
            radii = np.array([1, 2, 5, 10, 20])
        elif max_dist < 100:
            radii = np.linspace(5, max_dist * 1.1, 10)
        elif max_dist < 1000:
            radii = np.linspace(10, max_dist * 1.1, 10)
        else:
            radii = np.linspace(50, max_dist * 1.1, 10)
        
        # Round to nice numbers
        radii = np.unique(np.round(radii, -1).clip(min=1))  # Round to nearest 10, min 1
        if len(radii) < 5:
            radii = np.linspace(1, max_dist * 1.1, 10)
        
        # Count hits for each radius
        hit_counts = []
        for r in radii:
            n_hits = int(np.sum(distances <= r))
            hit_counts.append(n_hits)
        
        n_impacted = len(impact_positions)
        probs = np.array(hit_counts) / n_impacted if n_impacted > 0 else np.zeros(len(radii))
        
        return {
            'radii': radii.tolist(),
            'hit_counts': hit_counts,
            'probabilities': probs.tolist(),
            'target_centroid': centroid.tolist(),
            'n_impacted': n_impacted,
            'mean_distance': mean_dist,
            'max_distance': max_dist
        }
    
    # =========================================================================
    # Snapshot Extraction
    # =========================================================================
    
    def get_cloud_snapshots(self, times: list) -> list:
        """
        Get cloud state at specific times from trajectory data.
        
        Args:
            times: List of times to snapshot
            
        Returns:
            List of cloud state dictionaries
        """
        if self.results is None or 'trajectories' not in self.results:
            raise ValueError("Must run simulation with record_trajectories=True first")
        
        snapshots = []
        
        for t in times:
            positions = []
            velocities = []
            
            for traj in self.results['trajectories']:
                traj_data = traj['trajectory']
                t_arr = np.array(traj_data['t'])
                
                # Find closest time index
                idx = np.argmin(np.abs(t_arr - t))
                
                positions.append([
                    traj_data['x'][idx],
                    traj_data['y'][idx],
                    traj_data['z'][idx]
                ])
                velocities.append([
                    traj_data['vx'][idx],
                    traj_data['vy'][idx],
                    traj_data['vz'][idx]
                ])
            
            positions = np.array(positions)
            velocities = np.array(velocities)
            
            centroid = np.mean(positions, axis=0)
            r_sq = np.sum((positions - centroid) ** 2, axis=1)
            rms_radius = np.sqrt(np.mean(r_sq))
            
            snapshots.append({
                'time': t,
                'positions': positions.tolist(),
                'velocities': velocities.tolist(),
                'centroid': centroid.tolist(),
                'rms_radius': rms_radius,
                'altitude_range': [float(positions[:, 2].min()),
                                   float(positions[:, 2].max())]
            })
        
        return snapshots


# =============================================================================
# Entry Point Function
# =============================================================================

def run_simulation(config_dict: dict) -> dict:
    """
    Run simulation from configuration dictionary.
    
    This is the main entry point for the API.
    
    Args:
        config_dict: Configuration including simulation and sampler params
        
    Returns:
        Simulation results dictionary
    """
    # Parse simulation config
    sim_params = config_dict.get('simulation', {})
    sim_config = SimulationConfig(
        n_fragments=sim_params.get('n_fragments', 100),
        origin=np.array(sim_params.get('origin', [0, 0, 10000])),
        atmosphere_model=sim_params.get('atmosphere_model', 'exponential'),
        max_time=sim_params.get('max_time', 300),
        dt_output=sim_params.get('dt_output', 1.0),
        target_altitudes=sim_params.get('target_altitudes', [0, 1000, 5000]),
        lethal_radius=sim_params.get('lethal_radius', 10),
        seed=sim_params.get('seed')
    )
    
    # Parse sampler config
    sampler_params = config_dict.get('sampler', {})
    sampler = create_sampler_from_config(sampler_params)
    
    # Run simulation
    simulator = FragmentCloudSimulator(sim_config, sampler)
    record_traj = config_dict.get('record_trajectories', True)
    
    return simulator.run(record_trajectories=record_traj)


# =============================================================================
# Validation
# =============================================================================

if __name__ == "__main__":
    import json
    
    config = {
        'simulation': {
            'n_fragments': 50,
            'origin': [0, 0, 10000],
            'atmosphere_model': 'exponential',
            'max_time': 120,
            'dt_output': 0.5,
            'target_altitudes': [0, 2000, 5000, 8000],
            'seed': 42
        },
        'sampler': {
            'velocity': {
                'speed_mean': 400,
                'speed_std': 40,
                'cone_half_angle_deg': 20,
                'direction': [0.8, 0, -0.6]
            },
            'mass': {
                'distribution': 'lognormal',
                'mass_mean': 0.1,
                'mass_std': 0.05
            }
        },
        'record_trajectories': True
    }
    
    print("Running simulation...")
    results = run_simulation(config)
    
    print(f"\nSimulation completed in {results['timing']['elapsed_seconds']:.2f}s")
    print(f"  {results['summary']['n_impacted']}/{config['simulation']['n_fragments']} "
          f"fragments impacted ground")
    
    print("\nAltitude statistics:")
    for stat in results['altitude_statistics']:
        if stat['n_passed'] > 0:
            print(f"  h={stat['altitude']:5.0f}m: "
                  f"{stat['n_passed']:3d} passed, "
                  f"RMS radius = {stat['rms_radius']:.1f}m")
    
    print("\nHit probabilities (at ground):")
    for r, p in zip(results['hit_probabilities']['radii'],
                    results['hit_probabilities']['probabilities']):
        print(f"  r={r:3d}m: P(hit) = {p:.2%}")
    
    # Save sample output
    with open('/home/claude/fragment-cloud-sim/backend/sample_results.json', 'w') as f:
        output = {k: v for k, v in results.items() if k != 'trajectories'}
        json.dump(output, f, indent=2)
    
    print("\nSaved sample_results.json")