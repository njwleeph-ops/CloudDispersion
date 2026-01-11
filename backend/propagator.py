"""
Fragment Trajectory Propagator

Propagates fragment trajectories through atmosphere under gravity and drag.

Equations of motion for a fragment:
    dv/dt = g(h) - (ρ(h) / 2β) * |v| * v
    dr/dt = v

Where:
    g(h) = gravitational acceleration (constant or altitude-dependent)
    ρ(h) = atmospheric density from atmosphere model
    β = m / (Cd * A) = ballistic coefficient

The drag term opposes velocity and scales with:
    - Dynamic pressure: (1/2) ρ v²
    - Drag area: Cd * A
    - Inversely with mass: 1/m

Integration uses scipy.integrate.solve_ivp with DOP853 (8th order
Dormand-Prince) for accuracy in long integrations.
"""

import logging

import numpy as np
from scipy.integrate import solve_ivp

from atmosphere import ExponentialAtmosphere
from fragment import Fragment, FragmentCloud

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Propagator Configuration
# -----------------------------------------------------------------------------

class PropagatorConfig:
    """
    Configuration for trajectory propagation.
    
    Collects all parameters needed into one object for clean passing.
    """

    def __init__(self, atmosphere=None, g0: float=9.8,
                 R_earth: float=6.371e6, altitude_dependent_g: bool=False,
                 ground_altitude: float=0.0, max_time: float=600.0,
                 method: str='DOP853', rtol: float=1e-8, atol: float=1e-10) -> None:
        """
        Initializer.
        
        Args:
            atmosphere: Atmosphere model (default: ExponentialAtmosphere)
            g0: Surface gravity [m/s^2]
            R_earth: Earth radius [m] for altitude-dependent g
            altitude_dependent_g: Use inverse-square gravity if True
            ground_altitude: Stop propagation at this altitude [m]
            max_time: Maximum time 
            method: ODE solver method
            rtol: Relative tolerance
            atol: Absolute tolerance
        """
        if atmosphere is None:
            self.atmosphere = ExponentialAtmosphere()
        else:
            self.atmosphere = atmosphere

        self.g0 = g0
        self.R_earth = R_earth
        self.altitude_dependent_g = altitude_dependent_g
        self.ground_altitude = ground_altitude
        self.max_time = max_time
        self.method = method
        self.rtol = rtol
        self.atol = atol

    
# -----------------------------------------------------------------------------
# Fragment Propagator
# -----------------------------------------------------------------------------    

class FragmentPropagator:
    """
    Propgates fragment trajectories through atmosphere.
    """
    def __init__(self, config: PropagatorConfig=None) -> None:
        """Initializer with PropgatorConfig configuration."""
        if config is None:
            self.config = PropagatorConfig()
        else:
            self.config = config

    # -------------------------------------------------------------------------
    # Physics
    # -------------------------------------------------------------------------

    def gravity(self, h: float) -> float:
        """
        Gravitational acceleration at altitude.

        Args:
            h: Altitude [m]

        Returns:
            float: Gravitational acceleration magnitude [m/s^2]
        """
        if not self.config.altitude_dependent_g:
            return self.config.g0
        
        ratio = self.config.R_earth / (self.config.R_earth + max(0, h))
        return self.config.g0 * ratio * ratio
    
    def drag_acceleration(self, v: np.ndarray, h: float, beta: float) -> np.ndarray:
        """
        Drag acceleration vector.

        Drag opposes velocity direction and scales with v^2.

        Args:
            v: Velocity vector [m/s]
            h: Altitude [m]
            beta: Ballistic coefficient [kg/m^2]

        Returns:
            np.ndarray: Drag acceleration vector [m/s^2]
        """
        rho = self.config.atmosphere.density(h)
        speed = np.linalg.norm(v)

        if speed < 1e-6:
            return np.zeros(3)
        
        return -0.5 * (rho / beta) * speed * v
    
    # -------------------------------------------------------------------------
    # Equation of Motion
    # -------------------------------------------------------------------------

    def equations_of_motion(self, t: float, state: np.ndarray, beta: float) -> np.ndarray:
        """
        Right-hand side of the ODE system.

        State vector: [x, y, z, v_x, v_y, v_z]

        State derivative vector: [v_x, v_y, v_z, a_x, a_y, a_z]

        Args:
            t: Time [s]
            state: State vector
            beta: Ballistic coefficient [kg/m^2]

        Returns:
            np.ndarray: State derivative vector
        """
        r = state[:3]
        v = state[3:]
        h = r[2]        # z coordinate is altitude in our system

        g = self.gravity(h)
        a_grav = np.array([0.0, 0.0, -g])

        a_drag = self.drag_acceleration(v, h, beta)

        a = a_grav + a_grav

        return np.concatenate([v, a])

    # -------------------------------------------------------------------------
    # Event Detection
    # -------------------------------------------------------------------------

    def _make_ground_event(self, beta: float):
        """Create ground impact event function for solve_ivp."""
        def ground_event(t, state):
            return state[2] - self.config.ground_altitude
        
        ground_event.terminal = True
        ground_event.direction = -1
        return ground_event
    
    # -------------------------------------------------------------------------
    # Single Fragment Propagation
    # -------------------------------------------------------------------------

    def propagate_fragment(self, fragment: Fragment, t_span: tuple=None,
                           t_eval: np.ndarray=None, 
                           record_trajectory: bool=False) -> dict:
        """
        Propagate a single fragment.

        Args:
            fragment: Fragment to propagate
            t_span: (t0, t_final) integration time limits
            t_eval: Times at which to record state
            record_trajectory: If True, return full trajectory history

        Returns:
            dict: Final state and optional trajectory data
        """
        if t_span is None:
            t_span = (0.0, self.config.max_time)

        y0 = fragment.state
        beta = fragment.beta

        # Create event func
        ground_event = self._make_ground_event(beta)

        # Integration
        sol = solve_ivp(
            fun=lambda t, y: self.equations_of_motion(t, y, beta),
            t_span=t_span,
            y0=y0,
            method=self.config.method,
            t_eval=t_eval,
            events=ground_event,
            rtol=self.config.rtol,
            atol=self.config.atol,
            dense_output=record_trajectory
        )

        # Update fragment state
        fragment.state = sol.y[:, -1]

        # Check if hit ground
        hit_ground = len(sol.t_events[0]) > 0
        if hit_ground:
            fragment.active = False

        result = {
            'fragment_id': fragment.id,
            't_final': sol.t[-1],
            'final_state': sol.y[:, -1].tolist(),
            'hit_ground': hit_ground,
            'success': sol.success
        }
        
        if record_trajectory:
            result['trajectory'] = {
                't': sol.t.tolist(),
                'x': sol.y[0].tolist(),
                'y': sol.y[1].tolist(),
                'z': sol.y[2].tolist(),
                'vx': sol.y[3].tolist(),
                'vy': sol.y[4].tolist(),
                'vz': sol.y[5].tolist()
            }
        
        return result
    
    # -------------------------------------------------------------------------
    # Cloud Propagation
    # -------------------------------------------------------------------------

    def propagate_cloud(self, cloud: FragmentCloud, dt: float=1.0,
                        t_max: float=None, record_history: bool=False) -> dict:
        """
        Propagate entire fragment cloud.

        Args:
            cloud: FragmentCloud to propagate
            dt: Time step for output [s]
            t_max: Maximum integration time [s]
            record_history: Record cloud state at each time step if True

        Returns:
            dict: Propagation result state and optional trajectory data
        """
        if t_max is None:
            t_max = self.config.max_time
        
        t_eval = np.arange(0, t_max + dt, dt)

        trajectories = []
        for fragment in cloud.active_fragments:
            result = self.propagate_fragment(
                fragment,
                t_span=(0, t_max),
                t_eval=t_eval if record_history else None,
                record_trajectory=record_history
            )
            trajectories.append(result)

        # Update cloud time
        cloud.time = t_max

        return {
            'n_fragments': len(cloud),
            'n_active_final': cloud.n_active,
            'n_impacted': len(cloud) - cloud.n_active,
            't_max': t_max,
            'final_statistics': cloud.statistics(),
            'trajectories': trajectories
        }
    
    def propagate_to_altitude(self, cloud: FragmentCloud, target_altitude: float,
                              max_time: float=600.0) -> dict:
        """
        Propagate until cloud centroid reaches target altitude.

        Args:
            cloud: FragmentCloud to propagate
            target_altitude: Stop when centroid z <= this [m]
            max_time: Maximum propagation time [s]

        Returns:
            dict: Results at target altitude
        """
        dt = 0.1
        t = 0.0

        while t < max_time and cloud.centroid[2] > target_altitude:
            for fragment in cloud.active_fragments:
                self.propagate_fragment(fragment, t_span=(t, t + dt))
            
            t += dt
            cloud.time = t

        return {
            'time': t,
            'reached_target': cloud.centroid[2] <= target_altitude,
            'statistics': cloud.statistics()
        }
    

# -----------------------------------------------------------------------------
# Analytical Solution for Validation
# -----------------------------------------------------------------------------

def analytical_trajectory_no_drag(r0: np.ndarray, v0: np.ndarray,
                                  t: float, g: float=9.8) -> tuple[np.ndarray, np.ndarray]:
    """Analytical solution for trajectory without drag.
    
    Used for integrator validation.
    
    Args:
        r0: Initial position vector [m]
        v0: Initial velocity vector [m/s]
        t: Time [s]
        g: Gravitational acceleration on EARTH [m/s^2]
    
    Returns:
        tuple: (position, velocity) at time t
    """
    g_vec = np.array([0, 0, -g])
    r = r0 + v0 * t + 0.5 * g_vec * t**2
    v = v0 + g_vec * t
    return r, v


# -----------------------------------------------------------------------------
# Validation
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    from atmosphere import ExponentialAtmosphere

    # Test 1: Gravity-only (validate against analytical)
    print("=" * 60)
    print("Test 1: Gravity-only (no atmosphere)")
    print("=" * 60)
    
    config_no_atm = PropagatorConfig(
        atmosphere=ExponentialAtmosphere(rho0=0.0),
        max_time=100.0
    )
    prop = FragmentPropagator(config_no_atm)
    
    f = Fragment(
        mass=1.0, cd=1.0, area=0.01,
        position=[0, 0, 5000],
        velocity=[100, 0, 50]
    )
    
    result = prop.propagate_fragment(f, record_trajectory=True)
    
    t_impact = result['t_final']
    r_analytical, v_analytical = analytical_trajectory_no_drag(
        np.array([0, 0, 5000]),
        np.array([100, 0, 50]),
        t_impact
    )
    
    print(f"Impact time: {t_impact:.2f} s")
    print(f"Final position (numerical): {f.position}")
    print(f"Final position (analytical): {r_analytical}")
    print(f"Error: {np.linalg.norm(f.position - r_analytical):.2e} m")
    
    # Test 2: With atmospheric drag
    print("\n" + "=" * 60)
    print("Test 2: With atmospheric drag")
    print("=" * 60)
    
    config = PropagatorConfig()
    prop = FragmentPropagator(config)
    
    f_drag = Fragment(
        mass=0.1, cd=0.8, area=0.001,
        position=[0, 0, 10000],
        velocity=[500, 0, -100]
    )
    
    print(f"Ballistic coefficient: {f_drag.beta:.1f} kg/m²")
    print(f"Initial speed: {f_drag.speed:.1f} m/s")
    
    result = prop.propagate_fragment(f_drag, record_trajectory=True)
    
    print(f"Impact time: {result['t_final']:.2f} s")
    print(f"Final position: {f_drag.position}")
    print(f"Final speed: {f_drag.speed:.1f} m/s")
    print(f"Distance traveled: {np.linalg.norm(f_drag.position[:2]):.1f} m")    


