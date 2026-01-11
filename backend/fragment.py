"""
Fragment Representation

A fragment is characterized by:
    - Physical properties: mass, drag coefficient, reference area
    - State: position and velocity vectors
    - Derived: ballistic coefficient β = m / (Cd * A)

The ballistic coefficient determines how strongly a fragment is
affected by atmospheric drag. Higher β means less drag effect.

Typical values:
    - Light debris: β ~ 10-50 kg/m²
    - Dense fragments: β ~ 100-500 kg/m²
    - Bullets: β ~ 200-400 kg/m²
"""

import logging
import uuid

import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Fragment Class
# -----------------------------------------------------------------------------

class Fragment:
    """
    Single fragment with physical properties and kinematic state.

    State vector: [x, y, z, v_x, v_y, v_z]

    Cartesian coordinate system with z: altitude.
    """
    def __init__(self, mass: float, cd: float, area: float,
                 position: np.ndarray=None, velocity: np.ndarray=None) -> None:
        """
        Initialize fragment.

        Args:
            mass: Fragment mass [kg]
            cd: Drag coefficient 
            area: Reference cross-sectional area [m^2]
            position: Initial position [x, y, z] in [m]
            velocity: Initial velocity in each direction [v_x, v_y, v_z] in [m/s]
        """
        self.mass = float(mass)
        self.cd = float(cd)
        self.area = float(area)

        if position is None:
            self.position = np.zeros(3)
        else:
            self.position = np.asarray(position, dtype=float)

        if velocity is None:
            self.velocity = np.zeros(3)
        else:
            self.velocity = np.asarray(velocity, dtype=float)

        self.id = str(uuid.uuid4())[:8]
        self.active = True

        logger.debug(f"Fragment {self.id}: mass={mass:.3f}, beta={self.beta:.1f}")

    # -------------------------------------------------------------------------
    # Derived Properties
    # -------------------------------------------------------------------------

    @property
    def beta(self) -> float:
        """
        Ballistic coefficient beta = m / (Cd * A).

        Higher coefficient means less drag and further penetration

        Returns:
            Ballistic coefficient [kg/m^2]
        """
        return self.mass / (self.cd * self.area)
    
    @property
    def state(self) -> np.ndarray:
        """
        Full state vector [x, y, z, v_x, v_y, v_z].
        
        Returns:
            np.ndarray: State vector
        """
        return np.concatenate([self.position, self.velocity])

    @state.setter
    def state(self, value: np.ndarray) -> None:
        """Set state from 6-element state vector."""
        self.position = value[:3].copy()
        self.velocity = value[3:].copy()

    @property
    def altitude(self) -> float:
        """Altitude (z-component) [m]."""
        return self.position[2]
    
    @property
    def kinetic_energy(self) -> float:
        """Kinetic energy [J]."""
        return 0.5 * self.mass * self.speed**2
    
    # -------------------------------------------------------------------------
    # Methods
    # -------------------------------------------------------------------------

    def copy(self):
        """Create deep copy of this fragment."""
        f = Fragment(
            mass=self.mass,
            cd=self.cd,
            area=self.area,
            position=self.position.copy(),
            velocity=self.velocity.copy()
        )
        f.id = self.id
        f.active = self.active
        return f
    
    def to_dict(self) -> dict:
        """Serialize to dictionary for JSON output."""
        return {
            'id': self.id,
            'mass': self.mass,
            'cd': self.cd,
            'area': self.area,
            'beta': self.beta,
            'position': self.position.tolist(),
            'velocity': self.velocity.tolist(),
            'speed': self.speed,
            'altitude': self.altitude,
            'active': self.active
        }
    
# -----------------------------------------------------------------------------
# Fragment Cloud Class
# -----------------------------------------------------------------------------

class FragmentCloud:
    """
    Collection of individual fragments with ensemble statistics.

    Tracks N fragments ejected from a common origin and provides
    statistical measures of the cloud's evolution as a whole.
    """
    def __init__(self, origin: np.ndarray=None) -> None:
        """Intializer
        
        Args:
            origin: Ejection point coordinates [x, y, z] in [m]
        """
        self.fragments = []
        self.time = 0.0
        
        if origin is None:
            self.origin = np.zeros(3)
        else:
            self.origin = np.asarray(origin, dtype=float)

        logger.debug(f"FragmentCloud created at origin={self.origin}")

    # -------------------------------------------------------------------------
    # Container Methods
    # -------------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.fragments)
    
    def __iter__(self):
        return iter(self.fragments)
    
    def __getitem__(self, idx) -> Fragment:
        return self.fragments[idx]
    
    def add(self, fragment: Fragment):
        self.fragments.append(fragment)

    # -------------------------------------------------------------------------
    # Active Fragment Tracking
    # -------------------------------------------------------------------------

    @property
    def position(self) -> np.ndarray:
        """Position array for all fragments."""
        return np.array([f.position for f in self.fragments])
    
    @property
    def velocities(self) -> np.ndarray:
        """Velocity array for all fragments."""
        return np.array([f.velocity for f in self.fragments])
    
    @property
    def centroid(self) -> np.ndarray:
        """Mean position of active fragments."""
        active = [f.position for f in self.fragments if f.active]
        if not active:
            return np.zeros(3)
        return np.mean(active, axis=0)
    
    @property
    def velocity_centroid(self) -> np.ndarray:
        """Mean velocity of active fragments."""
        active = [f.velocity for f in self.fragments if f.active]
        if not active:
            return np.zeros(3)
        return np.mean(active, axis=0)
    
    @property
    def position_covariance(self) -> np.ndarray:
        """
        Position covariance matrix.

        Eigenvalues give principal spread directions.
        """
        active = [f.position for f in self.fragments if f.active]
        
        if len(active) < 2:
            return np.zeros((3, 3))
        
        positions = np.array(active)
        return np.cov(positions.T)
    
    @property
    def dispersion_radii(self) -> np.ndarray:
        """
        Principal dispersion radii (sqrt of covariance eigenvalues).

        Returns:
            np.ndarray: Array of 3 radii [m]; sorted
        """
        cov = self.position_covariance
        eigenvalues = np.linalg.eigvalsh(cov)
        return np.sqrt(np.maximum(eigenvalues, 0))[::-1]
    
    @property
    def rms_radius(self) -> float:
        """RMS distance from centroid [m]."""
        active = [f.position for f in self.fragments if f.active]
        
        if not active:
            return 0.0
        
        centroid = self.centroid
        r_sq = [np.sum((pos - centroid)**2) for pos in active]
        return np.sqrt(np.mean(r_sq))
    
    @property
    def active_fragments(self) -> list[Fragment]:
        """Return list of active fragments."""
        return [f for f in self.fragments if f.active]
    
    @property
    def n_active(self) -> int:
        """Return number of active fragments."""
        return sum(1 for f in self.fragments if f.active)
    
    # -------------------------------------------------------------------------
    # Analysis Methods
    # -------------------------------------------------------------------------

    def altitude_ranges(self) -> tuple:
        """Return (min, max) altitude of active fragments."""
        alts = [f.altitude for f in self.fragments if f.active]
        
        if not alts:
            return (0.0, 0.0)
        
        return (min(alts), max(alts))
    
    def count_below_altitude(self, h: float) -> int:
        """Count active fragments below a certain altitude h."""
        return sum(1 for f in self.fragments if f.active and f.altitude < h)
    
    def count_hits(self, target_z: float, radius: float,
                   target_xy: np.ndarray=None) -> int:
        """
        Count fragments that crossed target plane within lethal radius.

        Args:
            target_z: Target plane's altitude [m]
            radius: Lethal radius [m]
            target_xy: Target point in xy-plane [m], defaults to origin
        
        Returns:
            int: Number of instances
        """
        if target_xy is None:
            target_xy = np.zeros(2)

        hits = 0
        for f in self.fragments:
            if f.altitude <= target_z:
                r_xy = np.linalg.norm(f.position[:2] - target_xy)

                if r_xy <= radius:
                    hits += 1

        return hits
    
    # -------------------------------------------------------------------------
    # Serialization
    # -------------------------------------------------------------------------

    def statistics(self) -> dict:
        """Compute ensemble statistics."""
        return {
            'time': self.time,
            'n_total': len(self.fragments),
            'n_active': self.n_active,
            'centroid': self.centroid.tolist(),
            'velocity_centroid': self.velocity_centroid.tolist(),
            'rms_radius': self.rms_radius,
            'dispersion_radii': self.dispersion_radii.tolist(),
            'altitude_range': self.altitude_range()
        }
    
    def to_dict(self) -> dict:
        """Serialize full cloud state for JSON."""
        return {
            'time': self.time,
            'origin': self.origin.tolist(),
            'statistics': self.statistics(),
            'fragments': [f.to_dict() for f in self.fragments]
        }
    

# -----------------------------------------------------------------------------
# Validation
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    # Test fragment
    f = Fragment(
        mass=0.1,
        cd=0.8,
        area=0.001,
        position=[0, 0, 10000],
        velocity=[500, 0, -100]
    )

    print(f"Fragment {f.id}:")
    print(f"  β = {f.beta:.1f} kg/m²")
    print(f"  Speed = {f.speed:.1f} m/s")
    print(f"  KE = {f.kinetic_energy:.1f} J")
    
    # Test cloud
    cloud = FragmentCloud(origin=[0, 0, 10000])
    for i in range(10):
        cloud.add(Fragment(
            mass=0.1,
            cd=0.8,
            area=0.001,
            position=[np.random.randn() * 100, np.random.randn() * 100, 10000],
            velocity=[500 + np.random.randn() * 50, np.random.randn() * 50, -100]
        ))
    
    print(f"\nCloud with {len(cloud)} fragments:")
    print(f"  Centroid = {cloud.centroid}")
    print(f"  RMS radius = {cloud.rms_radius:.1f} m")


