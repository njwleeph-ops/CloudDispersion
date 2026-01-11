"""
Monte Carlo Sampling for Fragment Initial Conditions

Generates fragment populations with stochastic properties:
    - Ejection velocity (magnitude and direction within cone)
    - Fragment mass (log-normal, power-law, or uniform)
    - Drag coefficient (accounts for tumbling uncertainty)
    - Cross-sectional area (fixed, scaled by mass, or independent)

Cone Sampling:
    Fragments ejected uniformly in solid angle within a cone.
    For uniform distribution on spherical cap:
        cos(θ) ~ Uniform(cos(θ_max), 1)
        φ ~ Uniform(0, 2π)
    
    This gives uniform probability per unit solid angle, not per unit θ.
"""

import logging

import numpy as np

from fragment import Fragment, FragmentCloud

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Velocity Distribution
# -----------------------------------------------------------------------------

class VelocityDistribution:
    """
    Velocity distribution for fragment ejection.
    
    Fragments are ejected in a cone centered on a direction vector.
    Speed follows Gaussian distribution, direction is uniform on
    spherical cap.
    """
    def __init__(self, speed_mean: float = 500.0, speed_std: float = 50.0,
                 cone_half_angle: float = None, cone_half_angle_deg: float = 15.0,
                 direction: np.ndarray = None) -> None:
        """
        Initialize velocity distribution.
        
        Args:
            speed_mean: Mean ejection speed [m/s]
            speed_std: Standard deviation of speed [m/s]
            cone_half_angle: Half-angle of cone [rad]
            cone_half_angle_deg: Half-angle of cone [deg] (used if cone_half_angle not given)
            direction: Central direction of cone (will be normalized)
        """
        self.speed_mean = speed_mean
        self.speed_std = speed_std
        
        if cone_half_angle is not None:
            self.cone_half_angle = cone_half_angle
        else:
            self.cone_half_angle = np.radians(cone_half_angle_deg)
        
        if direction is None:
            self.direction = np.array([1.0, 0.0, 0.0])
        else:
            self.direction = np.asarray(direction, dtype=float)
            self.direction = self.direction / np.linalg.norm(self.direction)
        
        logger.debug(f"VelocityDistribution: v={speed_mean}±{speed_std} m/s, "
                     f"cone={np.degrees(self.cone_half_angle):.1f}°")
    
    def sample(self, rng: np.random.Generator) -> np.ndarray:
        """
        Sample a velocity vector.
        
        Args:
            rng: NumPy random generator
            
        Returns:
            np.ndarray: Velocity vector [m/s]
        """
        # Sample speed (Gaussian, clipped to positive)
        speed = max(0.1, rng.normal(self.speed_mean, self.speed_std))
        
        # Sample direction uniformly on spherical cap
        cos_theta_max = np.cos(self.cone_half_angle)
        cos_theta = rng.uniform(cos_theta_max, 1.0)
        theta = np.arccos(cos_theta)
        phi = rng.uniform(0, 2 * np.pi)
        
        # Direction in local frame (z = central direction)
        local = np.array([
            np.sin(theta) * np.cos(phi),
            np.sin(theta) * np.sin(phi),
            np.cos(theta)
        ])
        
        # Rotate to global frame
        direction = self._rotate_to_global(local)
        
        return speed * direction
    
    def _rotate_to_global(self, local: np.ndarray) -> np.ndarray:
        """
        Rotate from local frame (z = self.direction) to global frame.
        
        Builds orthonormal basis with self.direction as z-axis,
        then applies rotation matrix.
        """
        z = self.direction
        
        # Find a vector not parallel to z
        if abs(z[2]) < 0.9:
            x = np.cross(z, np.array([0, 0, 1]))
        else:
            x = np.cross(z, np.array([1, 0, 0]))
        x = x / np.linalg.norm(x)
        y = np.cross(z, x)
        
        # Rotation matrix: columns are basis vectors
        R = np.column_stack([x, y, z])
        
        return R @ local


# -----------------------------------------------------------------------------
# Mass Distribution
# -----------------------------------------------------------------------------

class MassDistribution:
    """
    Fragment mass distribution.
    
    Fragmentation typically produces log-normal or power-law mass
    distributions depending on the breakup mechanism.
    """
    def __init__(self, distribution: str = 'lognormal',
                 mass_mean: float = 0.1, mass_std: float = 0.05,
                 mass_min: float = 0.01, mass_max: float = 1.0,
                 power_law_exponent: float = -2.5) -> None:
        """
        Initialize mass distribution.
        
        Args:
            distribution: 'uniform', 'lognormal', or 'power_law'
            mass_mean: Mean mass [kg] (for lognormal)
            mass_std: Std dev [kg] (for lognormal)
            mass_min: Minimum mass [kg]
            mass_max: Maximum mass [kg]
            power_law_exponent: Exponent for power law
        """
        self.distribution = distribution
        self.mass_mean = mass_mean
        self.mass_std = mass_std
        self.mass_min = mass_min
        self.mass_max = mass_max
        self.power_law_exponent = power_law_exponent
        
        logger.debug(f"MassDistribution: {distribution}, "
                     f"mean={mass_mean}, range=[{mass_min}, {mass_max}]")
    
    def sample(self, rng: np.random.Generator) -> float:
        """
        Sample a mass value.
        
        Args:
            rng: NumPy random generator
            
        Returns:
            float: Mass [kg]
        """
        if self.distribution == 'uniform':
            return rng.uniform(self.mass_min, self.mass_max)
        elif self.distribution == 'lognormal':
            # Log-normal parameters from mean and std
            sigma_sq = np.log(1 + (self.mass_std / self.mass_mean) ** 2)
            sigma = np.sqrt(sigma_sq)
            mu = np.log(self.mass_mean) - 0.5 * sigma_sq
            
            m = rng.lognormal(mu, sigma)
            return np.clip(m, self.mass_min, self.mass_max)    
        elif self.distribution == 'power_law':
            # Sample via inverse CDF
            alpha = self.power_law_exponent
            u = rng.uniform()
            
            if alpha == -1:
                m = self.mass_min * (self.mass_max / self.mass_min) ** u
            else:
                a1 = alpha + 1
                m = (self.mass_min ** a1 + u * (self.mass_max ** a1 - self.mass_min ** a1)) ** (1 / a1)
            
            return m   
        else:
            raise ValueError(f"Unknown distribution: {self.distribution}")


# -----------------------------------------------------------------------------
# Drag Coefficient Distribution
# -----------------------------------------------------------------------------

class DragDistribution:
    """
    Drag coefficient distribution.
    
    Tumbling fragments have variable effective Cd depending on
    orientation. Gaussian with clipping is a reasonable model.
    """
    def __init__(self, cd_mean: float = 0.8, cd_std: float = 0.2,
                 cd_min: float = 0.3, cd_max: float = 1.5) -> None:
        """
        Initialize drag coefficient distribution.
        
        Args:
            cd_mean: Mean drag coefficient
            cd_std: Standard deviation
            cd_min: Minimum Cd
            cd_max: Maximum Cd
        """
        self.cd_mean = cd_mean
        self.cd_std = cd_std
        self.cd_min = cd_min
        self.cd_max = cd_max
    
    def sample(self, rng: np.random.Generator) -> float:
        """Sample drag coefficient."""
        cd = rng.normal(self.cd_mean, self.cd_std)
        return np.clip(cd, self.cd_min, self.cd_max)


# -----------------------------------------------------------------------------
# Area Distribution
# -----------------------------------------------------------------------------

class AreaDistribution:
    """
    Cross-sectional area distribution.
    
    Can scale with mass (A ∝ m^(2/3) for constant density spheres)
    or be independent.
    """
    def __init__(self, mode: str = 'scaled', area_fixed: float = 0.001,
                 area_per_mass: float = 0.01,
                 area_mean: float = 0.001, area_std: float = 0.0003) -> None:
        """
        Initialize area distribution.
        
        Args:
            mode: 'fixed', 'scaled', or 'independent'
            area_fixed: Fixed area [m²] for 'fixed' mode
            area_per_mass: Coefficient for A = coef * m^(2/3) [m² / kg^(2/3)]
            area_mean: Mean area [m²] for 'independent' mode
            area_std: Std dev [m²] for 'independent' mode
        """
        self.mode = mode
        self.area_fixed = area_fixed
        self.area_per_mass = area_per_mass
        self.area_mean = area_mean
        self.area_std = area_std
    
    def sample(self, rng: np.random.Generator, mass: float = None) -> float:
        """
        Sample cross-sectional area.
        
        Args:
            rng: NumPy random generator
            mass: Fragment mass (required for 'scaled' mode)
            
        Returns:
            float: Area [m²]
        """
        if self.mode == 'fixed':
            return self.area_fixed
        elif self.mode == 'scaled':

            if mass is None:
                raise ValueError("Mass required for scaled area")
            
            return self.area_per_mass * mass ** (2 / 3)    
        elif self.mode == 'independent':
            return max(1e-6, rng.normal(self.area_mean, self.area_std))     
        else:
            raise ValueError(f"Unknown mode: {self.mode}")


# -----------------------------------------------------------------------------
# Fragment Sampler
# -----------------------------------------------------------------------------

class FragmentSampler:
    """
    Monte Carlo sampler for fragment clouds.
    
    Combines velocity, mass, drag, and area distributions to generate
    a population of fragments with stochastic properties.
    """
    def __init__(self, velocity: VelocityDistribution = None,
                 mass: MassDistribution = None,
                 drag: DragDistribution = None,
                 area: AreaDistribution = None,
                 seed: int = None) -> None:
        """
        Initialize fragment sampler.
        
        Args:
            velocity: Velocity distribution (default created if None)
            mass: Mass distribution (default created if None)
            drag: Drag coefficient distribution (default created if None)
            area: Area distribution (default created if None)
            seed: Random seed for reproducibility
        """
        if velocity is None:
            self.velocity = VelocityDistribution()
        else:
            self.velocity = velocity
        
        if mass is None:
            self.mass = MassDistribution()
        else:
            self.mass = mass
        
        if drag is None:
            self.drag = DragDistribution()
        else:
            self.drag = drag
        
        if area is None:
            self.area = AreaDistribution()
        else:
            self.area = area
        
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        
        logger.info(f"FragmentSampler initialized, seed={seed}")
    
    def sample_fragment(self, origin: np.ndarray = None) -> Fragment:
        """
        Sample a single fragment.
        
        Args:
            origin: Ejection point [m]
            
        Returns:
            Fragment: Fragment with sampled properties
        """
        if origin is None:
            origin = np.zeros(3)
        
        m = self.mass.sample(self.rng)
        cd = self.drag.sample(self.rng)
        A = self.area.sample(self.rng, mass=m)
        v = self.velocity.sample(self.rng)
        
        return Fragment(
            mass=m,
            cd=cd,
            area=A,
            position=origin.copy(),
            velocity=v
        )
    
    def sample_cloud(self, n_fragments: int, origin: np.ndarray = None) -> FragmentCloud:
        """
        Sample a cloud of fragments.
        
        Args:
            n_fragments: Number of fragments
            origin: Common ejection point [m]
            
        Returns:
            FragmentCloud: Fragment Cloud with sampled fragments
        """
        if origin is None:
            origin = np.zeros(3)
        
        cloud = FragmentCloud(origin=origin)
        
        for _ in range(n_fragments):
            cloud.add(self.sample_fragment(origin))
        
        logger.info(f"Sampled cloud with {n_fragments} fragments")
        return cloud
    
    def config_summary(self) -> dict:
        """Return configuration as dict for JSON."""
        return {
            'velocity': {
                'speed_mean': self.velocity.speed_mean,
                'speed_std': self.velocity.speed_std,
                'cone_half_angle_deg': np.degrees(self.velocity.cone_half_angle),
                'direction': self.velocity.direction.tolist()
            },
            'mass': {
                'distribution': self.mass.distribution,
                'mass_mean': self.mass.mass_mean,
                'mass_std': self.mass.mass_std,
                'mass_min': self.mass.mass_min,
                'mass_max': self.mass.mass_max
            },
            'drag': {
                'cd_mean': self.drag.cd_mean,
                'cd_std': self.drag.cd_std,
                'cd_min': self.drag.cd_min,
                'cd_max': self.drag.cd_max
            },
            'area': {
                'mode': self.area.mode,
                'area_per_mass': self.area.area_per_mass
            }
        }


# -----------------------------------------------------------------------------
# Factory Function
# -----------------------------------------------------------------------------

def create_sampler_from_config(config: dict) -> FragmentSampler:
    """
    Create a FragmentSampler from configuration dictionary.
    
    Args:
        config: Dict with velocity, mass, drag, area sections
        
    Returns:
        FragmentSampler: Configured FragmentSampler
    """
    v_cfg = config.get('velocity', {})
    velocity = VelocityDistribution(
        speed_mean=v_cfg.get('speed_mean', 500.0),
        speed_std=v_cfg.get('speed_std', 50.0),
        cone_half_angle_deg=v_cfg.get('cone_half_angle_deg', 15.0),
        direction=np.array(v_cfg.get('direction', [1, 0, 0]))
    )
    
    m_cfg = config.get('mass', {})
    mass = MassDistribution(
        distribution=m_cfg.get('distribution', 'lognormal'),
        mass_mean=m_cfg.get('mass_mean', 0.1),
        mass_std=m_cfg.get('mass_std', 0.05),
        mass_min=m_cfg.get('mass_min', 0.01),
        mass_max=m_cfg.get('mass_max', 1.0)
    )
    
    d_cfg = config.get('drag', {})
    drag = DragDistribution(
        cd_mean=d_cfg.get('cd_mean', 0.8),
        cd_std=d_cfg.get('cd_std', 0.2)
    )
    
    a_cfg = config.get('area', {})
    area = AreaDistribution(
        mode=a_cfg.get('mode', 'scaled'),
        area_per_mass=a_cfg.get('area_per_mass', 0.01)
    )
    
    return FragmentSampler(
        velocity=velocity,
        mass=mass,
        drag=drag,
        area=area,
        seed=config.get('seed')
    )


# -----------------------------------------------------------------------------
# Validation
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    sampler = FragmentSampler(seed=42)
    
    # Sample statistics
    n = 1000
    masses = [sampler.mass.sample(sampler.rng) for _ in range(n)]
    cds = [sampler.drag.sample(sampler.rng) for _ in range(n)]
    velocities = [sampler.velocity.sample(sampler.rng) for _ in range(n)]
    speeds = [np.linalg.norm(v) for v in velocities]
    
    # Cone angles
    central = sampler.velocity.direction
    angles_deg = [np.degrees(np.arccos(np.clip(np.dot(v / np.linalg.norm(v), central), -1, 1)))
                  for v in velocities]
    
    print("Sample statistics (N=1000):")
    print(f"  Mass:  {np.mean(masses):.3f} ± {np.std(masses):.3f} kg")
    print(f"  Cd:    {np.mean(cds):.2f} ± {np.std(cds):.2f}")
    print(f"  Speed: {np.mean(speeds):.1f} ± {np.std(speeds):.1f} m/s")
    print(f"  Angle: {np.mean(angles_deg):.1f} ± {np.std(angles_deg):.1f} deg")
    print(f"  Max angle: {max(angles_deg):.1f} deg (limit: {np.degrees(sampler.velocity.cone_half_angle):.1f})")