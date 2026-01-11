"""
Atmospheric density models for fragment trajectory propagation.

Models:
    - Exponential (single scale height)
    - US Standard 1976 (piecewise)
"""

import logging

import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Exponential Atmosphere
# -----------------------------------------------------------------------------

class ExponentialAtmosphere:
    """
    Simple exponential atmosphere model.

    ρ(h) = ρ₀ * exp(-h / H)
    
    Good approximation for h < 50 km. Single scale height assumes
    isothermal atmosphere.
    """
    def __init__(self, rho0: float=1.225, H: float=8500.0) -> None:
        """
        Initializer
        
        Args:
            rho0: Sea-level density [kg/m^3]
            H: scale height [m]
            """
        self.rho0 = rho0
        self.H = H
        logger.debug(f"ExponentialAtmosphere: rho0={rho0}, H={H}")

    def density(self, h: float) -> float:
        """
        Atmospheric density at altitude.
        
        Args:
            h: Altitude above sea level [m]
            
        Returns:
            float: Density [kg/m^3]
        """
        if h < 0.0:
            return self.rho0
        return self.rho0 * np.exp(-h / self.H)
    
    def scale_height(self, h: float) -> float:
        """
        Scale height (constant for exponential model).
        
        Args:
            h: Altitude [m]
            
        Returns:
            float: Scale height [m]
        """
        return self.H
    

# -----------------------------------------------------------------------------
# Standard Atmosphere 1976
# -----------------------------------------------------------------------------

class StandardAtmosphere1976:
    """
    US Standard Atmosphere 1976.

    Piecewise linear temperature profile with layers:
        0-11 km:    Troposphere (lapse -6.5 K/km)
        11-20 km:   Tropopause (isothermal)
        20-32 km:   Stratosphere I (lapse +1.0 K/km)
        32-47 km:   Stratosphere II (lapse +2.8 K/km)
        47-51 km:   Stratopause (isothermal)
        51-71 km:   Mesosphere I (lapse -2.8 K/km)
        71-86 km:   Mesosphere II (lapse -2.0 K/km)
    
    Valid from sea level to 86 km.
    """
    def __init__(self) -> None:
        """Initializer"""
        # Constants
        self.R = 287.053            # J / (kg * K) specific gas constant for AIR
        self.g0 = 9.8               # m / s^2 gravitational acceleration on EARTH

        # Layer data
        self.h_layers = (0, 11000, 20000, 32000, 47000, 51000, 71000, 86000)
        self.lapse_rates = (-0.0065, 0.0, 0.001, 0.0028, 0.0, -0.0028, -0.002)
        self.T_layers = (288.15, 216.65, 216.65, 228.65, 270.65, 270.65, 214.65)
        self.P_layers = (101325.0, 22632.1, 5474.89, 868.019, 110.906, 66.9389, 3.95642)
        
        logger.debug("StandardAtmosphere1976 initialized")
    
    def _get_layer(self, h: float) -> int:
        """Return layer index for given altitude h."""
        for i in range(len(self.h_layers)- 1, -1, -1):
            if h >= self.h_layers[i]:
                return min(i, len(self.lapse_rates) - 1)
        return 0
    
    def temperature(self, h: float) -> float:
        """Temperature at given altitude h."""
        h = np.clip(h, 0, 86000)
        layer = self._get_layer(h)
        h_base = self.h_layers[layer]
        T_base = self.T_layers[layer]
        lapse = self.lapse_rates[layer]
        return T_base + lapse * (h - h_base)
    
    def pressure(self, h: float) -> float:
        """Pressure at given altitude h using barometric formula."""
        h = np.clip(h, 0, 86000)
        layer = self._get_layer(h)
        h_base = self.h_layers[layer]
        T_base = self.T_layers[layer]
        P_base = self.P_layers[layer]
        lapse = self.lapse_rates[layer]
        
        dh = h - h_base
        
        if abs(lapse) < 1e-10:
            # Isothermal layer
            return P_base * np.exp(-self.g0 * dh / (self.R * T_base))
        else:
            # Linear temperature gradient
            T = T_base + lapse * dh
            exponent = self.g0 / (self.R * lapse)
            return P_base * (T / T_base) ** (-exponent)
        
    def density(self, h: float) -> float:
        """Atmospheric density from ideal gas law at a given altitude h."""
        p = self.pressure(h)
        T = self.temperature(h)
        return p / (self.R * T)
    
    def scale_height(self, h: float) -> float:
        """Local scale height H = R * T(h) / g at given altitude h."""
        T = self.temperature(h)
        return self.R * T / self.g0
    

# -----------------------------------------------------------------------------
# Factory Function
# -----------------------------------------------------------------------------

def create_atmosphere(model: str="exponential", **kwargs) -> ExponentialAtmosphere | StandardAtmosphere1976:
    """
    Factory function for atmospheric models.
    
    Args:
        model: "exponential" or "standard1976"
        **kwargs: Params for ExponentialAtmosphere

    Returns:
        ExponentialAtmosphere | StandardAtmosphere1976: Atmosphere model instance
    """
    if model == "exponential":
        return ExponentialAtmosphere(**kwargs)
    elif model == "standard1976":
        return StandardAtmosphere1976()
    else:
        raise ValueError(f"Unknown atmosphere: {model}")
    

# -----------------------------------------------------------------------------
# Validation
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    exp = ExponentialAtmosphere()
    std = StandardAtmosphere1976()

    print("Altitude [km] | Exp ρ [kg/m³] | Std ρ [kg/m³] | Std T [K]")
    print("-" * 60)
        
    for h_km in [0, 5, 10, 15, 20, 30, 50, 80]:
        h = h_km * 1000
        print(f"{h_km:12} | {exp.density(h):13.6f} | {std.density(h):13.6f} | {std.temperature(h):8.2f}")