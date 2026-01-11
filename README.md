# Fragment Cloud Dispersion Simulator

Monte Carlo trajectory propagation for debris and fragment analysis with atmospheric drag modeling. Simulates N-body dispersion from a point source through atmosphere and computes hit probability distributions against target planes.

## Overview

This project numerically integrates fragment trajectories under gravity and aerodynamic drag using adaptive ODE solvers. Initial conditions are sampled from configurable distributions (velocity cone, log-normal mass, Gaussian drag coefficient), enabling Monte Carlo analysis of cloud dispersion and lethality envelopes.

All calculations use SI units. Atmospheric density follows either an exponential model or US Standard Atmosphere 1976.

## Physics

**Equations of Motion**

Each fragment evolves under gravity and quadratic drag:

```
dv/dt = g(h) - (ρ(h) / 2β) |v| v
dr/dt = v
```

where:
- `g(h)` = gravitational acceleration (9.81 m/s² or altitude-dependent)
- `ρ(h)` = atmospheric density
- `β = m / (Cd × A)` = ballistic coefficient

**Atmospheric Models**

Exponential atmosphere:
```
ρ(h) = ρ₀ exp(-h / H)

ρ₀ = 1.225 kg/m³  (sea level)
H  = 8500 m       (scale height)
```

US Standard Atmosphere 1976:
```
ρ(h) = P(h) / (R × T(h))

R = 287.053 J/(kg·K)
```

Piecewise temperature profile with 7 layers from 0-86 km.

**Ballistic Coefficient**

Determines drag sensitivity:
```
β = m / (Cd × A)    [kg/m²]
```

| Fragment Type | Typical β |
|---------------|-----------|
| Light debris  | 10-50     |
| Dense shrapnel | 100-300  |
| Bullets       | 200-400   |

Higher β → less drag → longer range.

**Cone Sampling**

Ejection directions sampled uniformly on spherical cap:
```
cos(θ) ~ Uniform(cos(θ_max), 1)
φ ~ Uniform(0, 2π)
```

This produces uniform probability per unit solid angle within the cone.

## Features

**Monte Carlo Sampling**
- Velocity: Gaussian speed, uniform direction on cone
- Mass: Log-normal, power-law, or uniform
- Drag coefficient: Gaussian with bounds (tumbling uncertainty)
- Area: Scaled by m^(2/3) or fixed

**Trajectory Propagation**
- SciPy DOP853 integrator (8th order Dormand-Prince)
- Adaptive timestepping with rtol=1e-8, atol=1e-10
- Ground impact detection via event functions

**Output Statistics**
- Cloud centroid and covariance vs time
- RMS dispersion radius at target altitudes
- Hit probability vs lethal radius curves
- Per-fragment impact locations and velocities

## Project Structure

```
fragment-cloud-sim/
├── backend/
│   ├── atmosphere.py     # Density models
│   ├── fragment.py       # Fragment and FragmentCloud classes
│   ├── propagator.py     # ODE integration
│   ├── sampler.py        # Monte Carlo IC sampling
│   ├── simulator.py      # Orchestration
│   ├── app.py            # Flask REST server 
├── frontend/
│   ├── src/
│   │   ├── App.jsx       # Main React component
│   │   ├── App.css       # Dark theme styles
│   │   └── main.jsx
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
├── venv
├── README.md
└── requirements.txt
```

## Installation

### Backend

Requires Python 3.10+ with NumPy, SciPy, Flask.

```bash
cd backend
pip install -r requirements.txt
python api.py
```

Server runs on `http://localhost:5000`

### Frontend

```bash
cd frontend
npm install
npm run dev
```

App runs on `http://localhost:5173`

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/status` | GET | Health check |
| `/api/defaults` | GET | Default configuration |
| `/api/atmosphere` | GET | Atmospheric density profile |
| `/api/simulate` | POST | Run full simulation |
| `/api/simulate/quick` | POST | Statistics only (no trajectories) |
| `/api/validate` | POST | Validate configuration |
| `/api/hit-probability` | POST | P(hit) vs radius analysis |

### Example Request

```bash
curl -X POST http://localhost:5000/api/simulate \
  -H "Content-Type: application/json" \
  -d '{
    "simulation": {
      "n_fragments": 100,
      "origin": [0, 0, 10000],
      "atmosphere_model": "exponential",
      "max_time": 300
    },
    "sampler": {
      "velocity": {
        "speed_mean": 500,
        "cone_half_angle_deg": 15,
        "direction": [0.8, 0, -0.6]
      }
    }
  }'
```

## Parameters

### Simulation

| Parameter | Description | Default |
|-----------|-------------|---------|
| `n_fragments` | Monte Carlo ensemble size | 100 |
| `origin` | Ejection point [x, y, z] (m) | [0, 0, 10000] |
| `atmosphere_model` | "exponential" or "standard1976" | exponential |
| `max_time` | Maximum integration time (s) | 300 |
| `target_altitudes` | Altitudes for statistics (m) | [0, 1000, 5000] |

### Velocity Distribution

| Parameter | Description | Default |
|-----------|-------------|---------|
| `speed_mean` | Mean ejection speed (m/s) | 500 |
| `speed_std` | Speed standard deviation (m/s) | 50 |
| `cone_half_angle_deg` | Ejection cone half-angle (°) | 15 |
| `direction` | Central direction [x, y, z] | [1, 0, 0] |

### Mass Distribution

| Parameter | Description | Default |
|-----------|-------------|---------|
| `distribution` | "lognormal", "uniform", "power_law" | lognormal |
| `mass_mean` | Mean mass (kg) | 0.1 |
| `mass_std` | Mass std dev (kg) | 0.05 |
| `mass_min` | Minimum mass (kg) | 0.01 |
| `mass_max` | Maximum mass (kg) | 1.0 |

## Validation

**Gravity-only trajectory:** With zero atmospheric density, numerical solution matches analytical ballistic trajectory within 10⁻¹¹ m at impact.

**Drag deceleration:** Fragment with β = 125 kg/m² starting at 500 m/s decelerates to 45 m/s terminal velocity, consistent with equilibrium condition v_t = √(2βg/ρ).

**Cone sampling:** 10,000 samples produce uniform distribution on spherical cap with χ² test p-value > 0.05.

## Tech Stack

**Backend:**
- Python 3.10+
- NumPy, SciPy (ODE integration)
- Flask (HTTP server)

**Frontend:**
- React 18
- Plotly.js (3D visualization)
- Vite (build tool)

## References

1. US Standard Atmosphere, 1976. NOAA-S/T 76-1562
2. Sutton, G.P. & Biblarz, O. *Rocket Propulsion Elements* (2016), Chapter 4
3. Zipfel, P.H. *Modeling and Simulation of Aerospace Vehicle Dynamics* (2007)

## License

MIT