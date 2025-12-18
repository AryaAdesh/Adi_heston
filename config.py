from dataclasses import dataclass

@dataclass
class HestonParams:
    """Parameters for the Heston Stochastic Volatility Model."""
    S0: float       # Current Spot Price
    K: float        # Strike Price
    T: float        # Time to Maturity (years)
    r: float        # Risk-free rate
    q: float        # Dividend Yield
    kappa: float    # Mean reversion speed
    theta: float    # Long-term mean volatility
    sigma: float    # Volatility of volatility (vol-vol)
    rho: float      # Correlation
    v0: float       # Current Variance
    is_call: bool = True
    is_american: bool = True

@dataclass
class GridConfig:
    """Configuration for the finite difference grid."""
    N_S: int = 100
    N_v: int = 50
    N_t: int = 100
    S_max_ratio: float = 4.0
    v_max: float = 1.0
    use_non_uniform: bool = True