import numpy as np

def compute_greeks(S, v, U):
    """
    Computes Delta, Gamma, and Vega from the price surface U using finite differences.
    """
    # U has shape (Nv, NS)
    # S has shape (NS,)
    # v has shape (Nv,)

    # 1. DELTA (dU/dS) and GAMMA (d2U/dS2)
    # We use numpy gradient for interior points
    # axis=1 is the S-direction
    Delta = np.zeros_like(U)
    Gamma = np.zeros_like(U)

    for i in range(len(v)):
        # First Derivative (Delta)
        Delta[i, :] = np.gradient(U[i, :], S)
        # Second Derivative (Gamma)
        Gamma[i, :] = np.gradient(Delta[i, :], S)

    # 2. VEGA (dU/dv) * 0.01 (Usually quote Vega per 1% vol change)
    # axis=0 is the v-direction
    # Note: Heston Vega is sensitivity to variance v, but traders think in vol sigma.
    # dU/d(sigma) = dU/dv * dv/d(sigma) = dU/dv * 2*sigma
    Vega = np.zeros_like(U)

    for j in range(len(S)):
        # dU/dv
        dU_dv = np.gradient(U[:, j], v)

        v_clamped = np.maximum(v, 0.0)
        sigma_vec = np.sqrt(v_clamped)

        # Vega = dU/dv * 2 * sigma * 0.01
        Vega[:, j] = dU_dv * (2 * sigma_vec) * 0.01

    return Delta, Gamma, Vega