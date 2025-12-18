import numpy as np
from scipy.optimize import minimize
from config import HestonParams, GridConfig
from solver import HestonADI
import time
import multiprocessing as mp

def pricing_worker(args):
    params, grid, S0, v0 = args
    try:
        solver = HestonADI(params, grid)
        U_surface = solver.solve_silent()
        s_idx = np.abs(solver.S - S0).argmin()
        v_idx = np.abs(solver.v - v0).argmin()
        return U_surface[v_idx, s_idx]
    except:
        return None

class HestonCalibrator:
    def __init__(self, market_data, spot, r, T, q=0.0):
        self.market_data = market_data
        self.S0 = spot
        self.r = r
        self.q = q
        self.T = T
        # Safe Coarse Grid
        self.coarse_grid = GridConfig(N_S=60, N_v=30, N_t=60, use_non_uniform=True, v_max=0.5)

    def objective_function(self, x):
        kappa, theta, sigma, rho, v0 = x

        worker_args = []
        for K, price in self.market_data:
            p = HestonParams(self.S0, K, self.T, self.r, self.q, kappa, theta, sigma, rho, v0, False, True)
            worker_args.append((p, self.coarse_grid, self.S0, v0))

        with mp.Pool(processes=len(worker_args)) as pool:
            results = pool.map(pricing_worker, worker_args)

        error = 0.0
        for i, res in enumerate(results):
            if res is None or np.isnan(res): return 1e9
            error += (res - self.market_data[i][1]) ** 2

        print(f"Iter: k={kappa:.2f} th={theta:.2f} sig={sigma:.2f} rho={rho:.2f} v0={v0:.3f} | MSE={error:.4f}")
        return error

    def calibrate(self, initial_v0=0.04):
        x0 = [2.0, 0.04, 0.3, -0.7, initial_v0]
        bounds = ((0.1, 10.0), (0.01, 0.5), (0.01, 2.0), (-0.99, 0.99), (0.01, 0.5))

        print(f"--- Calibrating on {len(self.market_data)} strikes (Nelder-Mead) ---")
        st = time.time()
        res = minimize(self.objective_function, x0, method='Nelder-Mead', bounds=bounds, tol=0.1)
        print(f"--- Done in {time.time()-st:.1f}s ---")
        return res.x