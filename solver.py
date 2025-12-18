import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg as spla
from config import HestonParams, GridConfig
from grid import generate_non_uniform_grid, HestonOperators

class HestonADI:
    def __init__(self, params: HestonParams, grid_config: GridConfig):
        self.p = params
        self.g = grid_config

        conc_S = self.p.K if self.g.use_non_uniform else None

        self.S = generate_non_uniform_grid(
            0, self.p.K * self.g.S_max_ratio, self.g.N_S, concentration_point=conc_S, c=1.5
        )
        self.v = generate_non_uniform_grid(
            0, self.g.v_max, self.g.N_v, concentration_point=self.p.v0, c=0.5
        )

        self.ops = HestonOperators(self.S, self.v, self.p)
        self.A_mix = self.ops.A_mix
        self.A1 = self.ops.A_S
        self.A2 = self.ops.A_v

        # Initial Condition (Payoff)
        self.S_mat, self.v_mat = np.meshgrid(self.S, self.v, indexing='xy')

        if self.p.is_call:
            self.payoff = np.maximum(self.S_mat - self.p.K, 0)
        else:
            self.payoff = np.maximum(self.p.K - self.S_mat, 0)

        self.U = self.payoff.flatten()
        self.N_dof = self.g.N_S * self.g.N_v
        self.I = sparse.eye(self.N_dof, format='csc')

    def solve(self, verbose=True):
        dt = self.p.T / self.g.N_t
        solve_A1, solve_A2 = None, None
        payoff_vec = self.payoff.flatten()

        if verbose: print(f"Solving {self.g.N_t} time steps...")

        for t in range(self.g.N_t):
            # Rannacher Smoothing
            theta = 1.0 if t < 4 else 0.5

            if t == 0 or t == 4:
                LHS1 = self.I - theta * dt * self.A1
                LHS2 = self.I - theta * dt * self.A2
                solve_A1 = spla.factorized(LHS1)
                solve_A2 = spla.factorized(LHS2)

            explicit = (self.I + (1-theta)*dt*(self.A1 + self.A2))
            rhs_explicit = explicit.dot(self.U) + (dt * self.A_mix).dot(self.U)

            Y1 = solve_A1(rhs_explicit)
            rhs_step2 = Y1 - theta * dt * self.A2.dot(self.U)
            U_new = solve_A2(rhs_step2)

            if self.p.is_american:
                U_new = np.maximum(U_new, payoff_vec)

            self.U = U_new

            if verbose and t % 50 == 0:
                print(f"Step {t}/{self.g.N_t} complete")

        return self.U.reshape((self.g.N_v, self.g.N_S))

    def compute_greeks(self, U_surface):
        Delta = np.zeros_like(U_surface)
        Gamma = np.zeros_like(U_surface)
        Vega = np.zeros_like(U_surface)

        for i in range(self.g.N_v):
            Delta[i, :] = np.gradient(U_surface[i, :], self.S)
            Gamma[i, :] = np.gradient(Delta[i, :], self.S)

        for j in range(self.g.N_S):
            dU_dv = np.gradient(U_surface[:, j], self.v)
            v_clamped = np.maximum(self.v, 1e-9)
            sigma = np.sqrt(v_clamped)
            Vega[:, j] = dU_dv * (2 * sigma) * 0.01

        return Delta, Gamma, Vega