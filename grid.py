import numpy as np
from scipy import sparse

def generate_non_uniform_grid(start, end, num_points, concentration_point=None, c=1.5):
    """Generates a grid. Uses Sinh transformation if concentration_point is provided."""
    if concentration_point is None:
        return np.linspace(start, end, num_points)

    xi = np.linspace(0, 1, num_points)
    x_min, x_max, x_k = start, end, concentration_point

    if x_k <= x_min or x_k >= x_max:
        return np.linspace(start, end, num_points)

    alpha = np.arcsinh((x_min - x_k) / c)
    beta = np.arcsinh((x_max - x_k) / c)

    return x_k + c * np.sinh(alpha + xi * (beta - alpha))

def get_deriv_coeffs(x):
    """Finite difference coefficients for non-uniform grid."""
    N = len(x)
    d1_lower, d1_main, d1_upper = np.zeros(N), np.zeros(N), np.zeros(N)
    d2_lower, d2_main, d2_upper = np.zeros(N), np.zeros(N), np.zeros(N)

    for i in range(1, N-1):
        h_minus = x[i] - x[i-1]
        h_plus = x[i+1] - x[i]

        # 1st Deriv
        d1_lower[i] = -h_plus / (h_minus * (h_minus + h_plus))
        d1_main[i]  = (h_plus - h_minus) / (h_minus * h_plus)
        d1_upper[i] = h_minus / (h_plus * (h_minus + h_plus))

        # 2nd Deriv
        d2_lower[i] = 2 / (h_minus * (h_minus + h_plus))
        d2_main[i]  = -2 / (h_minus * h_plus)
        d2_upper[i] = 2 / (h_plus * (h_minus + h_plus))

    return (d1_lower, d1_main, d1_upper), (d2_lower, d2_main, d2_upper)

class HestonOperators:
    def __init__(self, S_grid, v_grid, params):
        self.S = S_grid
        self.v = v_grid
        self.NS = len(S_grid)
        self.Nv = len(v_grid)
        self.params = params

        self.A_S = self._build_S_operator()
        self.A_v = self._build_v_operator()
        self.A_mix = self._build_mixed_operator()

    def _build_S_operator(self):
        (d1_l, d1_m, d1_u), (d2_l, d2_m, d2_u) = get_deriv_coeffs(self.S)
        data_lower, data_main, data_upper = [], [], []

        for j in range(self.Nv):
            v_j = self.v[j]
            drift = (self.params.r - self.params.q) * self.S
            diff = 0.5 * v_j * (self.S ** 2)

            l = drift * d1_l + diff * d2_l
            m = drift * d1_m + diff * d2_m - 0.5 * self.params.r
            u = drift * d1_u + diff * d2_u

            data_main.extend(m)
            data_lower.extend(l[1:])
            data_upper.extend(u[:-1])

            if j < self.Nv - 1:
                data_lower.append(0)
                data_upper.append(0)

        return sparse.diags([data_lower, data_main, data_upper], [-1, 0, 1],
                            shape=(self.NS*self.Nv, self.NS*self.Nv), format='csc')

    def _build_v_operator(self):
        (d1_l, d1_m, d1_u), (d2_l, d2_m, d2_u) = get_deriv_coeffs(self.v)

        drift = self.params.kappa * (self.params.theta - self.v)
        diff = 0.5 * (self.params.sigma ** 2) * self.v

        l = drift * d1_l + diff * d2_l
        m = drift * d1_m + diff * d2_m - 0.5 * self.params.r
        u = drift * d1_u + diff * d2_u

        Av_1D = sparse.diags([l[1:], m, u[:-1]], [-1, 0, 1], shape=(self.Nv, self.Nv))
        I_S = sparse.eye(self.NS)
        return sparse.kron(Av_1D, I_S, format='csc')

    def _build_mixed_operator(self):
        (d1s_l, d1s_m, d1s_u), _ = get_deriv_coeffs(self.S)
        Ds_1D = sparse.diags([d1s_l[1:], d1s_m, d1s_u[:-1]], [-1, 0, 1], shape=(self.NS, self.NS))

        (d1v_l, d1v_m, d1v_u), _ = get_deriv_coeffs(self.v)
        Dv_1D = sparse.diags([d1v_l[1:], d1v_m, d1v_u[:-1]], [-1, 0, 1], shape=(self.Nv, self.Nv))

        D_sv = sparse.kron(Dv_1D, Ds_1D, format='csc')

        S_mat, v_mat = np.meshgrid(self.S, self.v)
        coeffs = self.params.rho * self.params.sigma * v_mat.flatten() * S_mat.flatten()
        return sparse.diags(coeffs).dot(D_sv)