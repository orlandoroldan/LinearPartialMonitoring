import math

import cvxpy as cp
import numpy as np

from utils import TOL, logdet


class Learner:
    """
    Everything the learners share: least squares estimate, confidence set and the main loop.
    A new learner only has to implement choose_action(env).
    """

    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)          # optional seed for reproducibility

    def choose_action(self, env):
        """
        Return the index of the next action. Available at this point:
        self.theta_t        estimate                      dim (d)
        self.z_t            estimate in basis W           dim (r)
        self.W_t            W^T V_t W                     dim (r, r)
        self.inv_W_t        its inverse
        self.beta_t_delta   radius of the confidence set
        self.G, self.h      theta in Theta <=> G z <= h   (None if no inequalities)
        """
        raise NotImplementedError

    def run(self, env, l=None, n=1000, delta=None):
        """
        env:
        l: regulariser                  scalar > 0   (default max_a ||M_a||^2)
        n: number of rounds             natural
        delta: confidence level                      (default 1/t^2)

        We write theta = theta0 + W z and estimate z (dim r).
        """
        if l is None:
            l = max(np.linalg.norm(M_a, 2) ** 2 for M_a in env.M)

        theta0 = env.theta0
        B = env.B
        assert(l > 0 and B > 0)

        r = env.r
        W = env.W
        self.G, self.h = env.Theta.local_constraints(theta0)
        if self.G is not None:
            self.setup_cone_problem(self.G, self.h)

        self.W_t = l * np.identity(r)
        leastsquares_term2 = np.zeros(r)
        beta_const_in = r * math.log(l)
        beta_const_out = math.sqrt(l) * B
        self.history = {"theta": [], "actions": []}

        for t in range(1, n + 1):
            # 1) least squares estimate
            self.inv_W_t = np.linalg.inv(self.W_t)
            z_t = self.inv_W_t @ leastsquares_term2
            if self.G is not None and np.any(self.G @ z_t > self.h):
                z_t = self.project(z_t, self.W_t, self.G, self.h)      # estimate left Theta
            self.z_t = z_t
            self.theta_t = theta0 + W @ z_t

            # 2) confidence set: center theta_t, shape W_t, radius beta_t_delta
            delta_t = 1 / t**2 if delta is None else delta
            log_term = logdet(self.W_t) - beta_const_in + 2 * math.log(1 / delta_t)
            self.beta_t_delta = env.rho * math.sqrt(max(log_term, 0)) + beta_const_out

            # 3) the learner picks an action
            a_t = self.choose_action(env)
            y_t = env.observe(a_t)

            # 4) update W_t and the least squares term
            MW = env.M[a_t] @ W
            self.W_t = self.W_t + MW.T @ MW
            leastsquares_term2 += MW.T @ (y_t - env.M[a_t] @ theta0)

            self.history["theta"].append(self.theta_t)
            self.history["actions"].append(a_t)

        return self.history

    def project(self, z, W_t, G, h):
        """Closest point to z (in the W_t norm) that satisfies G z <= h."""
        L = np.linalg.cholesky(W_t)                     # W_t = L L^T
        x = cp.Variable(len(z))
        problem = cp.Problem(cp.Minimize(cp.sum_squares(L.T @ (x - z))), [G @ x <= h])
        problem.solve(solver=cp.CLARABEL)
        return x.value
    
 
    def setup_cone_problem(self, G, h):
        """
        max  g @ z   s.t.  ||L^T z - center|| <= beta,   G z <= h
        Built once; only g, L, center and beta change between solves (much faster).
        """
        r = G.shape[1]
        self.z_var = cp.Variable(r)
        self.g_par = cp.Parameter(r)
        self.LT_par = cp.Parameter((r, r))
        self.center_par = cp.Parameter(r)
        self.beta_par = cp.Parameter(nonneg=True)
        constraints = [cp.norm(self.LT_par @ self.z_var - self.center_par) <= self.beta_par,
                       G @ self.z_var <= h]
        self.cone_problem = cp.Problem(cp.Maximize(self.g_par @ self.z_var), constraints)
        

    def max_over_confidence_set(self, g, z_t, W_t, beta, G, h):
        """max g @ (z - z_t) over the confidence set."""
        direction = np.linalg.solve(W_t, g)
        norm = math.sqrt(max(g @ direction, 0))         # ||g|| in the W_t^{-1} norm
        ellipsoid_max = beta * norm                     # closed form, ignores Theta
        if G is None or norm < TOL:
            return ellipsoid_max

        z_best = z_t + beta * direction / norm          # where the ellipsoid max is attained
        if np.all(G @ z_best <= h + TOL):               # it lies in Theta: closed form is exact
            return ellipsoid_max

        L = np.linalg.cholesky(W_t)
        scale = np.linalg.norm(g)                       # rescaling helps the solver
        self.g_par.value = g / scale
        self.LT_par.value = L.T
        self.center_par.value = L.T @ z_t
        self.beta_par.value = beta
        try:
            self.cone_problem.solve(solver=cp.CLARABEL)
        except cp.SolverError:
            return ellipsoid_max
        if self.cone_problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            return ellipsoid_max                        # still a valid upper bound
        return min(scale * self.cone_problem.value - g @ z_t, ellipsoid_max)