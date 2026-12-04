import typing
import numpy as np
from scipy.linalg import null_space, solve_triangular
from scipy.optimize import linprog
import math
import cvxpy as cp

TOL = 1e-9


class policy:
    """
    Distribution mu on two actions.
    """
    def __init__(self, seed = 42):
        self.a = -1
        self.b = -1
        self.p = 0 # p = probability of sampling self.a
        self.rng = np.random.default_rng(seed)
        
    def sample(self):
        x = self.rng.random() < self.p
        if x == 0: return self.a
        return self.b
       

def logdet(W):
    sign, logabsdet = np.linalg.slogdet(W)
    if sign <= 0:
        raise ValueError("Matrix is not positive definite!")
    return logabsdet
  
  
class ParameterSpace:
    """ 
    Theta.
    - no constraints: R^d
    - affine subspace (Ax = b)
    - polytope (Ax <= b)
    """
    
    
    def __init__(self, d, A=None, b=None, name="Rd"):
        assert(name in ['Rd', 'equality', 'inequality'])

        self.d = d
        self.name = name
        self.A = self.b = None
        if name != "Rd":
            assert A is not None and b is not None, "A and b are required"
            self.A = np.atleast_2d(np.asarray(A, float))
            self.b = np.atleast_1d(np.asarray(b, float))
            assert self.A.shape == (self.b.size, d)
        
        if name == "Rd":
            self.W = np.eye(d)
            self._theta0 = np.zeros(d)
        
        elif name == "equality":
            self._theta0 = np.linalg.pinv(self.A) @ self.b
            if not np.allclose(self.A @ self._point, self.b):
                raise ValueError("A x = b has no solution")
            self.W = null_space(self.A)
            
        elif name == "inequality":
            x = cp.Variable(d)
            prob = cp.Problem(cp.Minimize(cp.sum_squares(x)), [self.A @ x <= self.b])
            prob.solve(solver=cp.CLARABEL)
            if x.value is None:
                raise ValueError("The polytope A x <= b is empty")
            self._theta0 = x.value                               # point of Theta closest to 0
            implicit = self._implicit_equalities()
            self.W = null_space(self.A[implicit]) if implicit.any() else np.eye(d)
                        
        self.r = self.W.shape[1] # r <= d
        if self.r == 0:
            raise ValueError("Theta is a single point, there is nothing to learn")
        
        
    def _implicit_equalities(self):
        """Rows with a_i x = b_i on all of Theta (e.g. x <= 1 together with -x <= -1)."""
        flags = np.zeros(self.b.size, dtype=bool)
        for i, (a_i, b_i) in enumerate(zip(self.A, self.b)):
            res = linprog(a_i, A_ub=self.A, b_ub=self.b, bounds=(None, None), method="highs")
            flags[i] = res.status == 0 and res.fun >= b_i - 1e-9
        return flags

    def theta0(self):
        """Default prior estimate: the point of Theta with the smallest norm."""
        return self._theta0.copy()

    def contains(self, theta, tol=1e-6):
        """
        Check whether theta is in Theta (parameter space)
        """
        if self.name == "Rd":
            return True
        if self.name == "equality":
            return bool(np.all(np.abs(self.A @ theta - self.b) <= tol))
        return bool(np.all(self.A @ theta <= self.b + tol))

    def local_constraints(self, center):
        """(G, h) such that  center + W z in Theta  <=>  G z <= h  (None if no inequalities)."""
        if self.name != "inequality":
            return None, None
        G = self.A @ self.W
        h = self.b - self.A @ center
        keep = np.linalg.norm(G, axis=1) > 1e-10                # drop implicit equalities
        if not keep.any():
            return None, None
        return G[keep], np.maximum(h[keep], 0.0)
        
    def sample(self, rng, center, B, burn_in=500):
        """A random theta in Theta with ||theta - theta0|| <= B (center must lie in Theta)."""
        G, h = self.local_constraints(center)
        if G is None:                                           # uniform on an r-dim ball
            z = rng.normal(size=self.r)
            z *= B * rng.random() ** (1 / self.r) / np.linalg.norm(z)
            return center + self.W @ z

        # polytope intersected with the ball: hit-and-run started at an interior point
        z, s = cp.Variable(self.r), cp.Variable()
        cons = [G @ z + s * np.linalg.norm(G, axis=1) <= h, cp.norm(z) + s <= B]
        cp.Problem(cp.Maximize(s), cons).solve(solver=cp.CLARABEL)
        z = z.value
        for _ in range(burn_in):
            u = rng.normal(size=self.r)
            u /= np.linalg.norm(u)
            zu = z @ u
            root = math.sqrt(max(zu**2 - z @ z + B**2, 0.0))
            lo, hi = -zu - root, -zu + root
            slope, slack = G @ u, h - G @ z
            if np.any(slope > TOL):
                hi = min(hi, np.min(slack[slope > TOL] / slope[slope > TOL]))
            if np.any(slope < -TOL):
                lo = max(lo, np.max(slack[slope < -TOL] / slope[slope < -TOL]))
            if hi > lo:
                z = z + rng.uniform(lo, hi) * u
        return center + self.W @ z        
        
        
class Environment:
    """
    Linear Partial Monitoring game with
    G= (A, (phi_a), (M_a), Theta)
    """
    
    def __init__(self, actions, Phi, M, Theta, rho=1.0, B=1.0, seed=42):
        
        """
        actions: Action set A           natural > 0
        Theta: parameter set            
        Phi: feature maps Phi[a]        dim (d)
        M: feedback maps M[a]           dim (m, d)
        W: basis                        dim (d, r)
        theta_opt: optimal theta        dim (d)
        """
        self._rng = np.random.default_rng(seed)

        self.actions = actions
        self.Theta = Theta
        self.W = Theta.W
        
        
        self.Phi = np.asarray(Phi, dtype=np.float64)
        self.M = np.asarray(M, dtype=np.float64)
        if self.M.ndim == 2:
            self.M = self.M[:, None, :]
        
        assert self.Phi.shape == (self.actions, self.d)
        assert self.M.shape[0] == self.actions and self.M.shape[2] == self.d
        
        
        self.Phi = self.Phi / max(np.linalg.norm(self.Phi, 2, axis=1).max(), TOL)
                    
        self.rho = rho
        self.B = B
        
        self.r, self.d = self.W.shape
        self.m = self.M.shape[1]
        
        self.theta0 = self.Theta.theta0()
        self._theta_opt = np.asarray(self.Theta.sample(self.rng, self.theta0, B), np.float64) # sample from Theta         
        assert Theta.contains(self.theta0), "theta0 must lie in Theta"
        assert Theta.contains(self._theta_opt), "theta_star must lie in Theta"
        assert np.linalg.norm(self._theta_opt - self.theta0) <= B + 1e-6, \
            "||theta_star - theta0|| exceeds B"
        
        self._reward_opt = np.max(self.Phi @ self._theta_opt)
        
        self._observations = []
        self._rewards = []
        self._regret = []
        self._actions = []
        

    def observe(self, a):
        # observation
        y = self.M[a] @ self._theta_opt + self.rng.normal(0.0, self.rho, size=self.m)  
        reward = self.Phi[a] @ self._theta_opt
        self._observations.append(y)
        self._rewards.append(reward)
        self._regret.append(self._reward_opt - reward)
        self._actions.append(a)
        return y
    
    def get_regret(self):
        return self._regret
    
    def get_observations(self):
        return self._observations
    
    def get_actions(self):
        return self._actions
    
    def cumulative_regret(self):
        return np.cumsum(self._regret)
    
    def reset(self, seed=None):
        self._observations, self._rewards, self._regret, self._actions = [], [], [], []
        if seed is not None:
            self._rng = np.random.default_rng(seed)
    
    
class _ConeSolver:
    """max c.u  s.t. ||u|| <= radius, G u <= h.  Compiled once, re-solved with new data."""

    def __init__(self, n_con, r):
        self.u = cp.Variable(r)
        self.c = cp.Parameter(r)
        self.G = cp.Parameter((n_con, r))
        self.h = cp.Parameter(n_con)
        self.radius = cp.Parameter(nonneg=True)
        self.problem = cp.Problem(cp.Maximize(self.c @ self.u),
                                  [cp.norm(self.u) <= self.radius, self.G @ self.u <= self.h])

    def solve(self, c, G, h, radius, fallback):
        self.c.value, self.G.value, self.h.value, self.radius.value = c, G, h, radius
        try:
            self.problem.solve(solver=cp.CLARABEL)
        except cp.SolverError:
            return fallback
        if self.problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            return fallback                 # fallback = ellipsoid bound, still valid
        return min(self.problem.value, fallback)
    
    
class IDSLearner:
    
    def __init__(self, seed=42, approximate_ids=False, fast_gaps=False):
        self.rng = np.random.default_rng(seed)          # optional seed for reproducibility
        self.approximate_ids = approximate_ids          # Equation (2) of paper
        self.fast_gaps = fast_gaps                      # Equation (23) - section 5.1
       
    def choose_action(self, mu_t):
        """
        mu_t = [[a,b], p]
        """
        return mu_t.sample()

    def ids_lpm(self, env, l=None, n=1000, delta=None):
        """
        
        env:
        l: regulariser                  scalar > 0
        theta0: prior estimate          dim (d)
        B: norm bound                   scalar > 0
        rho2: rho^2                     scalar >= 0
        n: number of rounds             natural
        """
        
        if l is None:
            l = max(np.linalg.norm(M_a, 2) ** 2 for M_a in env.M)
        
        theta0 = env.theta0
        B = env.B       
        assert(l > 0 and B > 0)

        d = env.d
        r = env.r
        W = env.W
        G, h = env.Theta.local_constraints(theta0)
        if G is not None:
            self.setup_cone_problem(G, h)
        m = env.m
        
        
        V_t = l*np.identity(d, dtype=np.float64)
        inv_V_t = (1/l)*np.identity(d, dtype=np.float64)
        W_t = l*np.identity(r, dtype=np.float64)
        
        leastsquares_term2 = np.zeros(r)
        beta_const_in = r*math.log(l)
        beta_const_out = math.sqrt(l)*B
        action_to_Ma_W = {}
        
        history = {"theta": [], "gaps": [], "actions": []}     
                
        for t in range(1, n + 1):
            # 1) least squares estimate
            inv_W_t = np.linalg.inv(W_t)
            z_t = inv_W_t @ leastsquares_term2
            if G is not None and np.any(G @ z_t > h):
                z_t = self.project(z_t, W_t, G, h)      # estimate left Theta
            theta_t = theta0 + W @ z_t

            # 2) confidence set: center theta_t, shape W_t, radius beta_t_delta
            delta_t = 1 / t**2 if delta is None else delta
            log_term = logdet(W_t) - beta_const_in + 2 * math.log(1 / delta_t)
            beta_t_delta = env.rho * math.sqrt(max(log_term, 0)) + beta_const_out

            # 3) gap estimates and information gain
            gap_estimates = self.compute_gap_estimates(env, theta_t, z_t, W_t, beta_t_delta, G, h)
            info_gain = np.zeros(env.actions)
            for a in range(env.actions):
                MW = env.M[a] @ W
                info_gain[a] = 0.5 * logdet(np.identity(env.m) + MW @ inv_W_t @ MW.T)

            # 4) sample an action from the IDS distribution and observe
            mu_t = self.ids_distribution(env.actions, gap_estimates, info_gain)
            a_t = self.choose_action(mu_t)
            y_t = env.observe(a_t)

            # 5) update W_t and the least squares term
            if a_t not in action_to_Ma_W:
                action_to_Ma_W[a_t] = env.M[a_t] @ W
            MW = action_to_Ma_W[a_t]
            W_t = W_t + MW.T @ MW
            leastsquares_term2 += MW.T @ (y_t - env.M[a_t] @ theta0)

            history["theta"].append(theta_t)
            history["gaps"].append(gap_estimates)
            history["actions"].append(a_t)

        return history
    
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

    def compute_gap(self, env, a, b, theta_t, z_t, W_t, beta, G, h):
        """max_{theta in confidence set} <Phi[b] - Phi[a], theta>"""
        diff = env.Phi[b] - env.Phi[a]
        return diff @ theta_t + self.max_over_confidence_set(env.W.T @ diff, z_t, W_t, beta, G, h)

    def compute_gap_estimates(self, env, theta_t, z_t, W_t, beta, G=None, h=None):
        """For each action a, maximise over (b, theta) the value <Phi[b] - Phi[a], theta>."""
        args = (theta_t, z_t, W_t, beta, G, h)
        k = env.actions

        def largest_gap(a):
            best = 0.0                                          # value for b = a
            for b in range(k):
                diff = env.Phi[b] - env.Phi[a]
                g = env.W.T @ diff
                upper = diff @ theta_t + beta * math.sqrt(max(g @ np.linalg.solve(W_t, g), 0))
                if b != a and upper > best:                     # otherwise b cannot improve
                    best = max(best, self.compute_gap(env, a, b, *args))
            return best

        if not self.fast_gaps:
            return np.array([largest_gap(a) for a in range(k)])

        # Eq. (23): compare every action only with the empirically best action a_hat
        a_hat = int(np.argmax(env.Phi @ theta_t))
        delta_hat = largest_gap(a_hat)
        gaps = np.zeros(k)
        for a in range(k):
            extra = self.compute_gap(env, a, a_hat, *args) if a != a_hat else 0.0
            gaps[a] = max(delta_hat + extra, 0.0)
        return gaps

    def ids_distribution(self, actions, gap_estimates, info_gain) -> policy:
        """Try pairs of actions and mix each pair optimally (Lemma 22)."""
        greedy = int(np.argmin(gap_estimates))
        if gap_estimates[greedy] <= 1e-8:               # nothing to lose: just play it
            return policy(greedy, greedy, 1.0, self.rng)

        first_actions = [greedy] if self.approximate_ids else range(actions)

        best_ratio = np.inf
        best_policy = policy(greedy, greedy, 1.0, self.rng)   # used if nothing is informative

        for a in first_actions:
            for b in range(actions):
                # order the pair such that gap1 <= gap2
                i, j = (a, b) if gap_estimates[a] <= gap_estimates[b] else (b, a)
                gap1, gap2 = gap_estimates[i], gap_estimates[j]
                info1, info2 = info_gain[i], info_gain[j]

                # p = probability of the second action (j)
                if info2 <= info1:
                    p = 0.0
                elif gap2 == gap1:
                    p = 1.0
                else:
                    p = gap1 / (gap2 - gap1) - 2 * info1 / (info2 - info1)
                    p = min(max(p, 0.0), 1.0)

                gap = (1 - p) * gap1 + p * gap2
                info = (1 - p) * info1 + p * info2
                if info > 0 and gap**2 / info < best_ratio:
                    best_ratio = gap**2 / info
                    best_policy = policy(i, j, 1 - p, self.rng)   # 1 - p = probability of i

        return best_policy