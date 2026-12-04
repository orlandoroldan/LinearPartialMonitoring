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
    
    def __init__(self):
        self.rng = np.random.default_rng(42)          # optional seed for reproducibility
       
    def choose_action(self, mu_t):
        """
        mu_t = [[a,b], p]
        """
        x = self.rng.random() < mu_t.p
        return 0


    def ids_lpm(self, env, l, theta0, B, n, delta):
        """
        
        env:
        l: regulariser                  scalar > 0
        theta0: prior estimate          dim (d)
        B: norm bound                   scalar > 0
        rho2: rho^2                     scalar >= 0
        n: number of rounds             natural
        """
        assert(l > 0 and B > 0)

        d = env.d
        r = env.r
        m = env.m
        
        theta = []
        
        V_t = l*np.identity(d, dtype=np.float32)
        inv_V_t = (1/l)*np.identity(d, dtype=np.float32)
        leastsquares_term2 = l*theta0
        
        W_t = l*np.identity(r, dtype=np.float32)
        beta_const_in = logdet(W_t) - 2*math.log(1/delta)
        beta_const_out = math.sqrt(l)*B
        
        action_to_Ma_cov = {}
        action_to_Ma_cov_W = {}
        
        a_t = 0 # index to action
        y_t = np.zeros(m, dtype=np.float32)
        for t in range(n):
            
            leastsquares_term2 += env.M[a_t].T @ y_t
            theta_t = inv_V_t*leastsquares_term2
            theta.append(theta_t)
            
            # update V_t and W_t
            if a_t not in action_to_Ma_cov:
                action_to_Ma_cov[a_t] = env.M[a_t] @ env.M[a_t].T    
                action_to_Ma_cov_W[a_t] = env.W.T @ action_to_Ma_cov[a_t] @ env.W
            V_t = V_t + action_to_Ma_cov[a_t]
            W_t = W_t + action_to_Ma_cov_W[a_t]
            
            beta_t_delta = env.rho*math.sqrt(logdet(W_t) - beta_const_in) + beta_const_out
            # confidence set described by [theta_t, V_t, beta_t_delta] : center, projector matrix, radius

            gap_estimates = self.compute_gap_estimates(env, theta_t, V_t, W_t, beta_t_delta) # TODO: for each action, find (b, theta) maximizing <Phi[b] - Phi[a], theta>
            info_gain = [0 for _ in range(env.actions)] 
            inv_V_t = np.inverse(V_t)
            for a in range(env.actions):
                gap_estimates[a] = ...
                info_gain[a] = (1/2)*logdet(np.identity(m) + self.M[a]*inv_V_t*self.M[a].T)
                    
            mu_t = self.ids_distribution(env.actions, gap_estimates, info_gain)
            a_t = mu_t.sample()
            y_t = env.observe(a_t)     

 
    @staticmethod
    def compute_info_gain(MW, L):
        """I(a) = 1/2 logdet(1_m + (M_a W) W_t^{-1} (M_a W)^T), for all a."""
        k, m, r = MW.shape
        X = solve_triangular(L, MW.reshape(k * m, r).T, lower=True).T.reshape(k, m, r)
        return 0.5 * np.linalg.slogdet(np.eye(m) + X @ np.transpose(X, (0, 2, 1)))[1]
    
 
    def ids_distribution(self, actions, gap_estimates, info_gain) -> policy:
        # approximation where we choose pair of two actions
        gap = np.asarray(gap_estimates, np.float64)
        info = np.asarray(info_gain, np.float64)
        
        if self.approximate_ids:
            i,j = np.full(actions, greedy)
        for a in range(actions):
            for b in range(a + 1, actions):
                ...
         
    def compute_gap_estimates(self, env, theta_t, V_t, beta):
    
    
    
    
