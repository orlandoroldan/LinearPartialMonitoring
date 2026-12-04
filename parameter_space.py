import math

import cvxpy as cp
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import linprog

from utils import TOL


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
            if not np.allclose(self.A @ self._theta0, self.b):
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