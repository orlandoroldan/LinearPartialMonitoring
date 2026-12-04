import numpy as np
from scipy.optimize import linprog
from scipy.special import ndtr, ndtri

from base_learner import Learner


class ThompsonSamplingLearner(Learner):
    """
    Sample theta from the Gaussian posterior, restricted to Theta, and play the best
    action for that sample:
        z ~ N(z_free, scale^2 W_t^{-1})  conditioned on  G z <= h
        theta = theta0 + W z,   a_t = argmax_a <Phi[a], theta>

    scale   standard deviation factor (default env.rho, the Gaussian posterior).
            Pass a larger value for more exploration.
    The confidence radius beta_t_delta and delta are not used.
    """

    def __init__(self, seed=42, scale=None, max_tries=100, burn_in=200):
        super().__init__(seed)
        self.scale = scale
        self.max_tries = max_tries          # rejection sampling attempts
        self.burn_in = burn_in              # hit-and-run steps if rejection fails

    def choose_action(self, env):
        theta = self.sample_theta(env)
        self.history.setdefault("theta_sample", []).append(theta)
        reward = env.Phi @ theta
        best = np.flatnonzero(reward >= reward.max() - 1e-9)    # break ties at random
        return int(self.rng.choice(best))

    def sample_theta(self, env):
        scale = env.rho if self.scale is None else self.scale
        L = np.linalg.cholesky(self.W_t)                        # W_t = L L^T
        # z = z_free + A u with u ~ N(0, I) has covariance scale^2 W_t^{-1}
        A = scale * np.linalg.inv(L.T)

        if self.G is None:
            z = self.z_free + A @ self.rng.standard_normal(env.r)
        else:
            z = self.sample_constrained(A)
        return env.theta0 + env.W @ z

    def sample_constrained(self, A):
        # 1) rejection sampling: exact, and fast if the posterior mostly lies in Theta
        for _ in range(self.max_tries):
            z = self.z_free + A @ self.rng.standard_normal(len(self.z_free))
            if np.all(self.G @ z <= self.h):
                return z

        # 2) otherwise hit-and-run (approximate), started just inside Theta
        start = 0.999 * self.z_t + 0.001 * self.interior_point()
        u = np.linalg.solve(A, start - self.z_free)
        G_u, h_u = self.G @ A, self.h - self.G @ self.z_free   # constraints: G_u u <= h_u

        for _ in range(self.burn_in):
            d = self.rng.standard_normal(len(u))
            d /= np.linalg.norm(d)
            slope, slack = G_u @ d, h_u - G_u @ u
            up, down = slope > 1e-12, slope < -1e-12
            hi = np.min(slack[up] / slope[up]) if up.any() else np.inf
            lo = np.max(slack[down] / slope[down]) if down.any() else -np.inf
            if hi > lo:
                # along the line u + s d the density is a standard normal centred at -u @ d
                mean = -u @ d
                u = u + (mean + self.truncated_normal(lo - mean, hi - mean)) * d
        return self.z_free + A @ u

    def truncated_normal(self, lo, hi):
        """Standard normal conditioned on [lo, hi] (inverse CDF)."""
        flip = lo > 0                           # work in the lower tail for accuracy
        if flip:
            lo, hi = -hi, -lo
        p = self.rng.uniform(ndtr(lo), ndtr(hi))
        x = float(np.clip(ndtri(p), lo, hi))
        return -x if flip else x

    def interior_point(self):
        """A point strictly inside {z : G z <= h} (centre of a ball of radius <= 1)."""
        r = self.G.shape[1]
        norms = np.linalg.norm(self.G, axis=1)
        res = linprog(np.r_[np.zeros(r), -1.0], A_ub=np.c_[self.G, norms], b_ub=self.h,
                      bounds=[(None, None)] * r + [(0, 1)], method="highs")
        return res.x[:r]