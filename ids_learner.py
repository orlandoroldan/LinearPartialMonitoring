import math

import numpy as np

from base_learner import Learner
from utils import logdet


class policy:
    """
    Distribution mu on two actions: a with probability p, b with probability 1 - p.
    """
    def __init__(self, a, b, p, rng):
        self.a = a
        self.b = b
        self.p = p
        self.rng = rng

    def sample(self):
        return self.a if self.rng.random() < self.p else self.b


class IDSLearner(Learner):
    """Information-directed sampling, Algorithm 2."""

    def __init__(self, seed=42, approximate_ids=False, fast_gaps=False):
        super().__init__(seed)
        self.approximate_ids = approximate_ids          # Equation (2) of paper
        self.fast_gaps = fast_gaps                      # Equation (23) - section 5.1

    def choose_action(self, env):
        gap_estimates = self.compute_gap_estimates(env, self.theta_t, self.z_t, self.W_t,
                                                   self.beta_t_delta, self.G, self.h)
        info_gain = self.compute_info_gain(env)
        self.history.setdefault("gaps", []).append(gap_estimates)
        mu_t = self.ids_distribution(env.actions, gap_estimates, info_gain)
        return mu_t.sample()

    def compute_info_gain(self, env):
        """Equation (12)."""
        info_gain = np.zeros(env.actions)
        for a in range(env.actions):
            MW = env.M[a] @ env.W
            info_gain[a] = 0.5 * logdet(np.identity(env.m) + MW @ self.inv_W_t @ MW.T)
        return info_gain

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