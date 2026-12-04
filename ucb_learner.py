import numpy as np

from base_learner import Learner


class UCBLearner(Learner):
    """
    Optimism: play the action with the largest reward that is still plausible,
        a_t = argmax_a  max_{theta in confidence set} <Phi[a], theta>
    Uses the same estimate and confidence set as IDS. The feedback maps M[a]
    enter only through the estimate, not through the choice of action.
    """

    def choose_action(self, env):
        ucb = self.compute_ucb(env)
        self.history.setdefault("ucb", []).append(ucb)
        best = np.flatnonzero(ucb >= ucb.max() - 1e-7)      # break ties at random
        return int(self.rng.choice(best))

    def compute_ucb(self, env):
        ucb = np.zeros(env.actions)
        for a in range(env.actions):
            width = self.max_over_confidence_set(env.W.T @ env.Phi[a], self.z_t, self.W_t,
                                                 self.beta_t_delta, self.G, self.h)
            ucb[a] = env.Phi[a] @ self.theta_t + width
        return ucb