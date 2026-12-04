import numpy as np

from utils import TOL


class Environment:
    """
    Linear Partial Monitoring game with
    G= (A, (phi_a), (M_a), Theta)
    """
    
    def __init__(self, actions, Phi, M, Theta, rho=1.0, B=1.0, theta_star=None, seed=42):
        
        """
        actions: Action set A           natural > 0
        Theta: parameter set            
        Phi: feature maps Phi[a]        dim (d)
        M: feedback maps M[a]           dim (m, d)
        W: basis                        dim (d, r)
        theta_opt: optimal theta        dim (d)
        theta_star: true parameter      (default: sampled from Theta)
        """
        self.rng = np.random.default_rng(seed)

        self.actions = actions
        self.Theta = Theta
        self.W = Theta.W
        self.d, self.r = self.W.shape              # W is (d, r)
        
        
        self.Phi = np.asarray(Phi, dtype=np.float64)
        self.M = np.asarray(M, dtype=np.float64)
        if self.M.ndim == 2:
            self.M = self.M[:, None, :]
        
        assert self.Phi.shape == (self.actions, self.d)
        assert self.M.shape[0] == self.actions and self.M.shape[2] == self.d
        
        
        self.Phi = self.Phi / max(np.linalg.norm(self.Phi, 2, axis=1).max(), TOL)
                    
        self.rho = rho
        self.B = B
        
        self.m = self.M.shape[1]
        
        self.theta0 = self.Theta.theta0()
        if theta_star is None:
            theta_star = self.Theta.sample(self.rng, self.theta0, B)   # sample from Theta
        self._theta_opt = np.asarray(theta_star, np.float64)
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
            self.rng = np.random.default_rng(seed)