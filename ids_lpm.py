import typing
import numpy as np
import math


class policy:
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
    
    
    def __init__(self, d):
        self.d = d
        self.A = None
        self.b = None
        self.name = "Rd"
        
    def __init__(self, d, A, b, name="equality"):
        assert(name in ['equality', 'inequality'])
        self.d = d
        self.A = np.atleast_2d(np.asarray(A, float))
        self.b = np.atleast_1d(np.asarray(b, float))
        self.name = name
        
        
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
        
        self.Phi = np.asarray(Phi, dtype=np.float64)
        self.M = np.asarray(M, dtype=np.float64)
        
        self.Phi = self.Phi / np.linalg.norm(self.Phi, 2, axis=1).max()
                    
        self.rho = rho


        # Derived from Theta??
        self.W = ...

        
        self.r, self.d = self.W.shape
        self.m = self.M.shape[1]
        
        self.theta0 = self.Theta.theta0()
        self._theta_opt = self.Theta.opt() # sample from Theta         
        self._reward_opt = self.Theta.reward_opt()
        
        self._observations = []
        self._rewards = []
        self._regret = []
        self._actions = []
        

    def observe(self, a):
        # observation
        y = self.M[a] @ self._theta_opt + self.rng.normal(0.0, self.rho, size=self.m)  
        reward = self.Phi[a] @ self._theta_opt
        regret = self._reward_opt - reward
        
        self._observations.append(y)
        self._rewards.append(reward)
        self._regret.append(regret)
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
        self._observations, self._regret, self._actions = [], [], []
        if seed is not None:
            self._rng = np.random.default_rng(seed)
    
    

   
class Learner:
    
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

 
    def ids_distribution(self, actions, gap_estimates, info_gain) -> policy:
        # approximation where we choose pair of two actions
        for a in range(actions):
            for b in range(a + 1, actions):
                ...
         
    def compute_gap_estimates(self, env, theta_t, V_t, beta):
    
    