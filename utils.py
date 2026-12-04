import numpy as np

TOL = 1e-9


def logdet(W):
    sign, logabsdet = np.linalg.slogdet(W)
    if sign <= 0:
        raise ValueError("Matrix is not positive definite!")
    return logabsdet
