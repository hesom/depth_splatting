import numpy as np
import scipy.stats
import math
from math import lgamma
from numpy import matrix
from numpy import linalg
from numpy.linalg import slogdet
import scipy.special
from scipy.special import gammaln

mu = np.array([3, 3])
x = np.array([1, 1])
Sigma = np.array([[1, 0], [0, 1]])
p = 2
df = 1


def dmvt(x, mu, Sigma, df, log):
    """
    Multivariate t-student density. Returns the density
    of the function at points specified by x.

    input:
        x = parameter (n x d numpy array)
        mu = mean (d dimensional numpy array)
        Sigma = scale matrix (d x d numpy array)
        df = degrees of freedom
        log = log scale or not

    """
    p = Sigma.shape[0]  # Dimensionality
    dec = np.linalg.cholesky(Sigma)
    R_x_m = np.linalg.solve(dec, np.matrix.transpose(x) - mu)
    rss = np.power(R_x_m, 2).sum(axis=0)
    logretval = (
        lgamma(1.0 * (p + df) / 2)
        - (
            lgamma(1.0 * df / 2)
            + np.sum(np.log(dec.diagonal()))
            + p / 2 * np.log(math.pi * df)
        )
        - 0.5 * (df + p) * math.log1p((rss / df))
    )
    if log == False:
        return np.exp(logretval)
    else:
        return logretval

