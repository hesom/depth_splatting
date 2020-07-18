import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import ldl
import scipy.linalg as linalg

from sympy import (
    Symbol,
    Matrix,
    symbols,
    MatrixSymbol,
    hessian,
    diff,
    init_printing,
    Idx,
    Sum,
)

import sympy


def zca_whitening_matrix(sigma):
    """
    Function to compute ZCA whitening matrix (aka Mahalanobis whitening).
    INPUT:  X: [M x N] matrix.
        Rows: Variables
        Columns: Observations
    OUTPUT: ZCAMatrix: [M x M] matrix
    """
    # Covariance matrix [column-wise variables]: Sigma = (X-mu)' * (X-mu) / N
    # Singular Value Decomposition. X = U * np.diag(S) * V
    U, S, V = np.linalg.svd(sigma)
    # U: [M x M] eigenvectors of sigma.
    # S: [M x 1] eigenvalues of sigma.
    # V: [M x M] transpose of U
    # Whitening constant: prevents division by zero
    epsilon = 1e-5
    # ZCA Whitening matrix: U * Lambda * U'
    ZCAMatrix = np.dot(
        U, np.dot(np.diag(1.0/np.sqrt(S + epsilon)), U.T))  # [M x M]
    return ZCAMatrix


def MLPCA(A, omega):
    U, S, V = np.linalg.svd(A, full_matrices=False)
    U = U[:, :1]
    S = S[:1]
    V = V[:1, :].T

    orig_shape = A.shape

    K = np.array([
        [1, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0],
        [0, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 0],
        [0, 0, 1, 0, 0, 0],
        [0, 0, 0, 0, 0, 1]
    ])

    for i in range(10):
        A = A.T
        Avec = A.reshape(-1)

        Einv = K @ linalg.inv(omega) @ K.T

        VV = np.kron(np.eye(2), V)
        Ahat_vec = VV @ linalg.inv((VV.T @ Einv @ VV)) @ VV.T @ Einv @ Avec
        Ahat = Ahat_vec.reshape(A.shape)

        S1 = (Avec - Ahat_vec).T @ Einv @ (Avec - Ahat_vec)

        U, S, V = linalg.svd(Ahat, full_matrices=False)
        U = U[:, :1]
        S = S[:1]
        V = V[:1, :].T

        A = A.T
        Avec = A.reshape(-1)
        omega_inv = K.T @ Einv @ K

        VV = linalg.kron(np.eye(3), V)
        Ahat_vec = VV @ linalg.inv(VV.T @ omega_inv @
                                   VV) @ VV.T @ omega_inv @ Avec

        S2 = (Avec - Ahat_vec).T @ omega_inv @ (Avec - Ahat_vec)

        A_hat = Ahat_vec.reshape(A.shape)
        U, S, V = linalg.svd(A_hat, full_matrices=False)
        U = U[:, :1]
        S = S[:1]
        V = V[:1, :].T

        L = (S1 - S2)/S2
        print(L)

    U, S, Vt = linalg.svd(A_hat)
    return U, S, Vt


init_printing()

i = Idx("i")

nx = Symbol("n_x")
ny = Symbol("n_y")
px = Symbol("p_x")
py = Symbol("p_y")

n = Matrix([nx, ny])
p = Matrix([px, py])

d = Symbol("d")

qx = Symbol("q_x")
qy = Symbol("q_y")
q = Matrix([qx, qy])

s11 = Symbol("s_11")
s22 = Symbol("s_22")
s12 = Symbol("s_12")

sigma = Matrix([[s11, s12], [s12, s22]])

f = (n.dot(p - q)) ** 2 / (n.T * sigma * n)[0]

x = Matrix([n])

D = diff(f, x)
H = hessian(f, x)

grad = sympy.lambdify([n, p, sigma, q], D)  # same arguments
Hess = sympy.lambdify([n, p, sigma, q], H)  # takes 1x2, 1x2, 1x4, 1x1 arrays
f = sympy.lambdify([n, p, sigma, q], f)

# just for convenience


def gradient(n, p, sigma, q):
    G = np.zeros(3)
    G[:2] = grad(n, p, sigma.flatten(), q).flatten()
    G[2] = np.linalg.norm(n) - 1
    return G


def lagrangeMatrix(n, p, sigma, q):
    H = Hess(n, p, sigma.flatten(), q)
    M = np.zeros((3, 3))
    M[:2, :2] = H
    M[2, :2] = n
    M[:2, 2] = n

    return M


def loss(n, p, sigma, q):
    return f(n, p, sigma.flatten(), q)


def quadraticForm(A, X):
    return X.dot(A).dot(X)


def plane(n, d, X):
    return X.dot(n) + d


fig = plt.figure()
x, y = np.ogrid[-10:10:100j, -10:10:100j]
X = np.array([y, x])

sigma1 = np.array([[0.5, .1], [.1, 0.5]])
p1 = np.array([5, -5])
Z1 = quadraticForm(np.linalg.inv(sigma1), X + p1)

sigma2 = np.array([[1, 0.5], [0.5, 2]])
p2 = np.array([-2.5, 0.5])
Z2 = quadraticForm(np.linalg.inv(sigma2), X + p2)

sigma3 = np.array([[2, 0], [0, 0.2]])
p3 = np.array([2.5, 5])
Z3 = quadraticForm(np.linalg.inv(sigma3), X + p3)


class Point:
    def __init__(self, P, sigma):
        self.P = P
        self.sigma = sigma


sigma1_inv = np.linalg.inv(sigma1)
sigma2_inv = np.linalg.inv(sigma2)
sigma3_inv = np.linalg.inv(sigma3)

A = sigma1_inv + sigma2_inv + sigma3_inv
a = np.linalg.inv(A) @ (sigma1_inv @ p1 + sigma2_inv @
                        p2 + sigma3_inv @ p3)
c = quadraticForm(sigma1_inv, a) + quadraticForm(sigma2_inv, a) + quadraticForm(
    sigma3_inv, a) + quadraticForm(sigma3_inv, a)
Z_fuse = quadraticForm(A, X + a) + c

naive_center = (p1 + p2 + p3) / 3

print(quadraticForm(sigma1_inv, naive_center) + quadraticForm(sigma2_inv, naive_center) + quadraticForm(
    sigma3_inv, naive_center) + quadraticForm(sigma3_inv, naive_center))

x1 = p1 + a
x2 = p2 + a
x3 = p3 + a

ZCA1 = zca_whitening_matrix(sigma1)
ZCA2 = zca_whitening_matrix(sigma2)
ZCA3 = zca_whitening_matrix(sigma3)

# x1 = ZCA1 @ x1
# x2 = ZCA2 @ x2
# x3 = ZCA3 @ x3
# x4 = ZCA4 @ x4

# x1 = sigma1_inv @ x1
# x2 = sigma2_inv @ x2
# x3 = sigma3_inv @ x3
# x4 = sigma4_inv @ x4

ZCA = zca_whitening_matrix(A)
x1 = ZCA @ x1
x2 = ZCA @ x2
x3 = ZCA @ x3

# points = np.stack((x1, x2, x3))

# omega = linalg.block_diag(sigma1, sigma2, sigma3)

# U, S, Vt = MLPCA(points.T, omega)

# n = U[:, -1]
# n /= np.linalg.norm(n)
# d = n.dot(a)

points = [Point(p1, sigma1), Point(p2, sigma2),
          Point(p3, sigma3)]

n = np.array([1.0, 1.0])
n /= np.linalg.norm(n)

bestfit = None
bestloss = np.infty

for init in range(100):
    n = np.random.rand(2)
    n /= np.linalg.norm(n)
    for i in range(10):
        H = np.zeros((3, 3))
        G = np.zeros(3)
        for P in points:
            H += lagrangeMatrix(n, P.P, P.sigma, naive_center)
            G -= gradient(n, P.P, P.sigma, naive_center)
        dn = np.linalg.solve(H, G)
        n += dn[:2]

    L = 0
    for P in points:
        L += loss(n, P.P, P.sigma, naive_center)
    if L < bestloss:
        bestfit = n
        bestloss = L
    print(n)

n = bestfit
d = n.dot(naive_center)
E = plane(n, d, X)
L = 0

points = [Point(p1, sigma1), Point(p2, sigma2),
          Point(p3, sigma3)]

for P in points:
    L += loss(n, P.P, P.sigma, naive_center)

print("n:", n)
print("Loss:", L)

plt.contour(x.flatten(), y.flatten(), Z1, range(1, 20, 4))
plt.contour(x.flatten(), y.flatten(), Z2, range(1, 20, 4))
plt.contour(x.flatten(), y.flatten(), Z3, range(1, 20, 4))
plt.plot(-naive_center[0], -naive_center[1], 'o', label="Naive center")
plt.plot(-a[0], -a[1], 'o', label="Mahalanobis center")
plt.contour(x.flatten(), y.flatten(), E, [0])

plt.contour(x.flatten(), y.flatten(), Z_fuse)
plt.legend()

plt.show()
