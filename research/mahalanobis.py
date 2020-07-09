import numpy as np
import matplotlib.pyplot as plt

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

init_printing()

i = Idx("i")

nx = Symbol("n_x")
ny = Symbol("n_y")
px = Symbol("p_x")
py = Symbol("p_y")

n = Matrix([nx, ny])
p = Matrix([px, py])

d = Symbol("d")

s11 = Symbol("s_11")
s22 = Symbol("s_22")
s12 = Symbol("s_12")

sigma = Matrix([[s11, s12], [s12, s22]])

f = (n.dot(p) - d) ** 2 / (n.T * sigma * n)[0]

x = Matrix([n, d])

D = diff(f, x)
H = hessian(f, x)

grad = sympy.lambdify([n, p, sigma, d], D)  # same arguments
Hess = sympy.lambdify([n, p, sigma, d], H)  # takes 1x2, 1x2, 1x4, 1x1 arrays

# just for convenience
def gradient(n, p, sigma, d):
    G = np.zeros(4)
    G[:3] = grad(n, p, sigma.flatten(), d).flatten()
    G[3] = np.linalg.norm(n) - 1
    return G


def lagrangeMatrix(n, p, sigma, d):
    H = Hess(n, p, sigma.flatten(), d)
    M = np.zeros((4, 4))
    M[:3, :3] = H
    M[3, :2] = n
    M[:2, 3] = n

    return M


def quadraticForm(A, X):
    return X.dot(A).dot(X)


fig = plt.figure()

sigma1 = np.array([[1, 0], [0, 1]])
n = np.array([1, 0])
p = np.array([0, 5])
d = 5

D = gradient(n, p, sigma1, d)
M = lagrangeMatrix(n, p, sigma1, d)

dx = np.linalg.solve(M, D)
print(dx)

x, y = np.ogrid[-10:10:100j, -10:10:100j]

X = np.array([x, y])
Z = quadraticForm(sigma1, X)

plt.contour(x.flatten(), y.flatten(), Z, [1, 2, 3])

plt.show()
