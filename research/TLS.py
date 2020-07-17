import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import ldl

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
f = sympy.lambdify([n, p, sigma, d], f)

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


def loss(n, p, sigma, d):
    return f(n, p, sigma.flatten(), d)


def quadraticForm(A, X):
    return X.dot(A).dot(X)


def plane(n, d, X):
    return X.dot(n) + d


fig = plt.figure()
x, y = np.ogrid[-10:10:100j, -10:10:100j]
X = np.array([y, x])

sigma1 = np.array([[0.5, 0], [0, 0.5]])
p1 = np.array([5, 5])
Z1 = quadraticForm(np.linalg.inv(sigma1), X + p1)

sigma2 = np.array([[1, 0], [0, 2]])
p2 = np.array([-5, 5])
Z2 = quadraticForm(np.linalg.inv(sigma2), X + p2)

sigma3 = np.array([[2, 0], [0, 0.2]])
p3 = np.array([0, -5])
Z3 = quadraticForm(np.linalg.inv(sigma3), X + p3)

sigma4 = np.array([[0.1, 0], [0, 0.1]])
p4 = np.array([4, 0])
Z4 = quadraticForm(np.linalg.inv(sigma4), X + p4)


class Point:
    def __init__(self, P, sigma):
        self.P = P
        self.sigma = sigma


sigma1_inv = np.sqrt(np.linalg.inv(sigma1))
sigma2_inv = np.sqrt(np.linalg.inv(sigma2))
sigma3_inv = np.sqrt(np.linalg.inv(sigma3))
sigma4_inv = np.sqrt(np.linalg.inv(sigma4))

points = np.stack((p1, p2, p3, p4))
center = points.mean(axis=0)

M = points.T @ points

n = np.linalg.svd(M)[0][:, -1]
n /= np.linalg.norm(n)
d = n.dot(center)

E = plane(n, d, X)
L = 0

points = [Point(p1, sigma1), Point(p2, sigma2), Point(p3, sigma3), Point(p4, sigma4)]

for P in points:
    L += loss(n, P.P, P.sigma, d)

print("n:", n)
print("Loss:", L)

plt.contour(x.flatten(), y.flatten(), Z1, range(1, 20, 4))
plt.contour(x.flatten(), y.flatten(), Z2, range(1, 20, 4))
plt.contour(x.flatten(), y.flatten(), Z3, range(1, 20, 4))
plt.contour(x.flatten(), y.flatten(), Z4, range(1, 20, 4))
plt.contour(x.flatten(), y.flatten(), E, [0])

plt.show()
