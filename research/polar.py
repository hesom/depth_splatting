import numpy as np
from mpl_toolkits import mplot3d
import matplotlib.pyplot as plt
from scipy.linalg import ldl
import mayavi.mlab as mlab
import math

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

alpha = Symbol("alpha")
px = Symbol("p_x")
py = Symbol("p_y")

n = Matrix([sympy.cos(alpha), sympy.sin(alpha)])
p = Matrix([px, py])

d = Symbol("d")

s11 = Symbol("s_11")
s22 = Symbol("s_22")
s12 = Symbol("s_12")

sigma = Matrix([[s11, s12], [s12, s22]])

f = (n.dot(p) - d) ** 2 / (n.T * sigma * n)[0]

x = Matrix([alpha, d])

D = diff(f, x)
H = hessian(f, x)

grad = sympy.lambdify([alpha, p, sigma, d], D)  # same arguments
# takes 1x1, 1x2, 1x4, 1x1 arrays
Hess = sympy.lambdify([alpha, p, sigma, d], H)
f = sympy.lambdify([alpha, p, sigma, d], f)

# just for convenience


def gradient(alpha, p, sigma, d):
    G = grad(alpha, p, sigma.flatten(), d).flatten()
    return G.squeeze()


def lagrangeMatrix(alpha, p, sigma, d):
    M = Hess(alpha, p, sigma.flatten(), d)
    return M.squeeze()


def loss(alpha, p, sigma, d):
    return f(alpha, p, sigma.flatten(), d).squeeze()


def quadraticForm(A, X):
    return X.dot(A).dot(X)


def plane(n, d, X):
    return X.dot(n) + d


def globalizedNewtonStep(H, G):
    alpha1 = 1e-4
    alpha2 = 0.9
    p = 4
    z = np.linalg.solve(H, G)

    criterion = np.dot(G, z)
    if criterion >= min(alpha1, alpha2 * np.linalg.norm(z) ** p) * np.dot(z, z):
        return z
    else:
        return G


# https://arxiv.org/pdf/1707.08028.pdf
def pt_inverse(H):
    m = 1e-3
    l, Q = np.linalg.eig(H)
    L = np.abs(np.diag(l))
    L[L < m] = m
    return Q @ np.linalg.inv(L) @ Q.T


def printDefiniteness(H):
    eigs = np.linalg.eig(H)[0]
    positiveDef = np.all(eigs > 0)
    negativeDef = np.all(eigs < 0)

    if positiveDef:
        print("positive definite")
    elif negativeDef:
        print("negative definite")
    else:
        print("indefinite")


def printExtremumType(H):
    eigs = np.linalg.eig(H)[0]
    positiveDef = np.all(eigs > 0)
    negativeDef = np.all(eigs < 0)

    if positiveDef:
        print("local minimum")
    elif negativeDef:
        print("local maximum")
    else:
        print("saddle point")


fig = plt.figure()
x, y = np.ogrid[-10:10:100j, -10:10:100j]
X = np.array([y, x])

sigma1 = np.array([[0.5, 0.1], [0.1, 0.5]])
p1 = np.array([-5, -5])
Z1 = quadraticForm(np.linalg.inv(sigma1), X + p1)

sigma2 = np.array([[1, 0.5], [0.5, 2]])
p2 = np.array([-5, 5])
Z2 = quadraticForm(np.linalg.inv(sigma2), X + p2)

sigma3 = np.array([[0.5, 0.2], [0.2, 0.2]])
p3 = np.array([5, 5])
Z3 = quadraticForm(np.linalg.inv(sigma3), X + p3)

sigma4 = np.array([[0.1, 0.1], [0.1, 1]])
p4 = np.array([5, -5])
Z4 = quadraticForm(np.linalg.inv(sigma4), X + p4)


class Point:
    def __init__(self, P, sigma):
        self.P = P
        self.sigma = sigma


points = [Point(p1, sigma1), Point(p2, sigma2), Point(p3, sigma3), Point(p4, sigma4)]


def lloss(alpha, d):
    L = 0
    for P in points:
        L += loss(alpha, P.P, P.sigma, d)
    return L


alpha = 0
d = 0

naive_center = (p1 + p2 + p3 + p4) / 3

bestfit = None
bestloss = np.infty
beta = 0.9
gamma = 10e-4

extrema = []

# for n in [np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([-1.0, 0.0]), np.array([0.0, -1.0])]:
for iteration in range(10):
    alpha = np.pi * np.random.rand(1)
    for i in range(20):
        H = np.zeros((2, 2))
        G = np.zeros(2)
        for P in points:
            H += lagrangeMatrix(alpha, P.P, P.sigma, d)
            G -= gradient(alpha, P.P, P.sigma, d)
        dn = globalizedNewtonStep(H, G)
        tau = 1
        while lloss(alpha + tau * dn[0], d + tau * dn[1]) > lloss(
            alpha, d
        ) + gamma * tau * np.dot(G, dn):
            tau = tau * beta
        # dn = np.linalg.inv(H) @ G
        # tau = 1
        alpha += tau * dn[0]
        d += tau * dn[1]
    L = lloss(alpha, d)
    if L < bestloss:
        bestfit = (alpha, d)
        bestloss = L
    print(alpha)
    print(L)
    extrema.append((alpha, d, L))
    printDefiniteness(H)

alpha, d = bestfit
n = np.array([np.cos(alpha), np.sin(alpha)]).squeeze()
E = plane(n, d, X)
L = 0
for P in points:
    L += loss(alpha, P.P, P.sigma, d)

print("n:", n)
print("alpha:", alpha)
print("||n||:", np.linalg.norm(n))
print("||grad||:", np.linalg.norm(G))
print("Loss:", L)

sigma1_inv = np.linalg.inv(sigma1)
sigma2_inv = np.linalg.inv(sigma2)
sigma3_inv = np.linalg.inv(sigma3)
sigma4_inv = np.linalg.inv(sigma4)
A = sigma1_inv + sigma2_inv + sigma3_inv + sigma4_inv
a = np.linalg.inv(A) @ (
    sigma1_inv @ p1 + sigma2_inv @ p2 + sigma3_inv @ p3 + sigma4_inv @ p4
)

plt.contour(x.flatten(), y.flatten(), Z1, range(1, 20, 4))
plt.contour(x.flatten(), y.flatten(), Z2, range(1, 20, 4))
plt.contour(x.flatten(), y.flatten(), Z3, range(1, 20, 4))
plt.contour(x.flatten(), y.flatten(), Z4, range(1, 20, 4))
plt.contour(x.flatten(), y.flatten(), E, [0])
plt.plot(-naive_center[0], -naive_center[1], "o", label="center")
plt.plot(-a[0], -a[1], "o", label="mahalanobis center")
plt.legend()
plt.show()

# polar coordinates in x and cartesian (real) coordinates in y
xx, yy = np.ogrid[0 : 2 * np.pi : 200j, -10:10:200j]

L = np.zeros((200, 200))
for P in points:
    L += loss(xx, P.P, P.sigma, yy.squeeze())
m = np.unravel_index(np.argmin(L), L.shape)
mm = np.min(L)
idx = (xx[m[0]], yy[:, m[1]])
print("Min:", mm)
print("Min at:", idx)
print("Max: ", np.max(L))

s = mlab.surf(xx.flatten(), yy.flatten() / 10, L / 500)
mlab.axes(xlabel="alpha", ylabel="d", zlabel="loss")
for alpha, d, ll in extrema:
    alpha = math.fmod(2 * np.pi + math.fmod(alpha, 2 * np.pi), 2 * np.pi)
    mlab.points3d(alpha, d / 10, ll / 500, mode="2dcross", scale_factor=0.25)

mlab.savefig('Energy.png')
mlab.show()
