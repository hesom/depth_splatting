import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import ldl


def quadraticForm(A, X):
    return X.dot(A).dot(X)


fig = plt.figure()
x, y = np.ogrid[-10:10:100j, -10:10:100j]
X = np.array([y, x])

sigma1 = np.array([[1, 0], [0, 1]])
p1 = np.array([5, 0])
Z1 = quadraticForm(np.linalg.inv(sigma1), X + p1)

sigma = np.array([[0.1, 0], [0, 0.1]])
sigma2 = np.array([[1, 0], [0, 1]])

sigma3 = np.linalg.inv(np.linalg.inv(sigma2) + np.linalg.inv(sigma))
print(sigma3)
Z2 = quadraticForm(np.linalg.inv(sigma3), X)

plt.contour(x.flatten(), y.flatten(), Z1, [1, 2, 3, 4])
plt.contour(x.flatten(), y.flatten(), Z2, [1, 2, 3, 4])
plt.show()
