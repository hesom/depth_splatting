import matplotlib.pyplot as plt
import numpy as np
import math


def line1(x):
    return 2 * x


def line2(x):
    return -2 * x + 2


def gauss(x):
    sigma = 0.4
    return np.exp(-x * x / (2.0 * sigma * sigma)) / (sigma * np.sqrt(2.0 * np.pi))


if __name__ == "__main__":

    x = np.linspace(0, 1)
    y1 = line1(x)
    y2 = line2(x)

    c1x = 0.2
    c2x = 0.8
    c1 = line1(c1x)
    c2 = line2(c2x)

    plt.plot(x, y1)
    plt.plot(x, y2)
    plt.plot(c1x, c1, "ro")
    plt.plot(c2x, c2, "ro")

    # hubic spline interpolation
    dist = abs(c1x - c2x)

    x = np.linspace(c1x, c2x)

    def p(x):
        t = (x - c1x) / dist
        term1 = (2 * t ** 3 - 3 * t ** 2 + 1) * c1
        term2 = (t ** 3 - 2 * t ** 2 + t) * 2 * dist
        term3 = (-2 * t ** 3 + 3 * t ** 2) * c2
        term4 = (t ** 3 - t ** 2) * -2 * dist
        return term1 + term2 + term3 + term4

    hermite = p(x)

    plt.plot(x, hermite)

    def f(x):
        # object space distance (normalized to point radius 1)
        dist1 = np.sqrt((c1x - x) ** 2 + (c1 - line1(x)) ** 2)
        dist2 = np.sqrt((c2x - x) ** 2 + (c2 - line2(x)) ** 2)

        w1 = gauss(dist1)
        w2 = gauss(dist2)

        res = w1 * line1(x) + w2 * line2(x)

        return res / (line1(x) + line2(x))

    x = np.linspace(0, 1)
    ewa = f(x)

    plt.plot(x, ewa)

    plt.show()
