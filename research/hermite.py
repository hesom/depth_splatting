# This import registers the 3D projection, but is otherwise unused.
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 unused import
import numpy as np
from mayavi import mlab
from tvtk.api import tvtk


def clamp(val, min_val, max_val):
    return min(max(min_val, val), max_val)


x = np.arange(-2, 4, 0.1)
y = np.arange(-2, 4, 0.1)
mx, my = np.meshgrid(x, y, indexing="ij")
mz1 = mx
mz2 = -mx + my

c1 = np.array([0, 1, 0])
c2 = np.array([1, 3, 2])

transparency = True

fig = mlab.figure()

surf1 = mlab.surf(mx, my, mz1, colormap="Blues")
surf2 = mlab.surf(mx, my, mz2, colormap="Oranges")
center1 = mlab.points3d(c1[0], c1[1], c1[2], mode="2dcross", scale_factor=0.25)
center2 = mlab.points3d(c2[0], c2[1], c2[2], mode="2dcross", scale_factor=0.25)

if transparency:
    surf1.actor.property.opacity = 0.5
    surf2.actor.property.opacity = 0.5
    fig.scene.renderer.use_depth_peeling = 1


normal1 = np.array([1, 0, -1])
normal2 = np.array([-1, 1, -1])
quiver = mlab.quiver3d(c1[0], c1[1], c1[2], normal1[0], normal1[1], normal1[2])
quiver2 = mlab.quiver3d(c2[0], c2[1], c2[2], normal2[0], normal2[1], normal2[2])

H = np.array([[1, 0, -3, 2], [0, 0, 3, -2], [0, 1, -2, 1], [0, 0, -1, 1]])

m1 = -normal1[:2] / normal1[2]
m2 = -normal2[:2] / normal2[2]

fx00 = m1[0] * (abs(c1[0] - c2[0]))
fx11 = m2[0] * (abs(c1[0] - c2[0]))
fx01 = 0.5 * abs(c1[0] - c2[0]) * (m1[0] + m2[0])
fx10 = 0.5 * abs(c1[0] - c2[0]) * (m1[0] + m2[0])

fy00 = m1[1] * abs(c1[1] - c2[1])
fy11 = m2[1] * abs(c1[1] - c2[1])
fy01 = 0.5 * abs(c1[1] - c2[1]) * (m1[1] + m2[1])
fy10 = 0.5 * abs(c1[1] - c2[1]) * (m1[1] + m2[1])

f00 = c1[2]
f11 = c2[2]
# taylor expand undefined points
f01 = 0.5 * (f00 + fy00 + f11 - fx11)
f10 = 0.5 * (f00 + fx00 + f11 - fy11)
f01 = clamp(f01, min(f00, f11), max(f00, f11))
f10 = clamp(f10, min(f00, f11), max(f00, f11))

fxy00 = 0
fxy11 = 0
fxy01 = 0
fxy10 = 0

F = np.array(
    [
        [f00, f01, fy00, fy01],
        [f10, f11, fy10, fy11],
        [fx00, fx01, fxy00, fxy01],
        [fx10, fx11, fxy10, fxy11],
    ]
)

A = H.transpose() @ F @ H


def hermite(x, y):
    xx = (x - c1[0]) / (c2[0] - c1[0])
    yy = (y - c1[1]) / (c2[1] - c1[1])
    X = np.array([1, xx, xx * xx, xx * xx * xx])
    Y = np.array([1, yy, yy * yy, yy * yy * yy])

    return np.dot(X, np.dot(A, Y))


x = np.linspace(c1[0], c2[0], 100)
y = np.linspace(c1[1], c2[1], 100)
X, Y = np.meshgrid(x, y, indexing="ij")

surface = hermite(X, Y)

surf3 = mlab.surf(X, Y, surface, colormap="Greens")

axes = mlab.axes(
    extent=[-4, 4, -4, 4, -4, 4],
    nb_labels=0,
    opacity=0.2,
    ranges=[-4, 4, -4, 4, -4, 4],
)
axes.axes.fly_mode = "none"

mlab.show()

