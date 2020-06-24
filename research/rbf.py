# This import registers the 3D projection, but is otherwise unused.
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 unused import
import numpy as np
from mayavi import mlab
from tvtk.api import tvtk


def clamp(val, min_val, max_val):
    return min(max(min_val, val), max_val)


def psi(r):
    epsilon = 1

    if r.shape:
        out = np.zeros_like(r)
        np.exp(-1 / (1 - (epsilon * r) ** 2), out=out, where=(r < 1 / epsilon))
        return out
    else:
        if r >= 1 / epsilon:
            return 0
        return np.exp(-1 / (1 - (epsilon * r) ** 2))


x = np.linspace(-2, 4, 200)
y = np.linspace(-2, 4, 200)
mx, my = np.meshgrid(x, y, indexing="ij")
mz1 = mx
mz2 = -mx + my
mz3 = -0.9 * mx
mz4 = 1.5 * mx

c1 = np.array([1, 1, 1])
c2 = np.array([1, 3, 2])
c3 = np.array([1, 2, -0.9])
c4 = np.array([1, 0, 1.5])

transparency = True

fig = mlab.figure()

surf1 = mlab.surf(mx, my, mz1, colormap="Blues")
surf2 = mlab.surf(mx, my, mz2, colormap="Oranges")
surf3 = mlab.surf(mx, my, mz3, colormap="Greens")
surf4 = mlab.surf(mx, my, mz4, colormap="Reds")
center1 = mlab.points3d(c1[0], c1[1], c1[2], mode="2dcross", scale_factor=0.25)
center2 = mlab.points3d(c2[0], c2[1], c2[2], mode="2dcross", scale_factor=0.25)
center3 = mlab.points3d(c3[0], c3[1], c3[2], mode="2dcross", scale_factor=0.25)
center4 = mlab.points3d(c4[0], c4[1], c4[2], mode="2dcross", scale_factor=0.25)

if transparency:
    surf1.actor.property.opacity = 0.5
    surf2.actor.property.opacity = 0.5
    surf3.actor.property.opacity = 0.5
    surf4.actor.property.opacity = 0.5
    fig.scene.renderer.use_depth_peeling = 1

psi00 = np.exp(-1)
psi11 = np.exp(-1)
psi22 = np.exp(-1)
psi33 = np.exp(-1)

center0 = np.array([c1[0], c1[1]])
center1 = np.array([c2[0], c2[1]])
center2 = np.array([c3[0], c3[1]])
center3 = np.array([c4[0], c4[1]])

psi01 = psi(np.linalg.norm(center0 - center1))
psi02 = psi(np.linalg.norm(center0 - center2))
psi03 = psi(np.linalg.norm(center0 - center3))

psi10 = psi01
psi20 = psi02
psi30 = psi03

psi12 = psi(np.linalg.norm(center1 - center2))
psi13 = psi(np.linalg.norm(center1 - center3))

psi21 = psi12
psi31 = psi13

psi23 = psi(np.linalg.norm(center2 - center3))

psi32 = psi23

M = np.array(
    [
        [psi00, psi10, psi20, psi30],
        [psi01, psi11, psi21, psi31],
        [psi02, psi12, psi22, psi32],
        [psi03, psi13, psi23, psi33],
    ]
)

f = np.array([c1[2], c2[2], c3[2], c4[2]])
M_inv = np.linalg.inv(M)

w = M_inv @ f


def rbf(x, y):
    xx = np.array([x, y])
    psi0 = psi(np.linalg.norm(xx - center0[..., np.newaxis, np.newaxis], axis=0))
    psi1 = psi(np.linalg.norm(xx - center1[..., np.newaxis, np.newaxis], axis=0))
    psi2 = psi(np.linalg.norm(xx - center2[..., np.newaxis, np.newaxis], axis=0))
    psi3 = psi(np.linalg.norm(xx - center3[..., np.newaxis, np.newaxis], axis=0))

    s = np.array([psi0, psi1, psi2, psi3])
    return np.dot(s.transpose((1, 2, 0)), w)


surface = rbf(mx, my)

surf5 = mlab.surf(mx, my, surface)

axes = mlab.axes(
    extent=[-4, 4, -4, 4, -4, 4],
    nb_labels=0,
    opacity=0.2,
    ranges=[-4, 4, -4, 4, -4, 4],
)
axes.axes.fly_mode = "none"

mlab.show()

