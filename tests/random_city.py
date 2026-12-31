"""
random_city.py - a random street network for the tests, with residents and the amenities of seven needs.
"""
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
for folder in ('pipeline', 'analysis'):
    sys.path.insert(0, os.path.join(HERE, os.pardir, folder))

import connector_sites as cs    # noqa: E402  (needs the path above)

REACH = 1250.0                  # meters in 15 minutes at 5 km/h


def random_city(seed, nx=70, ny=70, step=100.0, missing=0.12, river=False):
    """A grid of streets with some streets left out. With river=True, only three bridges join the two halves.

    Returns the street graph, the walking distances to the nearest amenity of every need (needs x intersections), the
    residents, and the mask of the intersections inside the city. The rest is the buffer, where nobody is counted."""
    rng = np.random.default_rng(seed)
    x, y = np.meshgrid(np.arange(nx) * step, np.arange(ny) * step, indexing='ij')
    xy = np.c_[x.ravel(), y.ravel()] + rng.normal(0, 12, (nx * ny, 2))
    number = np.arange(nx * ny).reshape(nx, ny)
    u = np.r_[number[:-1, :].ravel(), number[:, :-1].ravel()]
    v = np.r_[number[1:, :].ravel(), number[:, 1:].ravel()]
    keep = rng.random(u.size) > missing
    if river:
        middle = nx // 2
        across = (u // ny == middle - 1) & (v // ny == middle)
        keep &= ~across | np.isin(v % ny, [ny // 5, ny // 2, 4 * ny // 5])
    u, v = u[keep], v[keep]
    g = cs.build_graph(xy[u], xy[v], np.hypot(*(xy[u] - xy[v]).T))
    X = g.coords
    n, size = len(X), X.max(0) - X.min(0)

    residents = np.zeros(n)
    for _ in range(rng.integers(3, 7)):             # a few dense areas
        center, width = X.min(0) + rng.random(2) * size, rng.uniform(600, 2500)
        residents += rng.uniform(50, 300) * np.exp(-((X - center) ** 2).sum(1) / (2 * width ** 2))
    residents *= rng.random(n) < 0.8
    inside = ((X >= X.min(0) + 0.12 * size) & (X <= X.max(0) - 0.12 * size)).all(1)
    residents *= inside

    sources, tree = [], cKDTree(X)                  # the amenities lie around some centers, and one need is rare
    centers = X.min(0) + rng.random((rng.integers(3, 8), 2)) * size
    for count in (40, 35, 30, 80, 25, 6, 30):
        count = max(2, int(count * nx * ny / 4000))
        places = centers[rng.integers(0, len(centers), count)] + rng.normal(0, rng.uniform(300, 1500), (count, 2))
        sources.append(np.unique(tree.query(places)[1]))
    return g, cs.class_distances(g, sources), residents, inside
