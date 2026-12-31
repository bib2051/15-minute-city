"""
test_fast_routines.py - the C routines against the slow Python versions, and a check of the simulated city.

    python tests/test_fast_routines.py        (or: pytest tests)
"""
import os
import tempfile

import numpy as np
import pandas as pd

from random_city import REACH, random_city
import fast_routines as fr
import simulated_city as sc

os.chdir(tempfile.mkdtemp())             # the compiled files go to a temporary folder


def test_sweep():
    """Largest area, coverage, chi and islands from the C code and from Python."""
    for seed in (1, 2, 3):
        g, distance, w, inside = random_city(seed, 50, 50, river=seed == 2)
        walk = np.where(inside, distance.max(0) / REACH * 15, np.inf)
        sweep = fr.Sweep(g.A, w)
        taus, coverages = np.arange(0, 90, 1.5), (0.1, 0.35, 0.5, 0.9)
        order = np.flatnonzero(np.isfinite(walk))
        order = order[np.argsort(walk[order], kind='stable')]
        for fast, slow in zip(sweep(walk, taus, coverages), sweep._slow(walk, order, taus, np.array(coverages))):
            assert np.allclose(fast, slow, equal_nan=True, rtol=1e-9)


def test_nearest_amenities():
    """The sum of the walking distances to the k nearest amenities."""
    if fr.routines() is None:
        print('  no C compiler, nothing to compare')
        return
    rng = np.random.default_rng(4)
    g = random_city(4, 25, 25)[0]
    n = g.A.shape[0]
    amenity = np.sort(rng.integers(0, 60, 90))                # 90 entry points of 60 amenities
    entry = rng.integers(0, n, len(amenity))
    fast = fr.knn_sum(g.A, entry, amenity, 7)
    library, fr._LIB['fast_routines'] = fr._LIB['fast_routines'], None
    slow = fr.knn_sum(g.A, entry, amenity, 7)
    fr._LIB['fast_routines'] = library
    assert np.allclose(fast[0], slow[0]) and (fast[1] == slow[1]).all()


def test_simulated_city():
    """More amenities give shorter walks, and the largest area is never larger than the coverage."""
    if fr.compile_c('simulated_city') is None:
        print('  no C compiler, nothing to test')
        return
    few, many = (pd.DataFrame(sc.simulate(dict(side=50, needs=7, per_km2=q, reps=range(20)))['rows'])
                 for q in (0.3, 2.0))
    for runs in (few, many):
        assert len(runs) == 20 and (runs.P15 <= runs.C15 + 1e-12).all()
    assert many.C15.median() > few.C15.median() and many.median_walk.median() < few.median_walk.median()


if __name__ == '__main__':
    for name, test in list(globals().items()):
        if name.startswith('test_'):
            print(name, flush=True)
            test()
    print('all tests passed')
