"""
test_placement.py - checks connector_sites.py on random street networks. Every result is compared with a slow
calculation that is easy to understand.

    python tests/test_placement.py        (or: pytest tests)
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from random_city import REACH, cs, random_city

CITIES = [dict(seed=1), dict(seed=2, river=True), dict(seed=3, nx=140, ny=30), dict(seed=4, nx=90, ny=60, river=True),
          dict(seed=5, nx=60, ny=60), dict(seed=6, nx=120, ny=40, river=True)]
LARGE_CITIES = [dict(seed=11, nx=150, ny=150), dict(seed=12, nx=150, ny=150, river=True),
                dict(seed=13, nx=260, ny=60, river=True)]


def largest_area(A, occupied, w):
    """Residents of the largest connected area, computed from scratch."""
    A = A.tocoo()
    keep = occupied[A.row] & occupied[A.col]
    n = A.shape[0]
    _, label = connected_components(coo_matrix((np.ones(keep.sum()), (A.row[keep], A.col[keep])), shape=(n, n)),
                                    directed=False)
    return np.bincount(label[occupied], weights=w[occupied]).max() if occupied.any() else 0.0


def model_of(city):
    """A random city with its candidate sites."""
    g, distance, w, inside = random_city(**city)
    model = cs.ConnectorModel(g, distance, w, REACH, 'bottleneck', active=inside)
    model.build_candidates(500.0, verbose=False)
    return model


def test_t95():
    """The exact t95 is the first walking time at which the largest area holds 95% of the residents."""
    for city in CITIES[:2]:
        g, distance, w, inside = random_city(**city)
        walk = np.where(inside, distance.max(0) / REACH * 15, np.inf)
        t = cs.exact_t_target(g.A, walk, w, 0.95)
        assert largest_area(g.A, walk <= t, w) >= 0.95 * w.sum() > largest_area(g.A, walk < t, w)


def test_effect_of_a_site():
    """The effect of a candidate site, computed from its neighborhood, equals the effect on the whole city."""
    for city in CITIES[:2]:
        model = model_of(city)
        g, distance, w, inside = random_city(**city)
        before = largest_area(g.A, model.occ, w)
        checked = 0
        for ci in range(0, model.cand.size, 5):
            r = model.evaluate(ci)
            if r is None:
                continue
            other = cs.ConnectorModel(g, distance, w, REACH, 'bottleneck', active=inside)
            other.add_site(r['node'], r['classes'])
            assert np.isclose(r['lcc_gain'], max(0.0, largest_area(g.A, other.occ, w) - before))
            assert np.isclose(r['cov_gain'], w[other.occ].sum() - w[model.occ].sum())
            checked += 1
        assert checked > 10


def test_fast_update_gives_the_same_sites():
    """12 runs: the fast update chooses the same sites as a full evaluation of every candidate after every
    addition."""
    for city in CITIES:
        for rule in ('connector', 'coverage'):
            sites = []
            for fast in (True, False):
                steps = cs.run_greedy(model_of(city), rule, target=0.95, max_services=1600, verbose=False, lazy=fast,
                                      verify_every=0)
                sites.append([s['node'] for s in steps[1:]][:400])
            assert sites[0] == sites[1], (city, rule)


class Checked(cs._LazyEvaluations):
    """Compares every stored evaluation with a full one after every addition."""
    comparisons = different = 0

    def update(self, node):
        super().update(node)
        for ci, stored in enumerate(self.cache):
            full = self.m.evaluate(ci)
            self.comparisons += 1
            if (full is None) != (stored is None) or full is not None and any(
                    full[k] != stored[k] for k in ('cov_gain', 'new_cluster', 'reconnected', 'n_services')):
                self.different += 1


def test_fast_update_at_every_step():
    """Six runs in larger networks: all stored evaluations are right after every addition (about 113,000
    comparisons)."""
    total = 0
    for city in LARGE_CITIES:
        for rule in ('connector', 'coverage'):
            model, steps = model_of(city), 0
            stored = Checked(model, verify_every=0)
            while model.lcc_frac < 0.95 and steps < 250:
                sites = stored.results()
                if not sites:
                    break
                best = max(sites, key=cs._key(rule))
                model.add_site(best['node'], best['classes'])
                stored.update(best['node'])
                steps += 1
            assert stored.different == 0, (city, rule)
            total += stored.comparisons
    print(f'  {total:,} comparisons', flush=True)


def test_sites_without_new_residents():
    """Two neighborhoods with all needs, and 3 km of streets between them where nobody lives. The rule of the paper
    finds no site, because everybody has access already. With bridges=True, one site joins the two areas."""
    nx, ny, step = 50, 10, 100.0
    x, y = np.meshgrid(np.arange(nx) * step, np.arange(ny) * step, indexing='ij')
    xy, number = np.c_[x.ravel(), y.ravel()], np.arange(nx * ny).reshape(nx, ny)
    u = np.r_[number[:-1, :].ravel(), number[:, :-1].ravel()]
    v = np.r_[number[1:, :].ravel(), number[:, 1:].ravel()]
    g = cs.build_graph(xy[u], xy[v], np.hypot(*(xy[u] - xy[v]).T))
    X = g.coords
    w = np.where((X[:, 0] < 10 * step) | (X[:, 0] >= 40 * step), 1.0, 0.0)
    two_places = [int(np.argmin(np.hypot(X[:, 0] - a, X[:, 1] - 500))) for a in (500, 4500)]
    distance = cs.class_distances(g, [np.array(two_places)] * 7)
    for bridges, sites, share in ((False, 0, 0.5), (True, 1, 1.0)):
        model = cs.ConnectorModel(g, distance.copy(), w, REACH, 'bottleneck', active=np.ones(len(X), bool))
        model.build_candidates(500.0, verbose=False)
        steps = cs.run_greedy(model, 'connector', target=0.95, max_services=2000, verbose=False, bridges=bridges)
        assert model.cov_frac == 1 and len(steps) - 1 == sites, (bridges, len(steps) - 1)
        assert np.isclose(model.lcc_frac, share), (bridges, model.lcc_frac)


if __name__ == '__main__':
    for name, test in list(globals().items()):
        if name.startswith('test_'):
            print(name, flush=True)
            test()
    print('all tests passed')
