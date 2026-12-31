"""
more_null_models.py - two more ways to move the amenities of a city at random.

relocate_pop    every amenity moves to the intersection of a random resident
local1000       every amenity moves to a random place within 1 km

    python extras/more_null_models.py --workers 10      # some hours for all cities

null_models.py in the folder analysis adds the results to its table when they are there.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from extras_common import EXTRAS, extras_path      # first, because it sets the path
from common import PROCESSED, city_table, run_parallel, safe_name
from null_models import nulls_per_city
import connector_sites as cs
import minuteness as mn

NULL_ROOT = os.path.join(EXTRAS, 'nulls')
LOCAL_M = 1000.0


def light_measures(city, cfg, sources, active, w):
    """Coverage, largest area and quartiles of the walk when the amenities of need c are at the intersections
    sources[c]."""
    cd = np.full((len(sources), city.coords.shape[0]), np.inf)
    for c, src in enumerate(sources):
        if len(src):
            cd[c] = dijkstra(city.A, directed=False, indices=np.unique(src), min_only=True)
    m_min = np.where(active, mn.aggregate(cd, cfg['agg']) * 60.0 / (1000.0 * cfg['speed_kmh']), np.inf)
    W = w.sum()
    occ = m_min <= cfg['minutes']
    cov = w[occ].sum() / W
    lcc = cs.largest_cluster(city.A, occ, w) / W
    return dict(coverage=cov, largest_cluster=lcc, fragmentation=(1 - lcc / cov) if cov > 0 else np.nan,
                median_min=cs.weighted_quantile(m_min, w, 0.5), p25_min=cs.weighted_quantile(m_min, w, 0.25),
                p75_min=cs.weighted_quantile(m_min, w, 0.75))


def null_city(place, kind='relocate_pop', n_iter=20, seed=0, processed=PROCESSED):
    """One null model of one city. The amenities outside the study area stay in place.
      'relocate_pop'  every amenity moves to an intersection that is drawn in proportion to its residents
      'local<r>'      every amenity moves to the intersection nearest to a random point within r meters
    Written to Results/extras/nulls/<kind>/<city>.csv. Finished draws are kept, and a restart goes on with the same
    random numbers."""
    path = os.path.join(NULL_ROOT, kind, safe_name(place) + '.csv')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    done = set(pd.read_csv(path).iter) if os.path.exists(path) else set()
    if len(done) >= n_iter:
        return None
    cfg = dict(mn.MAIN)
    city = mn.City(mn.npz_path(place, processed))
    names, _ = city.class_dist(cfg['basket'])
    f_idx, labels = city.basket_features(cfg['basket'])
    w, active, _ = city.weights(cfg['weight'], cfg['boundary'])
    first = city.feat_nodes[city.feat_ptr[f_idx]] if f_idx.size else np.zeros(0, int)
    inside = active[first] if f_idx.size else np.zeros(0, bool)
    act = np.flatnonzero(active)
    lab_in, lab_out = labels[inside], labels[~inside]
    out_idx = f_idx[~inside]
    keep_out = [np.concatenate([mn._entry_nodes(city, f) for f in out_idx[lab_out == c]] or [np.zeros(0, int)])
                for c in range(len(names))]
    rng = np.random.default_rng(seed + (2 if kind == 'relocate_pop' else 3))
    if kind == 'relocate_pop':
        p = w[act] / w[act].sum() if w[act].sum() > 0 else None

        def move():
            return rng.choice(act, size=int(inside.sum()), p=p)
    elif kind.startswith('local'):
        radius = float(kind[5:]) if kind[5:] else LOCAL_M
        tree, base = cKDTree(city.coords[act]), city.coords[first[inside]]

        def move():
            r = radius * np.sqrt(rng.random(len(base)))
            a = rng.random(len(base)) * 2 * np.pi
            return act[tree.query(base + np.c_[r * np.cos(a), r * np.sin(a)])[1]] if len(base) else np.zeros(0, int)
    else:
        raise ValueError(kind)
    rows = []
    for it in range(1, n_iter + 1):
        moved = move()                                   # also drawn for finished draws
        if it in done:
            continue
        sources = [np.concatenate([moved[lab_in == c], keep_out[c]]) for c in range(len(names))]
        rows.append(dict(place=place, null=kind, iter=it, **light_measures(city, cfg, sources, active, w)))
        if len(rows) == 5 or it == n_iter:
            pd.DataFrame(rows).to_csv(path, mode='a', header=not os.path.exists(path), index=False)
            rows = []
    return pd.read_csv(path)


def null_job(job):
    """null_city() in a worker process."""
    place, kind, n_iter = job
    t0 = time.time()
    try:
        null_city(place, kind, n_iter)
        return dict(place=place, null=kind, status='ok', minutes=round((time.time() - t0) / 60, 2))
    except Exception as e:
        return dict(place=place, null=kind, status=f'{type(e).__name__}: {str(e)[:200]}')


def more_nulls(m, places=None, kinds=('relocate_pop', f'local{int(LOCAL_M)}'), n_iter=20, workers=4):
    """Both null models for every city of the main sample, the smallest ones first."""
    main = m[m.main].sort_values('nodes_active')
    places = places or [p for p in main.place if os.path.exists(os.path.join(PROCESSED, f'{p}.npz'))]
    jobs = [(p, k, n_iter) for k in kinds for p in places]
    print(f'Null models {", ".join(kinds)}: {len(places)} cities x {n_iter} draws, {workers} at a time', flush=True)
    log = extras_path('nulls_log.csv')
    t0 = time.time()
    for i, r in enumerate(run_parallel(null_job, jobs, workers), 1):
        pd.DataFrame([r]).to_csv(log, mode='a', header=not os.path.exists(log), index=False)
        if i % 25 == 0 or i == len(jobs) or r['status'] != 'ok':
            print(f"  [{i}/{len(jobs)}] {r['place']} | {r['null']}: {r['status']} "
                  f"({(time.time() - t0) / 60:.0f} min)", flush=True)
    return nulls_per_city(m)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--draws', type=int, default=20, help='random versions of every city')
    a = ap.parse_args()
    more_nulls(city_table(), n_iter=a.draws, workers=a.workers)
