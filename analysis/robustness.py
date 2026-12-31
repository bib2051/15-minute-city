"""
robustness.py - do the results depend on the choices behind the measures? (Appendix D, Tables X and XI, Methods)

    other_definitions     the 38 other definitions that the pipeline has computed (needs, walking speed, target
                          time ...): how much the ranking of the cities changes, and how many cities reach the two
                          targets
    street_interiors      15-minute areas when the whole street between two 15-minute places must also be within 15
                          min
    larger_buffer         how much any larger buffer around the cities could change the measures

    python analysis/robustness.py street-interiors --workers 10     # 1 minute
    python analysis/robustness.py larger-buffer --workers 10        # 15 minutes
    python analysis/robustness.py                                   # the tables
"""
import os

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr

from common import PROCESSED, R, SNAP_M, STUDY_DIR, command_line, median, out_path, pct, run_parallel, say, to_bool
import connector_sites as cs
import minuteness as mn

def other_definitions(m):
    """Rank correlation of every other definition with the main one, for the main sample and for all complete
    cities."""
    say('', '## Other definitions of the measures')
    p = os.path.join(R, 'city_metrics.csv')
    if not os.path.exists(p):
        say('  no Results/city_metrics.csv')
        return
    cm = pd.read_csv(p, low_memory=False)
    if 'boundary_ok' in cm:
        cm = cm[to_bool(cm.boundary_ok)]
    main, full = set(m.place[m.main]), set(m.place[m.in_scope & to_bool(m.complete)]) if 'in_scope' in m else set()
    base = cm[cm.variant == 'main'].drop_duplicates('place').set_index('place')
    rows, tg = [], []
    for v, df in cm.groupby('variant', sort=False):
        df = df.drop_duplicates('place').set_index('place')
        for smp, keep in (('main', main), ('complete', full)):
            idx = [p for p in df.index if p in keep]
            if len(idx) < 10:
                continue
            for meas in ('median_min', 'largest_cluster', 't_target_min', 'coverage'):
                if v == 'main':
                    continue
                j = base[[meas]].join(df.loc[idx, [meas]], rsuffix='_v', how='inner')
                if meas == 't_target_min':
                    j = j.replace([np.inf, -np.inf], np.nan)
                j = j.replace([np.inf, -np.inf], np.nan).dropna()
                rows.append(dict(sample=smp, variant=v, measure=meas, cities=len(j),
                                 rho=spearmanr(j[meas], j[meas + '_v'])[0],
                                 change=float((j[meas + '_v'] - j[meas]).median())))
            if smp == 'main':
                a, b = base.loc[idx], df.loc[idx]
                P0, P1 = a.largest_cluster, b.largest_cluster
                t0, t1 = a.t_target_min.replace(np.nan, np.inf), b.t_target_min.replace(np.nan, np.inf)
                tg.append(dict(variant=v, cities=len(idx), half_main=int((P0 >= 0.5).sum()),
                               half_variant=int((P1 >= 0.5).sum()), gained=int(((P0 < 0.5) & (P1 >= 0.5)).sum()),
                               lost=int(((P0 >= 0.5) & (P1 < 0.5)).sum()), target95_main=int((t0 <= 15).sum()),
                               target95_variant=int((t1 <= 15).sum())))
    T, G = pd.DataFrame(rows), pd.DataFrame(tg)
    if T.empty:
        say('  fewer than ten cities, so no rank correlations')
        return
    T.to_csv(out_path('other_definitions.csv'), index=False)
    G.to_csv(out_path('targets_by_definition.csv'), index=False)
    for smp in ('main', 'complete'):
        q = T[(T['sample'] == smp) & (T.variant != 'boundary=uc')]
        for meas in ('median_min', 'largest_cluster', 't_target_min'):
            e = q[q.measure == meas]
            if len(e):
                w = e.loc[e.rho.idxmin()]
                say(f'  {smp}: {meas}: {len(e)} changes, median rho {e.rho.median():.3f}, lowest {w.rho:.3f} '
                    f'({w.variant})')
    q = T[(T['sample'] == 'main')].pivot_table(index='variant', columns='measure', values='rho')
    say('  Main sample, rank correlation with the main definition (median walk / P_inf / t95) and change of the '
        'median walk:')
    ch = T[(T['sample'] == 'main') & (T.measure == 'median_min')].set_index('variant').change
    for v in q.index:
        if v.startswith(('minutes', 'speed', 'target', 'agg', 'basket=bruno', 'basket=circ', 'basket=strict',
                         'weight', 'boundary=admin')):
            say(f"    {v:<20} {q.loc[v].get('median_min', np.nan):.3f} / "
                f"{q.loc[v].get('largest_cluster', np.nan):.3f} / "
                f"{q.loc[v].get('t_target_min', np.nan):.3f}  {ch.get(v, np.nan):+.2f} min")
    for lab, pre in (('one need removed', 'basket=without'), ('one group removed', 'basket=drop')):
        e = q[q.index.str.startswith(pre)]
        if len(e):
            say(f'    {lab} (lowest)     {e.median_min.min():.3f} / {e.largest_cluster.min():.3f} / '
                f'{e.t_target_min.min():.3f}')
    say('  Cities of the main sample that reach one half (P_inf(15) >= 0.5) and 95% within 15 min, by definition:')
    for r in G.itertuples():
        if r.variant.startswith(
            ('agg', 'boundary=admin', 'minutes', 'speed', 'weight', 'basket=bruno', 'basket=without')):
            say(f'    {r.variant:<34} one half: {r.half_main} -> {r.half_variant} of {r.cities} (+{r.gained} / '
                f'-{r.lost}); 95%: {r.target95_main} -> {r.target95_variant}')


# ---------------------------------------------------------------------------------------------------------------
# Interiors of streets
# ---------------------------------------------------------------------------------------------------------------
def street_interiors_city(place):
    """The largest walk to a need along a street of length L between u and v is (d(u) + d(v) + L) / 2. A street
    joins two 15-minute places only if this is at most 1.25 km for every need."""
    try:
        city = mn.City(mn.npz_path(place, PROCESSED))
        cfg = dict(mn.MAIN)
        names, cd = city.class_dist(cfg['basket'])
        w, active, _ = city.weights(cfg['weight'], cfg['boundary'])
        W = float(w.sum())
        D = cfg['speed_kmh'] * 1000.0 / 60.0 * cfg['minutes']
        occ = active & (cd.max(axis=0) <= D)
        A = city.A.tocoo()
        k = A.row < A.col
        u, v, L = A.row[k], A.col[k], A.data[k]
        both = occ[u] & occ[v]
        u, v, L = u[both], v[both], L[both]
        worst = ((cd[:, u] + cd[:, v] + L[None, :]) / 2).max(axis=0) if u.size else np.zeros(0)
        ok = worst <= D + 1e-6
        N = len(occ)
        g = coo_matrix((np.ones(int(ok.sum())), (u[ok], v[ok])), shape=(N, N))
        nc, lab = connected_components(g, directed=False)
        s = np.bincount(lab[occ], weights=w[occ], minlength=nc)
        return dict(place=place, status='ok', C15=float(w[occ].sum() / W) if W > 0 else np.nan,
                    P15=cs.largest_cluster(city.A, occ, w) / W if W > 0 else np.nan,
                    P15_interiors=float(s.max() / W) if W > 0 and s.size else np.nan,
                    streets=int(u.size), streets_failing=int((~ok).sum()),
                    length_failing_share=float(L[~ok].sum() / L.sum()) if L.sum() > 0 else np.nan)
    except Exception as e:
        return dict(place=place, status=f'{type(e).__name__}: {e}')


def street_interiors(m, workers=4, places=None):
    """street_interiors_city() for all cities of the main sample."""
    places = places or m.place[m.main].tolist()
    f = out_path('street_interiors_per_city.csv')
    done = set(pd.read_csv(f).place) if os.path.exists(f) else set()
    todo = [p for p in places if p not in done]
    say(f'Street interiors: {len(todo)} cities to do ({len(done)} done earlier).')
    for r in run_parallel(street_interiors_city, todo, workers):
        pd.DataFrame([r]).to_csv(f, mode='a', header=not os.path.exists(f), index=False)
    return street_interiors_summary(m)


def street_interiors_summary(m):
    """How much the largest area falls."""
    f = out_path('street_interiors_per_city.csv')
    if not os.path.exists(f):
        return None
    T = pd.read_csv(f)
    T = T[T.status == 'ok']
    if T.empty:
        return None
    say('', '## Interiors of streets: the whole street between two 15-minute places must be within 15 minutes')
    d = T.P15 - T.P15_interiors
    say(f'  {len(T)} cities. Streets between two 15-minute intersections that fail: median city '
        f'{pct((T.streets_failing / T.streets.where(T.streets > 0)).median(), 2)} of streets, '
        f'{pct(T.length_failing_share.median(), 2)} of their length.')
    say(f'  P_inf(15) falls by a median of {d.median():.4f} (90th percentile {d.quantile(.9):.4f}, largest '
        f'{d.max():.3f}); more than 0.05 in {pct((d > 0.05).mean(), 1)} of cities; rank correlation with the main '
        f'P_inf(15) {spearmanr(T.P15, T.P15_interiors)[0]:.3f}; median P_inf(15) {T.P15.median():.3f} -> '
        f'{T.P15_interiors.median():.3f}.')
    return T


# ---------------------------------------------------------------------------------------------------------------
# A larger buffer around the cities
# ---------------------------------------------------------------------------------------------------------------
def downloaded_area(place, crs):
    """The area from which streets and amenities were taken: the urban center and 2 km around it."""
    import geopandas as gpd
    f = os.path.join(STUDY_DIR, f'{place}.pkl')
    if not os.path.exists(f):
        return None
    b = pd.read_pickle(f)
    roles = list(b['role'])
    if 'extent' not in roles:
        return None
    g = gpd.GeoSeries([b.geometry.values[roles.index('extent')]], crs=b.crs or 'EPSG:4326').to_crs(crs)
    return g.values[0]


def distance_to_edge(poly, xy):
    """Straight-line distance from each point to the outside of the polygon (0 for points outside)."""
    try:
        import shapely
        pts = shapely.points(xy[:, 0], xy[:, 1])
        dist = shapely.distance(pts, poly.boundary)
        inside = shapely.contains(poly, pts)
    except (ImportError, AttributeError):
        from shapely.geometry import Point
        bd = poly.boundary
        dist = np.array([bd.distance(Point(x, y)) for x, y in xy])
        inside = np.array([poly.contains(Point(x, y)) for x, y in xy])
    return np.where(inside, dist, 0.0)


def larger_buffer_city(place):
    """An amenity outside the downloaded area is farther away than the edge of this area. So a larger buffer can
    shorten the walk of an intersection at most to its walking time to the edge (less 200 m, the snapping
    distance). The measures are computed once with the real walks and once with this lower bound."""
    try:
        city = mn.City(mn.npz_path(place, PROCESSED))
        cfg = dict(mn.MAIN)
        names, cd = city.class_dist(cfg['basket'])
        w, active, _ = city.weights(cfg['weight'], cfg['boundary'])
        W = float(w.sum())
        to_min = 60.0 / (1000.0 * cfg['speed_kmh'])
        m = np.where(active, mn.aggregate(cd, cfg['agg']) * to_min, np.inf)
        poly = downloaded_area(place, city.crs)
        if poly is None:
            return dict(place=place, status='no study-area file with the extent')
        e = np.zeros(len(m))
        e[active] = distance_to_edge(poly, city.coords[active])
        safe = np.maximum(e - SNAP_M, 0.0) * to_min          # minutes: nothing outside can come closer than this
        m_lb = np.where(active, np.minimum(m, safe), np.inf)
        row = dict(
            place=place, status='ok', residents=W,
            share_unaffected=float(w[active & (m <= safe)].sum() / W) if W > 0 else np.nan,
            median_dist_to_edge_km=float(np.median(e[active & (w > 0)]) / 1000) if
            (active & (w > 0)).any() else np.nan)
        for lab, mm in (('', m), ('_bound', m_lb)):
            row['C15' + lab] = float(w[mm <= cfg['minutes']].sum() / W) if W > 0 else np.nan
            row['P15' + lab] = cs.largest_cluster(city.A, mm <= cfg['minutes'], w) / W if W > 0 else np.nan
            row['median_min' + lab] = cs.weighted_quantile(mm, w, 0.5)
            row['t95' + lab] = cs.exact_t_target(city.A, mm, w, cfg['target'])
        return row
    except Exception as e:
        return dict(place=place, status=f'{type(e).__name__}: {e}')


def larger_buffer(m, workers=4, places=None):
    """larger_buffer_city() for all cities of the main sample."""
    places = places or m.place[m.main].tolist()
    f = out_path('larger_buffer_per_city.csv')
    done = set(pd.read_csv(f).place) if os.path.exists(f) else set()
    todo = [p for p in places if p not in done]
    say(f'Buffer bound: {len(todo)} cities to do ({len(done)} done earlier).')
    for r in run_parallel(larger_buffer_city, todo, workers):
        pd.DataFrame([r]).to_csv(f, mode='a', header=not os.path.exists(f), index=False)
    return larger_buffer_summary(m)


def larger_buffer_summary(m):
    """The largest possible change of t95, P_inf(15) and the median walk."""
    f = out_path('larger_buffer_per_city.csv')
    if not os.path.exists(f):
        return None
    T = pd.read_csv(f)
    T = T[T.status == 'ok']
    say('', '## The most that any larger buffer could change')
    if T.empty:
        say('  no finished cities')
        return None
    rel = T.t95_bound / T.t95
    fin = np.isfinite(T.t95) & np.isfinite(T.t95_bound)
    say(f'  {len(T)} cities. Residents whose minuteness no larger buffer can change: median city '
        f'{pct(T.share_unaffected.median(), 1)} (10th percentile {pct(T.share_unaffected.quantile(.1), 1)}).')
    say(f'  t95: bound / current, median {rel[fin].median():.3f}, 10th percentile {rel[fin].quantile(.1):.3f}; '
        f'cities where t95 could fall by more than 5%: {pct((rel[fin] < 0.95).mean(), 1)}; rank correlation '
        f'{spearmanr(T.t95[fin], T.t95_bound[fin])[0]:.3f}; median city {median(T.t95):.1f} min now and '
        f'{median(T.t95_bound):.1f} min at the bound. Never-95 cities that a larger buffer could bring to 95%: '
        f'{int((~np.isfinite(T.t95) & np.isfinite(T.t95_bound)).sum())}.')
    dP = T.P15_bound - T.P15
    say(f'  P_inf(15) could rise by at most: median {dP.median():.4f}, 90th percentile {dP.quantile(.9):.4f}, '
        f'largest {dP.max():.3f}; median walk could fall by at most: median '
        f'{(T.median_min - T.median_min_bound).median():.2f} min; median gap E (median city) '
        f'{np.log(T.median_min / 15).median():+.3f} -> at least {np.log(T.median_min_bound / 15).median():+.3f}.')
    return T


if __name__ == '__main__':
    command_line('robustness', __doc__, [other_definitions, street_interiors_summary, larger_buffer_summary],
                 {'street-interiors': street_interiors, 'larger-buffer': larger_buffer})
