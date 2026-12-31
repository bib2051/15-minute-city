"""
distance.py - how far are cities from the 15-minute goal? (Section II D, Appendix H, Fig. 6, Table XVII)

    targets             t_alpha (walking time) and D_alpha (new amenities per existing amenity) for the shares 0.5,
                        0.8 and 0.95, by income group and region
    distance_by_group   D95 for different samples of cities
    never_95            the cities whose largest area never holds 95% of the residents, and why
    unfinished_runs     the connector runs that did not reach 95%, and why

    python analysis/distance.py links --workers 10     # the check of never_95 for all cities of the main sample
    python analysis/distance.py                         # everything else
"""
import glob
import os
import re
import time

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import dijkstra
from scipy.stats import rankdata, spearmanr

from common import (
    INCOME_ORDER, MINUTES, N_BOOT, PROCESSED, R, TARGET, command_line, existing_amenities, fmt,
    group_line, group_table, load_curve, median, out_path, pct, quantile, run_parallel, say, stored_runs,
    to_bool
)
import connector_sites as cs
import minuteness as mn

# ---------------------------------------------------------------------------------------------------------------
# Walking time and number of amenities until a share of the residents is connected
# ---------------------------------------------------------------------------------------------------------------
ALPHAS = (0.5, 0.8, 0.95)


def label(alpha):
    """0.95 -> '95', for the names of the columns."""
    return f'{round(100 * alpha):d}'


def t_alpha(c, alphas):
    """First walking time of the curve (steps of 0.25 min) at which P_inf >= alpha, or inf."""
    tau, P = c.tau_min.to_numpy(float), c.P_inf.to_numpy(float)
    out = {}
    for a in alphas:
        hit = np.flatnonzero(P >= a - 1e-12)
        out[a] = float(tau[hit[0]]) if hit.size else np.inf
    return out


def connector_runs():
    """Steps of the connector and existing amenities of every city with a run."""
    out = {}
    for f in glob.glob(os.path.join(R, 'Interventions', '*', 'strategy_steps.csv')):
        s = pd.read_csv(f)
        if 'strategy' not in s:
            continue
        df = s[s.strategy == 'connector'].sort_values('step')
        if len(df):
            out[os.path.basename(os.path.dirname(f))] = df
    return out


def d_alpha(st, existing, alphas):
    """New amenities per existing amenity when the largest area first holds a share alpha of the residents. It is 0
    if the share is already reached, and inf if the run ended before."""
    y = st.lcc_frac.to_numpy(float)
    a = st.services_cum.to_numpy(float)
    out = {}
    for al in alphas:
        if not existing or not np.isfinite(existing) or existing <= 0:
            out[al] = np.nan
            continue
        hit = np.flatnonzero(y >= al)
        out[al] = float(a[hit[0]] / existing) if hit.size else np.inf
    return out


def targets(m, alphas=ALPHAS, n_boot=N_BOOT):
    """t_alpha for the main sample and D_alpha for every city with a connector run. t95 is the exact value of the
    pipeline, and t50 and t80 are read from the curve, so they can be up to 0.25 min too long."""
    say('', '## Walking time and new amenities until a share of the residents is connected')
    runs = connector_runs()
    rec = {}
    sm = os.path.join(R, 'strategy_measures.csv')
    if os.path.exists(sm):
        t = pd.read_csv(sm)
        t = t[t.strategy == 'connector']
        ape = pd.to_numeric(t.added_per_existing, errors='coerce')
        reached = to_bool(t.reached).to_numpy() if 'reached' in t else ape.notna().to_numpy()
        rec = dict(zip(t.place, ape.where(reached, np.inf)))
    d = m[m.main | m.place.isin(set(runs))].copy()
    rows, no_curve, dev = [], 0, []
    for _, r in d.iterrows():
        row = dict(place=r.place)
        c = load_curve(r.place)
        if c is not None:
            ta = t_alpha(c, alphas)
            for a in alphas:
                row[f't{label(a)}'] = ta[a]
            if 0.95 in alphas and np.isfinite(r.t_target_min) and np.isfinite(ta[0.95]):
                dev.append(ta[0.95] - r.t_target_min)
        else:
            no_curve += 1
        if 0.95 in alphas:
            row['t95'] = float(r.t_target_min)            # the exact value
        if r.place in runs:
            st = runs[r.place]
            ex = existing_amenities(r.place, st)
            da = d_alpha(st, ex, alphas)
            row.update(
                existing_amenities=ex, connector_run=True, connector_stopped=str(st['stopped'].dropna().iloc[0])
                if 'stopped' in st and st['stopped'].notna().any() else '')
            for a in alphas:
                row[f'D{label(a)}'] = da[a]
            if r.place in rec:
                row['D95_recorded'] = rec[r.place]
        rows.append(row)
    T = d[['place', 'country', 'income', 'sdg_region', 'main', 'flagged', 'osm_completeness', 'pop',
           'largest_cluster']].merge(pd.DataFrame(rows), on='place', how='left')
    T['connector_run'] = to_bool(T['connector_run']).to_numpy() if 'connector_run' in T else False
    T['main'] = to_bool(T['main']).to_numpy()
    T['flagged'] = to_bool(T['flagged']).to_numpy()
    for a in alphas:
        if f't{label(a)}' in T:
            T[f'E{label(a)}'] = np.log(T[f't{label(a)}'] / MINUTES)
    T.to_csv(out_path('targets_per_city.csv'), index=False)
    if no_curve:
        say(f'  ({no_curve} cities have no curve in {R}/curves; their t50 and t80 are missing)')
    if dev:
        dev = np.asarray(dev)
        say(f'  Check: t95 read from the curve minus the exact t95: median {np.median(dev):.2f} min, '
            f'range {dev.min():.2f} to {dev.max():.2f} min (the grid step is 0.25 min).')
    if 'D95_recorded' in T:
        both = T[T.D95.notna() & T.D95_recorded.notna()]
        fin = both[np.isfinite(both.D95) & np.isfinite(both.D95_recorded)]
        same_inf = (np.isinf(both.D95) == np.isinf(both.D95_recorded)).mean() if len(both) else np.nan
        say(f'  Check: D95 from the steps equals D95 in strategy_measures.csv: largest difference '
            f'{(fin.D95 - fin.D95_recorded).abs().max() if len(fin) else np.nan:.2e}; '
            f'same "not reached" in {same_inf:.0%} of {len(both)} cities.')
    tcols = [f'{p}{label(a)}' for a in alphas for p in ('t', 'E') if f'{p}{label(a)}' in T]
    con = T.connector_run
    samples_t = {'main sample': T.main}
    samples_d = {
        'all >= 1 million with a connector run': con, 'main sample': con & T.main,
        'main sample, not flagged': con & T.main & ~T.flagged,
        'main sample, not flagged, completeness >= 0.35': con & T.main & ~T.flagged & (T.osm_completeness >= 0.35)
    }
    dcols = [f'D{label(a)}' for a in alphas if f'D{label(a)}' in T]
    tab = pd.concat([group_table(T, tcols, samples_t, n_boot),
                     group_table(T, dcols, samples_d, n_boot) if dcols and con.any() else pd.DataFrame()],
                    ignore_index=True)
    tab.to_csv(out_path('targets_by_group.csv'), index=False)
    for a in alphas:
        c = f't{label(a)}'
        if c in T:
            say(f'  t_{a:g} (min), main sample: ' + group_line(tab, 'main sample', c))
    for sname in samples_d:
        if not dcols or not samples_d[sname].any():
            continue
        say(f'  {sname}:')
        for c in dcols:
            say(f'    {c} (% of existing amenities): ' + group_line(tab, sname, c, percent=True))
        if 'D50' in T:
            e = T[samples_d[sname]]
            say(f'    already past alpha = 0.5 (D50 = 0): {(e.D50 == 0).sum()} of {len(e)} cities')
    return T, tab


def distance_by_group(m):
    """D95 of the large cities, for all of them and for samples with better maps, by income group and region."""
    say('', '## D95 of cities with more than one million inhabitants')
    path = os.path.join(R, 'strategy_measures.csv')
    if not os.path.exists(path):
        say(f'  ({path} not found)')
        return None
    t = pd.read_csv(path)
    con = t[t.strategy == 'connector'].merge(
        m[['place', 'country', 'income', 'sdg_region', 'main', 'flagged', 'osm_completeness']], on='place',
        how='left')
    reached = con['reached'].astype(bool) if 'reached' in con else con['added_per_existing'].notna()
    # a city that never reaches 95% is not left out: it counts as farther than all others
    con['added_pct'] = (100 * con['added_per_existing']).where(reached, np.inf)
    con['main'] = con['main'].fillna(False).astype(bool)
    con['flagged'] = con['flagged'].fillna(False).astype(bool)
    sets = {
        'all cities >= 1 million': con,
        'main sample': con[con.main],
        'main sample, not flagged': con[con.main & ~con.flagged],
        'main sample, not flagged, completeness >= 0.35':
            con[con.main & ~con.flagged & (con.osm_completeness >= 0.35)]
    }
    rows = []
    for sname, e in sets.items():
        for by in ('all', 'income', 'sdg_region'):
            groups = [('all', e)] if by == 'all' else list(e.groupby(by))
            for grp, f in groups:
                v = f.added_pct.to_numpy(float)
                rows.append(dict(sample=sname, grouping=by, group=grp, cities=len(f),
                                 not_reached=int((~np.isfinite(v)).sum()), median_added_pct=median(v),
                                 q25=quantile(v, 0.25), q75=quantile(v, 0.75)))
    res = pd.DataFrame(rows)
    res.to_csv(out_path('distance_by_group.csv'), index=False)
    for sname in sets:
        e = res[(res['sample'] == sname) & res.grouping.isin(['all', 'income'])].set_index('group')
        e = e.reindex(['all'] + INCOME_ORDER)
        say(f'  {sname}: ' +
            ', '.join(f'{g} {r.median_added_pct:.1f}% (n={int(r.cities)}, {int(r.not_reached)} not reached)'
                      for g, r in e.dropna(subset=['cities']).iterrows()))
    return res


# ---------------------------------------------------------------------------------------------------------------
# Runs and cities that never reach 95%
# ---------------------------------------------------------------------------------------------------------------
def unfinished_runs(m, workers=4):
    """A run can end before 95% because the street network of the city is split, because of the time limit, or
    because no candidate site brings a new resident."""
    say('', '## Connector runs that did not reach 95%')
    runs = stored_runs()
    mm = m.set_index('place')
    rows = []
    for p, (s, ex) in runs.items():
        df = s[s.strategy == 'connector'].sort_values('step')
        if not len(df):
            continue
        reached = bool((df.lcc_frac >= TARGET).any())
        stop = str(df['stopped'].dropna().iloc[0]) if 'stopped' in df and df['stopped'].notna().any() else ''
        hit = np.flatnonzero(df.lcc_frac.to_numpy() >= TARGET)
        rows.append(dict(place=p, reached=reached, stopped=stop, existing=ex,
                         D95=float(df.services_cum.iloc[hit[0]] / ex) if hit.size and ex > 0 else np.inf,
                         D_end=float(df.services_cum.iloc[-1] / ex) if ex > 0 else np.nan,
                         P_end=float(df.lcc_frac.iloc[-1]),
                         C_end=float(df.coverage_frac.iloc[-1]) if 'coverage_frac' in df else np.nan,
                         seconds=float(df.seconds.iloc[-1]) if 'seconds' in df else np.nan,
                         main=bool(mm.loc[p, 'main']) if p in mm.index else False,
                         complete=bool(mm.loc[p, 'complete']) if p in mm.index else np.nan,
                         t95=float(mm.loc[p, 't_target_min']) if p in mm.index else np.nan))
    U = pd.DataFrame(rows)
    if U.empty:
        say('  no connector runs')
        return None
    bad = U[~U.reached].place.tolist()
    pc = {r['place']: r for r in run_parallel(largest_piece, bad, workers)} if bad else {}
    U['piece1_share'] = U.place.map(lambda p: pc.get(p, {}).get('piece1_share', np.nan))

    def why(r):
        if r.reached:
            return 'reached'
        if np.isfinite(r.piece1_share) and r.piece1_share < TARGET - 1e-9:
            return 'split network (cannot reach 95%)'
        if 'time' in str(r.stopped):
            return 'time limit'
        return 'stalled (no site adds residents)'
    U['why'] = U.apply(why, axis=1)
    U.to_csv(out_path('connector_runs.csv'), index=False)
    n = len(U)
    say(f'  {n} cities have a connector run; {int(U.reached.sum())} reach 95%.')
    for w_, e in U[~U.reached].groupby('why'):
        say(f'    {w_}: {len(e)}  ' + '; '.join(
            f'{p} (P_inf {pe:.2f}, C {ce:.2f}, network {pct(s1, 1)})' for p, pe, ce, s1 in
            zip(e.place, e.P_end, e.C_end, e.piece1_share)))
    possible = U[U.why != 'split network (cannot reach 95%)']
    say(f'  Of the {len(possible)} cities that can reach 95% at all, {int(possible.reached.sum())} do '
        f'({pct(possible.reached.mean(), 1)}).')
    d_fail = U.D95.to_numpy(float)
    d_succ = np.where(U.reached, U.D95, U.D_end)
    say(f'  Median D95 over all {n}: {median(d_fail):.3f} when the runs without 95% count as the farthest; '
        f'{np.median(d_succ):.3f} when they count as reaching 95% at the end of the run (a lower bound).')
    for lab, e in (('main sample', U[U.main]),):
        if len(e):
            say(f'  {lab}: {len(e)} runs; median D95 {median(e.D95):.3f} (farthest) / '
                f'{np.median(np.where(e.reached, e.D95, e.D_end)):.3f} (at the end of the run)')
    f = out_path('never_95.csv')
    if os.path.exists(f):
        nv = pd.read_csv(f)
        if 'piece1_share' in nv:
            say(f'  The {len(nv)} main-sample cities that never reach 95%: the largest piece of the network '
                f'inside the center holds at most {pct(nv.piece1_share.max(), 2)} of residents '
                f'({int((nv.piece1_share >= TARGET).sum())} at or above 95%).')
    return U


def largest_piece(place):
    """Share of the residents on the largest connected piece of the street network."""
    try:
        r = pieces(place)
        return dict(place=place, piece1_share=r['piece1_share'], pieces_kind=r['kind'])
    except Exception as e:
        return dict(place=place, piece1_share=np.nan, pieces_kind=f'{type(e).__name__}: {e}')


GAP_M = 1000.0            # pieces that are joined by a shorter walk outside the city count as cut by the boundary


def lonlat(crs, xy):
    """Latitude and longitude of a point."""
    try:
        from pyproj import CRS, Transformer
        tr = Transformer.from_crs(CRS.from_user_input(crs), 'EPSG:4326', always_xy=True)
        lon, lat = tr.transform(float(xy[0]), float(xy[1]))
        return round(float(lat), 5), round(float(lon), 5)
    except Exception:
        return np.nan, np.nan


def pieces(place, draw=None):
    """The street network inside the urban center can fall into pieces that are only joined by streets outside it.
    Returns one row: the shares of residents of the largest pieces, the walk that joins the first two, and t95 and
    P_inf(15) under three rules:
        main     only streets inside the urban center count (the paper)
        links    15-minute places outside the urban center may join two areas (they have no residents)
        open     every street outside may join them
    draw: file name for a map."""
    city = mn.City(mn.npz_path(place, PROCESSED))
    cfg = dict(mn.MAIN)
    names, cd = city.class_dist(cfg['basket'])
    w, active, _ = city.weights(cfg['weight'], cfg['boundary'])
    to_min = 60.0 / (1000.0 * cfg['speed_kmh'])
    m_all = mn.aggregate(cd, cfg['agg']) * to_min
    m_in = np.where(active, m_all, np.inf)
    A, W, tgt, tau0 = city.A, float(w.sum()), cfg['target'], cfg['minutes']
    lab, cw = cs._components(A, active, w)
    order = np.argsort(-cw) if cw.size else np.zeros(0, int)
    share = cw[order] / W if W > 0 else np.zeros(len(order))
    row = dict(place=city.place, nodes_active=int(active.sum()), residents=W,
               pieces_with_residents=int((cw > 0).sum()), pieces_over_1pct=int((cw > 0.01 * W).sum()),
               piece1_share=float(share[0]) if len(share) else np.nan,
               piece2_share=float(share[1]) if len(share) > 1 else 0.0,
               piece3_share=float(share[2]) if len(share) > 2 else 0.0,
               t95=cs.exact_t_target(A, m_in, w, tgt), t95_links=cs.exact_t_target(A, m_all, w, tgt),
               t95_open=cs.exact_t_target(A, np.where(active, m_all, 0.0), w, tgt),
               P15=cs.largest_cluster(A, m_in <= tau0, w) / W if W > 0 else np.nan,
               P15_links=cs.largest_cluster(A, m_all <= tau0, w) / W if W > 0 else np.nan,
               gap_m=np.nan, gap_outside_m=np.nan, piece2_lat=np.nan, piece2_lon=np.nan)
    path = []
    if len(order) > 1 and cw[order[1]] > 0:
        src = np.flatnonzero(lab == order[1])
        dist, pred, _ = dijkstra(A, directed=False, indices=src, min_only=True, return_predecessors=True)
        t1 = np.flatnonzero(lab == order[0])
        j = int(t1[np.argmin(dist[t1])])
        if np.isfinite(dist[j]):
            path = [j]
            while pred[path[-1]] >= 0:
                path.append(int(pred[path[-1]]))
            outside = sum(float(A[u, v]) for u, v in zip(path[:-1], path[1:]) if not (active[u] and active[v]))
            row.update(gap_m=float(dist[j]), gap_outside_m=outside)
        row['piece2_lat'], row['piece2_lon'] = lonlat(city.crs, city.coords[src].mean(0))
    if row['piece1_share'] >= tgt:
        kind = 'one piece holds 95%'
    elif not np.isfinite(row['gap_m']):
        kind = 'pieces not joined by any street'
    elif row['gap_m'] <= GAP_M:
        kind = 'cut by the boundary (pieces joined within 1 km)'
    else:
        kind = 'separate parts (joined only by a longer walk)'
    row['kind'] = kind
    if draw:
        draw_pieces(draw, city, active, lab, order, path, row)
    return row


def draw_pieces(png, city, active, lab, order, path, row):
    """Map of the pieces of one city."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    xy = city.coords
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.scatter(xy[~active, 0], xy[~active, 1], s=0.15, c='#d9d9d9', lw=0, rasterized=True)
    rest = active & ~np.isin(lab, order[:3])
    ax.scatter(xy[rest, 0], xy[rest, 1], s=0.3, c='#8c8c8c', lw=0, rasterized=True)
    for k, col in zip(order[:3], ('#2166ac', '#e66101', '#1b7837')):
        sel = lab == k
        ax.scatter(xy[sel, 0], xy[sel, 1], s=0.3, c=col, lw=0, rasterized=True)
    if len(path) > 1:
        ax.plot(xy[path, 0], xy[path, 1], color='#b2182b', lw=1.6)
    ax.set_aspect('equal')
    ax.set_axis_off()
    ax.set_title(f"{row['place']}\npieces: {row['piece1_share']:.0%} (blue), {row['piece2_share']:.0%} (orange), "
                 f"{row['piece3_share']:.0%} (green); gap {fmt(row['gap_m'] / 1000, nd=2)} km (red)\n"
                 f"t95 never; with 15-minute links outside: {fmt(row['t95_links'])} min", fontsize=8)
    fig.tight_layout()
    fig.savefig(png, dpi=130)
    plt.close(fig)


def pieces_job(job):
    """pieces() for one city in a worker process."""
    place, png = job
    try:
        return pieces(place, draw=png)
    except Exception as e:
        return dict(place=place, error=f'{type(e).__name__}: {str(e)[:200]}')


def rank_with_inf(v):
    """Ranks in which the infinite values share the last place."""
    v = np.asarray(v, float)
    big = np.nanmax(v[np.isfinite(v)]) + 1 if np.isfinite(v).any() else 1.0
    return rankdata(np.where(np.isinf(v), big, v))


def never_95(m, places=None, all_cities=False, workers=4, maps=True):
    """The cities of the main sample with t95 = inf: why, and what t95 would be with links outside the urban
    center. all_cities=True computes the same rows for the whole main sample, to see how much the links change the
    other cities."""
    main = m[m.main]
    bad = main[~np.isfinite(main.t_target_min)].sort_values('pop', ascending=False)
    say('', f'## The {len(bad)} cities whose largest 15-minute area never holds 95% of the residents')
    todo = list(places) if places else (main.sort_values('nodes_active').place.tolist() if all_cities
                                        else bad.place.tolist())
    n_all = len(todo)
    todo = [p for p in todo if os.path.exists(os.path.join(PROCESSED, f'{p}.npz'))]
    if len(todo) < n_all:
        say(f'  ({n_all - len(todo)} of {n_all} cities have no file in {PROCESSED}/ and are skipped)')
    csv = out_path('links_all_cities.csv' if all_cities else 'never_95.csv')
    raw = out_path('links_all_cities_raw.csv')          # finished cities of the long run
    done = pd.read_csv(raw) if (all_cities and os.path.exists(raw)) else pd.DataFrame(columns=['place'])
    map_dir = out_path('never_95_maps')
    os.makedirs(map_dir, exist_ok=True)
    badset = set(bad.place)
    jobs = [(p, os.path.join(map_dir, re.sub(r'[^A-Za-z0-9]+', '_', p)[:80] + '.png') if (maps and p in badset)
             else None) for p in todo if p not in set(done.place)]
    rows, t0 = [], time.time()
    for i, r in enumerate(run_parallel(pieces_job, jobs, workers), 1):
        rows.append(r)
        if all_cities:
            pd.DataFrame([r]).to_csv(raw, mode='a', header=not os.path.exists(raw), index=False)
        if i % 25 == 0 or i == len(jobs):
            print(f'    {i}/{len(jobs)} cities ({(time.time() - t0) / 60:.1f} min)', flush=True)
    res = pd.concat([done, pd.DataFrame(rows)], ignore_index=True) if all_cities else pd.DataFrame(rows)
    if res.empty:
        say('  no processed files found for these cities (Processed/<place>.npz)')
        return res
    res = res.drop_duplicates('place', keep='last')
    keep = ['place', 'ucdb_name', 'country', 'income', 'sdg_region', 'pop', 'osm_completeness', 'flagged',
            'coverage', 'largest_cluster', 'tau_c_min', 't_target_min']
    res = m[[c for c in keep if c in m]].merge(res, on='place', how='right').sort_values('pop', ascending=False)
    res.to_csv(csv, index=False)
    b = res[res.place.isin(badset)]
    if 'error' in b and b.error.notna().any():
        say(f"  {b.error.notna().sum()} cities failed: {b[b.error.notna()].place.tolist()[:5]}")
        b = b[b.error.isna()] if 'error' in b else b
    if len(b):
        say(f'  Diagnosis of {len(b)} cities:')
        for kind, n in b.kind.value_counts().items():
            say(f'    {n:4d}  {kind}')
        fin = np.isfinite(b.t95_links)
        say(f'  With 15-minute streets outside the urban center as links, {fin.sum()} of {len(b)} reach 95% '
            f'(median t95 {fmt(np.median(b.t95_links[fin]) if fin.any() else np.nan)} min); with any street '
            f'outside as a link, {np.isfinite(b.t95_open).sum()}.')
        say(f'  Largest piece: median {b.piece1_share.median():.0%} of residents; second piece median '
            f'{b.piece2_share.median():.0%}; walk outside between them: median {fmt(b.gap_m.median() / 1000, nd=2)} '
            'km.')
        cols = ['place', 'kind', 'piece1_share', 'piece2_share', 'gap_m', 't95_links', 'P15', 'P15_links']
        top = b[cols].head(15).copy()
        for c in ('piece1_share', 'piece2_share', 'P15', 'P15_links'):
            top[c] = (100 * top[c]).round(0)
        top['gap_m'] = top.gap_m.round(0)
        top['t95_links'] = top.t95_links.round(1)
        say('  Largest 15 (shares in %):', top.to_string(index=False))
    if all_cities:
        ok = res[res.get('error', pd.Series(np.nan, index=res.index)).isna()] if 'error' in res else res
        say(f'  All {len(ok)} main-sample cities processed with the three rules:')
        rho_t = spearmanr(rank_with_inf(ok.t95), rank_with_inf(ok.t95_links))[0]
        rho_p = spearmanr(ok.P15, ok.P15_links)[0]
        both = np.isfinite(ok.t95) & np.isfinite(ok.t95_links)
        dt = (ok.t95 - ok.t95_links)[both]
        dp = (ok.P15_links - ok.P15)
        say(f'    t95: rank correlation main vs links {rho_t:.3f}; t95 shorter by more than 1 min in '
            f'{(dt > 1).sum()} cities (median change {dt.median():.2f} min); '
            f'{(~np.isfinite(ok.t95) & np.isfinite(ok.t95_links)).sum()} cities become finite.')
        say(f'    P_inf(15): rank correlation {rho_p:.3f}; median change {100 * dp.median():+.2f} points, '
            f'largest {100 * dp.max():+.1f} points; up by more than 5 points in {(dp > 0.05).sum()} cities.')
    if maps:
        pngs = sorted(glob.glob(os.path.join(map_dir, '*.png')))
        if pngs:
            try:
                from PIL import Image
                ims = [Image.open(p).convert('RGB') for p in pngs]
                ims[0].save(out_path('never_95_maps.pdf'), save_all=True, append_images=ims[1:])
                say(f'  Maps: Results/analysis/never_95_maps.pdf ({len(pngs)} pages)')
            except Exception as e:
                say(f'  Maps: {map_dir}/ (PDF not written: {e})')
    return res


def links(m, workers=4, places=None):
    """never_95() for the whole main sample."""
    never_95(m, places, all_cities=True, workers=workers, maps=False)


if __name__ == '__main__':
    command_line('distance', __doc__, [targets, distance_by_group, never_95, unfinished_runs], {'links': links})
