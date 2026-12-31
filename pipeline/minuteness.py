"""
minuteness.py - walking times to the seven needs, and the measures of every city.

Definitions
    minuteness m_i    walking time (5 km/h) from intersection i to the farthest of its seven needs. For every need,
                      the nearest amenity counts. An intersection is a 15-minute place when all needs are within 15
                      minutes.
    study area        the urban center of the GHSL database. Distances are computed on the streets of this area and a
                      buffer of 2 km around it, so amenities just outside the boundary count.
    weights           residents (GHS-POP: every populated cell of 100 m goes to its nearest intersection)

Steps
    process_city        streets, residents, amenities, and the walking distance from every intersection to every
                        group of amenities -> Processed/<city>.npz. This is the only slow step.
    city_metrics        coverage, largest area, critical time and t95 with the main settings and with 39 other
                        settings -> Results/city_metrics.csv and Results/curves/
    null_model          the same measures when the needs are shuffled among the sites or the amenities are relocated
    thinning            the same measures when a part of the amenities is deleted
    run_interventions   the placement rules of connector_sites.py -> Results/Interventions/<city>/

Every step skips what is already done, so a run can be stopped and started again. run_pipeline.py calls these
functions for all cities. For a single city in a notebook:

    import minuteness as mn
    mn.process_city('Dallas, USA', pop_raster='GHS_POP_E2020_GLOBE_R2023A_54009_100_V1_0.tif')
    mn.plot_study_area('Dallas, USA')
    mn.city_metrics('Dallas, USA')
"""
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

import connector_sites as cs

# ---------------------------------------------------------------------------
# 1. Groups of OpenStreetMap tags, and the needs that they form
# ---------------------------------------------------------------------------
GROUPS = {
    'supermarket': {'shop': ['supermarket']},
    'convenience': {'shop': ['convenience']},
    'fresh_food': {'shop': ['greengrocer', 'bakery', 'butcher']},
    'marketplace': {'amenity': ['marketplace']},
    'pharmacy': {'amenity': ['pharmacy']},
    'primary_care': {'amenity': ['doctors', 'clinic', 'healthcare']},
    'dentist': {'amenity': ['dentist']},
    'hospital': {'amenity': ['hospital']},
    'school': {'amenity': ['school']},
    'childcare': {'amenity': ['kindergarten', 'childcare']},
    'university': {'amenity': ['university', 'college']},
    'bus_stop': {'highway': ['bus_stop'], 'public_transport': ['platform'], 'amenity': ['bus_station']},
    'rail_stop': {'railway': ['station', 'halt', 'tram_stop', 'subway_entrance'],
                  'public_transport': ['station'], 'amenity': ['ferry_terminal']},
    'park': {'leisure': ['park']},
    'playground': {'leisure': ['playground']},
    'library': {'amenity': ['library']},
    'community': {'amenity': ['community_centre', 'social_centre']},
    'arts_culture': {'amenity': ['arts_centre', 'cinema', 'theatre']},
    'bank_atm': {'amenity': ['bank', 'atm', 'money_transfer', 'bureau_de_change']},
    'post_office': {'amenity': ['post_office']},
    'townhall': {'amenity': ['townhall']},
    'eating': {'amenity': ['restaurant', 'cafe', 'fast_food', 'food_court', 'pub', 'bar']},
    'exercise': {'leisure': ['sports_centre', 'fitness_centre', 'pitch', 'swimming_pool']},
    'worship': {'amenity': ['place_of_worship']},
}
# The seven classes of the earlier circuity papers, which are one of the other definitions.
for _c, _tags in cs.AMENITY_CLASSES.items():
    GROUPS[f'circuity:{_c}'] = {'amenity': list(_tags)}
AREA_GROUPS = {'park', 'playground'}          # polygons that are reached from their edge and not from their center

MAIN_CLASSES = {
    'Food supply': ['supermarket', 'convenience', 'fresh_food', 'marketplace'],
    'Healthcare': ['pharmacy', 'primary_care', 'dentist', 'hospital'],
    'Education & childcare': ['school', 'childcare'],
    'Transit': ['bus_stop', 'rail_stop'],
    'Green space': ['park', 'playground'],
    'Culture & community': ['library', 'community', 'arts_culture'],
    'Everyday services': ['bank_atm', 'post_office', 'townhall'],
}
BASKETS = {
    'main': MAIN_CLASSES,
    'strict_food': {**MAIN_CLASSES, 'Food supply': ['supermarket', 'fresh_food', 'marketplace']},
    'bruno9': {                                # the nine categories of Bruno et al. (2024), with our tags
        'Outdoor': ['park', 'playground'], 'Learning': ['school', 'childcare', 'university', 'library'],
        'Supplies': ['supermarket', 'convenience', 'fresh_food', 'marketplace'], 'Eating': ['eating'],
        'Moving': ['bus_stop', 'rail_stop'], 'Culture': ['arts_culture', 'community'],
        'Exercise': ['exercise'], 'Services': ['bank_atm', 'post_office', 'townhall'],
        'Healthcare': ['pharmacy', 'primary_care', 'dentist', 'hospital']},
    'circuity': {c: [f'circuity:{c}'] for c in cs.AMENITY_CLASSES},
}
for _c in MAIN_CLASSES:                        # one need left out
    BASKETS[f'without:{_c}'] = {k: v for k, v in MAIN_CLASSES.items() if k != _c}
for _c, _gs in MAIN_CLASSES.items():           # one group of tags left out
    if len(_gs) > 1:
        for _g in _gs:
            BASKETS[f'drop:{_g}'] = {**MAIN_CLASSES, _c: [x for x in _gs if x != _g]}


def download_tags():
    """Tags for the download: every amenity=* and the other keys that the groups use."""
    tags = {'amenity': True}
    for spec in GROUPS.values():
        for k, vals in spec.items():
            if k != 'amenity':
                tags.setdefault(k, set()).update(vals)
    return {k: (v if v is True else sorted(v)) for k, v in tags.items()}


# ---------------------------------------------------------------------------
# 2. Main settings, and the other settings of the robustness checks (one change at a time)
# ---------------------------------------------------------------------------
MAIN = dict(basket='main', agg='max', boundary='main', weight='pop', speed_kmh=5.0, minutes=15.0, target=0.95)
VARIANTS = ([('main', {})]
            + [(f'basket={b}', dict(basket=b)) for b in BASKETS if b != 'main']
            + [('agg=mean', dict(agg='mean')), ('agg=6of7', dict(agg='k6')),
               ('boundary=admin', dict(boundary='admin')), ('boundary=uc', dict(boundary='uc')),
               ('weight=nodes', dict(weight='nodes')), ('speed=4', dict(speed_kmh=4.0)),
               ('minutes=10', dict(minutes=10.0)), ('minutes=20', dict(minutes=20.0)),
               ('target=0.90', dict(target=0.90))])

PROCESSED, RESULTS = 'Processed', 'Results'


# ---------------------------------------------------------------------------
# 3. Geometry
# ---------------------------------------------------------------------------
def _poly_parts(geom):
    """[(exterior xy, [hole xy, ...]), ...] for a Polygon / MultiPolygon / GeometryCollection."""
    if geom is None or getattr(geom, 'is_empty', False):
        return []
    kind = geom.geom_type
    if kind == 'Polygon':
        return [(np.asarray(geom.exterior.coords)[:, :2], [np.asarray(r.coords)[:, :2] for r in geom.interiors])]
    if kind in ('MultiPolygon', 'GeometryCollection'):
        return [p for g in geom.geoms for p in _poly_parts(g)]
    return []


def contains_xy(geom, xy):
    """True for the points that lie inside a (multi)polygon. Holes do not count."""
    from matplotlib.path import Path
    xy = np.asarray(xy, float)
    out = np.zeros(len(xy), bool)
    for ext, holes in _poly_parts(geom):
        lo, hi = ext.min(0), ext.max(0)
        cand = np.flatnonzero((xy[:, 0] >= lo[0]) & (xy[:, 0] <= hi[0]) & (xy[:, 1] >= lo[1]) & (xy[:, 1] <= hi[1]))
        if cand.size == 0:
            continue
        inside = Path(ext).contains_points(xy[cand])
        for h in holes:
            inside &= ~Path(h).contains_points(xy[cand])
        out[cand[inside]] = True
    return out


def _sample_ring(coords, step):
    """Points every `step` meters along a line."""
    c = np.asarray(coords, float)[:, :2]
    seg = np.hypot(*np.diff(c, axis=0).T)
    s = np.r_[0.0, np.cumsum(seg)]
    if s[-1] <= 0:
        return c[:1]
    at = np.arange(0.0, s[-1], step)
    return np.column_stack([np.interp(at, s, c[:, 0]), np.interp(at, s, c[:, 1])])


def access_points(geom, from_edge=False, step=50.0):
    """Points from which an amenity can be entered: the point itself, the centroid of a polygon, or, for parks and
    playgrounds, points every `step` meters along the outline, so a large park can be reached from its edge."""
    if geom is None or getattr(geom, 'is_empty', False):
        return np.zeros((0, 2))
    kind = geom.geom_type
    if kind == 'Point':
        return np.array([[geom.x, geom.y]])
    if kind.startswith('Multi') or kind == 'GeometryCollection':
        parts = [access_points(g, from_edge, step) for g in geom.geoms]
        return np.vstack(parts) if parts else np.zeros((0, 2))
    if from_edge and kind == 'Polygon':
        return _sample_ring(geom.exterior.coords, step)
    if from_edge and kind == 'LineString':
        return _sample_ring(geom.coords, step)
    c = geom.centroid
    return np.array([[c.x, c.y]])


def assign_cells_to_nodes(cell_xy, cell_pop, node_xy, max_m=300.0):
    """The residents of every populated cell go to the intersection that is nearest to the center of the cell (within
    max_m). Returns the residents of every intersection and the share of the residents that found one."""
    w = np.zeros(len(node_xy))
    if len(cell_xy) == 0:
        return w, float('nan')
    d, idx = cKDTree(node_xy).query(cell_xy, distance_upper_bound=max_m)
    ok = np.isfinite(d)
    w += np.bincount(idx[ok], weights=np.asarray(cell_pop, float)[ok], minlength=len(node_xy))
    tot = float(np.sum(cell_pop))
    return w, (float(np.sum(np.asarray(cell_pop)[ok])) / tot if tot > 0 else float('nan'))


def node_population(node_xy, crs, raster_path, max_m=300.0, return_cells=False):
    """Residents of every intersection from a population raster (GHS-POP or WorldPop). raster_path can be a list of
    tiles. return_cells=True also returns the populated cells (their centers and residents)."""
    import rasterio
    from rasterio.windows import Window
    from pyproj import Transformer
    paths = [raster_path] if isinstance(raster_path, (str, os.PathLike)) else list(raster_path)
    w_tot, got, tot = np.zeros(len(node_xy)), 0.0, 0.0
    cells_xy, cells_pop = [], []
    for path in paths:
        with rasterio.open(path) as src:
            rcrs = src.crs.to_wkt()
            # window of the raster: the box around the intersections, wider by max_m, because a cell can be that
            # far away
            (xa, ya), (xb, yb) = node_xy.min(0) - max_m, node_xy.max(0) + max_m
            s = np.linspace(0, 1, 21)
            ox_ = np.r_[xa + (xb - xa) * s, xb + 0 * s, xa + (xb - xa) * s, xa + 0 * s]
            oy_ = np.r_[ya + 0 * s, ya + (yb - ya) * s, yb + 0 * s, ya + (yb - ya) * s]
            x, y = Transformer.from_crs(crs, rcrs, always_xy=True).transform(ox_, oy_)
            r_a, c_a = src.index(float(np.min(x)), float(np.max(y)))
            r_b, c_b = src.index(float(np.max(x)), float(np.min(y)))
            r0, r1 = max(min(r_a, r_b) - 2, 0), min(max(r_a, r_b) + 3, src.height)
            c0, c1 = max(min(c_a, c_b) - 2, 0), min(max(c_a, c_b) + 3, src.width)
            if r1 <= r0 or c1 <= c0:
                continue                                  # the tile does not cover the city
            win = Window.from_slices((r0, r1), (c0, c1))
            arr = src.read(1, window=win, masked=True).filled(0).astype(float)
            arr[~np.isfinite(arr) | (arr < 0)] = 0
            wt = src.window_transform(win)
            rows, cols = np.nonzero(arr > 0)
            cx, cy = rasterio.transform.xy(wt, rows, cols, offset='center')
            px, py = Transformer.from_crs(rcrs, crs, always_xy=True).transform(
                np.asarray(cx, float), np.asarray(cy, float))
        w, share = assign_cells_to_nodes(np.column_stack([px, py]), arr[rows, cols], node_xy, max_m)
        w_tot += w
        tot += float(arr.sum())
        got += float(w.sum())
        cells_xy.append(np.column_stack([px, py]))
        cells_pop.append(arr[rows, cols])
    share = got / tot if tot > 0 else float('nan')
    if return_cells:
        cxy = np.vstack(cells_xy) if cells_xy else np.zeros((0, 2))
        cpop = np.concatenate(cells_pop) if cells_pop else np.zeros(0)
        return w_tot, share, cxy, cpop
    return w_tot, share


# ---------------------------------------------------------------------------
# 4. From the downloaded data to one processed file per city
# ---------------------------------------------------------------------------
def _paths(place, street_dir, spatial_dir, boundary_dir):
    """Files with the streets, the amenities and the outline of a city."""
    city = place.split(',')[0].strip()
    st = next((p for p in (os.path.join(street_dir, f'{city}.pkl'), os.path.join(street_dir, city),
                           os.path.join(street_dir, f"{city.replace(' ', '_')}.pkl")) if os.path.exists(p)), None)
    return st, os.path.join(spatial_dir, f'{place}.pkl'), os.path.join(boundary_dir, f'{place}.pkl')


def npz_path(place, out_dir=PROCESSED):
    """Processed file of a city."""
    return os.path.join(out_dir, f'{place}.npz')


def process_city(place, street_dir='Street_2026', spatial_dir='Spatial_2026', boundary_dir='Boundaries',
                 out_dir=PROCESSED, pop_raster=None, max_snap_m=200.0, edge_step_m=50.0, pop_max_m=300.0,
                 overwrite=False, verbose=True, extra_meta=None):
    """Street graph, boundary, residents, amenities, and the walking distance to every group of amenities.
    extra_meta: more facts to store with the city, such as its building area in OpenStreetMap and the date of the
    map."""
    out = npz_path(place, out_dir)
    if os.path.exists(out) and not overwrite:
        if verbose:
            print(f"  {place}: processed earlier ({out})")
        return out
    t0 = time.time()
    say = print if verbose else (lambda *a, **k: None)
    st, sp, bp = _paths(place, street_dir, spatial_dir, boundary_dir)
    for label, p in (('street', st), ('amenity', sp), ('boundary', bp)):
        if not p or not os.path.exists(p):
            raise FileNotFoundError(f"{place}: no {label} file ({p}). Run osm_download.download_all first.")
    say(f"[{place}] graph ...")
    crs, u, v, length = cs.load_street_edges(st, verbose=False)
    g = cs.build_graph(u, v, length)
    xy, N = g.coords, g.coords.shape[0]

    bnd = pd.read_pickle(bp)
    bnd = bnd.to_crs(crs)
    roles = list(bnd['role'])
    geom = dict(zip(roles, bnd.geometry.values))
    area = dict(zip(roles, pd.to_numeric(bnd['area_km2'], errors='coerce'))) if 'area_km2' in bnd.columns else {}
    has_admin = geom.get('admin') is not None
    has_uc = geom.get('uc') is not None
    inside_admin = contains_xy(geom['admin'], xy) if has_admin else np.zeros(N, bool)
    inside_uc = contains_xy(geom['uc'], xy) if has_uc else np.zeros(N, bool)
    if geom.get('main') is not None:        # the study area that is saved with the boundaries
        inside_main = contains_xy(geom['main'], xy)
    elif has_admin and has_uc:
        inside_main = inside_admin & inside_uc
    else:                                   # only one of the two exists, so it is the study area
        inside_main = inside_admin.copy() if has_admin else inside_uc.copy()
    say(f"    {N:,} nodes in the download area; inside city limits {inside_admin.sum():,}, "
        f"urban center {inside_uc.sum():,}, study area {inside_main.sum():,}")

    pop, pop_share = np.zeros(0, np.float32), float('nan')
    pop_in = pop_share_main = float('nan')
    if pop_raster:
        say("    residents per node ...")
        w, pop_share, cxy, cpop = node_population(xy, crs, pop_raster, pop_max_m, return_cells=True)
        pop = w.astype(np.float32)
        # the share of the residents of the study area that are assigned to an intersection. The window of the
        # raster is a rectangle and also holds people outside, so the cells inside the study area are counted
        # separately.
        main_geom = next(g for g in (geom.get('main'), geom.get('admin'), geom.get('uc')) if g is not None)
        cin = contains_xy(main_geom, cxy) if len(cxy) else np.zeros(0, bool)
        pop_in = float(cpop[cin].sum()) if cin.any() else 0.0
        if cin.any():
            dd, _ = cKDTree(xy).query(cxy[cin], distance_upper_bound=pop_max_m)
            pop_in_ok = float(cpop[cin][np.isfinite(dd)].sum())
        else:
            pop_in_ok = 0.0
        pop_share_main = pop_in_ok / pop_in if pop_in > 0 else float('nan')
        say(f"    {w[inside_main].sum():,.0f} residents on the study area's streets; GHS-POP: {pop_in:,.0f} live in "
            f"the study area, {pop_share_main:.1%} of them within {pop_max_m:.0f} m of a street")

    say("    amenities ...")
    pois = cs._read_any(sp)
    if pois.crs is None:
        pois = pois.set_crs('EPSG:4326')
    pois = pois.to_crs(crs)
    cols = set(map(str, pois.columns))
    gnames = list(GROUPS)
    tree = cKDTree(xy)
    feat_group, feat_ptr, feat_nodes, counts = [], [0], [], {}
    geoms = pois.geometry.values
    for gi, gname in enumerate(gnames):
        m = np.zeros(len(pois), bool)
        for key, vals in GROUPS[gname].items():
            if key in cols:
                m |= pois[key].isin(vals).to_numpy()
        found = snapped = 0
        for k in np.flatnonzero(m):
            pts = access_points(geoms[k], gname in AREA_GROUPS, edge_step_m)
            found += 1
            if len(pts) == 0:
                continue
            d, idx = tree.query(pts, distance_upper_bound=max_snap_m)
            nodes = np.unique(idx[np.isfinite(d)])
            if nodes.size == 0:
                continue
            snapped += 1
            feat_group.append(gi)
            feat_nodes.extend(nodes.tolist())
            feat_ptr.append(len(feat_nodes))
        counts[gname] = (found, snapped)
    feat_group = np.asarray(feat_group, np.int16)
    feat_ptr = np.asarray(feat_ptr, np.int64)
    feat_nodes = np.asarray(feat_nodes, np.int32)

    say(f"    routing {len(gnames)} amenity groups ...")
    dist = np.full((len(gnames), N), np.inf, np.float32)
    for gi in range(len(gnames)):
        sel = np.flatnonzero(feat_group == gi)
        if sel.size:
            src = np.unique(np.concatenate([feat_nodes[feat_ptr[f]:feat_ptr[f + 1]] for f in sel]))
            dist[gi] = dijkstra(g.A, directed=False, indices=src, min_only=True)

    Au = coo_matrix(g.A)
    up = Au.row < Au.col
    meta = dict(
        place=place, city=place.split(',')[0].strip(), country=place.split(',')[-1].strip(), nodes=int(N),
        raw_nodes=int(g.n_nodes_raw), raw_components=int(g.n_components_raw), nodes_admin=int(inside_admin.sum()),
        nodes_uc=int(inside_uc.sum()), nodes_main=int(inside_main.sum()),
        uc_id=(None if 'uc_id' not in bnd.columns or pd.isna(bnd['uc_id'].iloc[0]) else str(bnd['uc_id'].iloc[0])),
        uc_name=(None if 'uc_name' not in bnd.columns or pd.isna(bnd['uc_name'].iloc[0])
                 else str(bnd['uc_name'].iloc[0])),
        has_uc=bool(has_uc), has_admin=bool(has_admin),
        area_km2={k: (None if pd.isna(a) else float(a)) for k, a in area.items()},
        extent_kind=str(bnd['extent_kind'].iloc[0]) if 'extent_kind' in bnd.columns else '',
        pop_assigned_share=pop_share, pop_study_area_raster=(pop_in if pop_raster else None),
        pop_assigned_share_study_area=(pop_share_main if pop_raster else None),
        features={k: list(v) for k, v in counts.items()}, max_snap_m=max_snap_m, edge_step_m=edge_step_m,
        processed_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'), **(extra_meta or {}))
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(out, coords=xy, a_row=Au.row[up].astype(np.int32), a_col=Au.col[up].astype(np.int32),
                        a_len=Au.data[up].astype(np.float32), inside_admin=inside_admin, inside_uc=inside_uc,
                        inside_main=inside_main, pop=pop, groups=np.array(gnames), dist=dist,
                        feat_group=feat_group, feat_ptr=feat_ptr, feat_nodes=feat_nodes,
                        crs=np.array(str(crs.to_wkt()) if hasattr(crs, 'to_wkt') else str(crs)),
                        meta=np.array(json.dumps(meta)))
    say(f"    saved {out} ({time.time() - t0:.0f} s)")
    return out


# ---------------------------------------------------------------------------
# 5. The measures
# ---------------------------------------------------------------------------
class City:
    """A processed city: street graph, boundary, residents, walking distances and amenities."""

    def __init__(self, path):
        f = np.load(path, allow_pickle=False)
        self.path = path
        self.meta = json.loads(str(f['meta']))
        self.place, self.city = self.meta['place'], self.meta['city']
        self.coords = f['coords']
        N = self.coords.shape[0]
        r, c, d = f['a_row'], f['a_col'], f['a_len'].astype(float)
        self.A = coo_matrix((np.r_[d, d], (np.r_[r, c], np.r_[c, r])), shape=(N, N)).tocsr()
        self.inside = {'admin': f['inside_admin'], 'uc': f['inside_uc'], 'main': f['inside_main']}
        self.pop = f['pop'].astype(float) if f['pop'].size else None
        self.groups = [str(x) for x in f['groups']]
        self.gidx = {gname: i for i, gname in enumerate(self.groups)}
        self.dist = f['dist']
        self.feat_group, self.feat_ptr, self.feat_nodes = f['feat_group'], f['feat_ptr'], f['feat_nodes']
        self.crs = str(f['crs'])

    def class_dist(self, basket):
        """Meters from every intersection to the nearest amenity of each need (needs x intersections; inf if there
        is none)."""
        classes = BASKETS[basket] if isinstance(basket, str) else basket
        out = np.empty((len(classes), self.coords.shape[0]))
        for i, groups in enumerate(classes.values()):
            idx = [self.gidx[gname] for gname in groups if gname in self.gidx]
            out[i] = self.dist[idx].min(axis=0) if idx else np.inf
        return list(classes), out

    def weights(self, kind, boundary):
        """Residents (or ones) of every intersection inside a boundary, and the mask of these intersections."""
        active = self.inside[boundary].copy()
        if boundary == 'uc' and not self.meta.get('has_uc', True):
            active[:] = False
        if kind == 'pop' and self.pop is not None:
            return self.pop * active, active, 'residents'
        return active.astype(float), active, 'nodes'

    def basket_features(self, basket):
        """The amenities of a list of needs, and the need of each."""
        classes = BASKETS[basket] if isinstance(basket, str) else basket
        g2c = {self.gidx[gname]: ci for ci, groups in enumerate(classes.values()) for gname in groups
               if gname in self.gidx}
        f_idx = np.flatnonzero(np.isin(self.feat_group, list(g2c)))
        return f_idx, np.array([g2c[int(self.feat_group[f])] for f in f_idx], int)

    def stub_graph(self):
        """The street network in the form that connector_sites.py expects."""
        return cs.StreetGraph(coords=self.coords, A=self.A, n_nodes_raw=self.meta.get('raw_nodes', 0),
                              n_components_raw=self.meta.get('raw_components', 0), lcc_node_share=1.0,
                              lcc_length_share=1.0)


def _measures(A, m_min, w, minutes, target, curve=False, tau_step=0.25):
    """Coverage, largest area, t95 and the quantiles of the walk, and with curve=True also the critical time."""
    W = w.sum()
    if W <= 0:
        return {}
    occ = m_min <= minutes
    cov = w[occ].sum() / W
    lcc = cs.largest_cluster(A, occ, w) / W
    res = dict(coverage=cov, largest_cluster=lcc, fragmentation=(1 - lcc / cov) if cov > 0 else np.nan,
               t_target_min=cs.exact_t_target(A, m_min, w, target),
               q_target_min=cs.weighted_quantile(m_min, w, target),
               median_min=cs.weighted_quantile(m_min, w, 0.5), p25_min=cs.weighted_quantile(m_min, w, 0.25),
               p75_min=cs.weighted_quantile(m_min, w, 0.75))
    if curve:
        fin = m_min[np.isfinite(m_min) & (w > 0)]
        tt = res['t_target_min']
        hi = float(min(fin.max() if fin.size else 60, max(3 * (tt if np.isfinite(tt) else 60), 60), 240))
        c = cs.percolation_curve(A, m_min, w, np.arange(0, hi + tau_step, tau_step))
        res['tau_c_min'] = float(c.tau_min[c.chi.idxmax()]) if c.chi.max() > 0 else np.nan
        res['_curve'] = c
    return res


def aggregate(cd, how):
    """One distance per intersection from the distances to the needs.
    'max'   all needs are required, so the farthest one counts (the definition of the paper)
    'mean'  average over the needs
    'k6'    the sixth nearest need, so one of the seven needs may be missing"""
    if how == 'max':
        return cd.max(axis=0)
    if how == 'mean':
        return cd.mean(axis=0)
    if how.startswith('k'):
        k = min(int(how[1:]), cd.shape[0])
        return np.sort(cd, axis=0)[k - 1]
    raise ValueError(how)


QUALITY_KEYS = ('osm_building_km2', 'osm_buildings', 'osm_snapshot', 'region')   # copied from the file of the city


def evaluate(city: City, config=None, curve=False):
    """All measures of one city with one setting (a dictionary with keys of MAIN)."""
    cfg = {**MAIN, **(config or {})}
    names, cd = city.class_dist(cfg['basket'])
    w, active, wkind = city.weights(cfg['weight'], cfg['boundary'])
    to_min = 60.0 / (1000.0 * cfg['speed_kmh'])
    agg = aggregate(cd, cfg['agg'])
    m_min = np.where(active, agg * to_min, np.inf)
    res = dict(place=city.place, city=city.city, country=city.meta.get('country', ''),
               uc_id=city.meta.get('uc_id'), uc_name=city.meta.get('uc_name'), weight_kind=wkind,
               **{k: cfg[k] for k in MAIN}, nodes_active=int(active.sum()), weight_total=float(w.sum()))
    ek = str(city.meta.get('extent_kind', ''))
    res['boundary_ok'] = cfg['boundary'] == 'main' or (
        'too large' not in ek and city.meta.get('has_admin' if cfg['boundary'] == 'admin' else 'has_uc', True))
    missing = [n for n, row in zip(names, cd) if not np.isfinite(row[active]).any()]
    res['missing_classes'] = '; '.join(missing)
    res['complete'] = not missing
    res.update({k: v for k, v in _measures(city.A, m_min, w, cfg['minutes'], cfg['target'], curve).items()})
    # which need is the farthest where the walk is longer than 15 minutes (share of the residents without access)
    out = active & (m_min > cfg['minutes'])
    if out.any() and w[out].sum() > 0:
        bind = np.argmax(cd, axis=0)
        for i, n in enumerate(names):
            res[f'binding:{n}'] = float(w[out & (bind == i)].sum() / w[out].sum())
    # density of the amenities inside the boundary
    bkey = cfg['boundary']
    a_km2 = (city.meta.get('area_km2') or {}).get(bkey)
    f_idx, _ = city.basket_features(cfg['basket'])
    first = city.feat_nodes[city.feat_ptr[f_idx]] if f_idx.size else np.zeros(0, int)
    n_in = int(city.inside[bkey][first].sum()) if first.size else 0
    res['amenities_inside'] = n_in
    res['area_km2'] = a_km2
    res['amenity_density_km2'] = n_in / a_km2 if a_km2 else np.nan
    res['pop_density_km2'] = (float(w.sum()) / a_km2) if (a_km2 and wkind == 'residents') else np.nan
    for k in QUALITY_KEYS:
        if k in city.meta:
            res[k] = city.meta[k]
    return res


# Every city has its own result files (Results/per_city/<table>/<city>.csv), so many workers can write at the same
# time. combine_results() joins them to Results/<table>.csv.
PER_CITY = os.path.join(RESULTS, 'per_city')
TABLES = {'city_metrics': 'city_metrics.csv', 'null_labels': 'null_metrics.csv',
          'null_relocate': 'null_metrics_relocate.csv', 'null_relocate_pop': 'null_metrics_relocate_pop.csv',
          'thinning': 'thinning_metrics.csv'}


def per_city_csv(table, place):
    return os.path.join(PER_CITY, table, f'{place}.csv')


def combine_results(tables=None, out_dir=RESULTS, per_city=None):
    """Joins the files of the cities to one table, for example Results/city_metrics.csv."""
    import glob
    per_city = per_city or os.path.join(out_dir, 'per_city')
    out = {}
    for t in tables or TABLES:
        files = sorted(glob.glob(os.path.join(per_city, t, '*.csv')))
        if not files:
            continue
        parts = []
        for f in files:
            try:
                parts.append(pd.read_csv(f))
            except Exception:                      # an empty or half-written file is left out
                pass
        if parts:
            df = pd.concat(parts, ignore_index=True)
            df.to_csv(os.path.join(out_dir, TABLES[t]), index=False)
            out[t] = len(df)
    return out


def city_metrics(place, variants=None, out_csv=None, processed=PROCESSED, overwrite=False, save_curve=True):
    """The measures of one city with the main settings (also its percolation curve) and with the other settings.
    Written to Results/per_city/city_metrics/<city>.csv, or to one shared table if out_csv is given."""
    variants = VARIANTS if variants is None else variants
    out_csv = out_csv or per_city_csv('city_metrics', place)
    os.makedirs(os.path.dirname(out_csv) or '.', exist_ok=True)
    done = set()
    if os.path.exists(out_csv) and not overwrite:
        prev = pd.read_csv(out_csv, usecols=['place', 'variant'])
        done = set(prev.variant[prev.place == place])
    todo = [(lab, cfg) for lab, cfg in variants if lab not in done]
    if not todo:
        return None
    city = City(npz_path(place, processed))
    rows = []
    for lab, cfg in todo:
        r = evaluate(city, cfg, curve=(lab == 'main'))
        c = r.pop('_curve', None)
        if c is not None and save_curve:
            os.makedirs(os.path.join(RESULTS, 'curves'), exist_ok=True)
            c.to_csv(os.path.join(RESULTS, 'curves', f'{place}.csv'), index=False)
        rows.append({'variant': lab, **r})
    df = pd.DataFrame(rows)
    if os.path.exists(out_csv):
        df = pd.concat([pd.read_csv(out_csv), df], ignore_index=True)
        if overwrite:
            df = df.drop_duplicates(['place', 'variant'], keep='last')
    tmp = out_csv + '.tmp'
    df.to_csv(tmp, index=False)
    os.replace(tmp, out_csv)
    return df[df.place == place]


def run_all(places=None, pop_raster=None, boundary_dir='Boundaries', **kw):
    """Processes and measures every city with downloaded data. Finished cities are skipped."""
    if places is None:
        places = sorted(f[:-4] for f in os.listdir(boundary_dir) if f.endswith('.pkl'))
    log = os.path.join(RESULTS, 'run_log.csv')
    os.makedirs(RESULTS, exist_ok=True)
    for i, p in enumerate(places, 1):
        t0 = time.time()
        print(f"[{i}/{len(places)}] {p}")
        try:
            process_city(p, boundary_dir=boundary_dir, pop_raster=pop_raster, **kw)
            city_metrics(p)
            status = 'ok'
        except Exception as e:
            status = f'{type(e).__name__}: {str(e)[:200]}'
            print(f"    FAILED: {status}")
        pd.DataFrame([dict(place=p, status=status, seconds=round(time.time() - t0, 1),
                           utc=datetime.now(timezone.utc).isoformat(timespec='seconds'))]).to_csv(
            log, mode='a', header=not os.path.exists(log), index=False)


# ---------------------------------------------------------------------------
# 6. Null models, and the test with deleted amenities
# ---------------------------------------------------------------------------
NULL_CSV = {'labels': os.path.join(RESULTS, 'null_metrics.csv'),
            'relocate': os.path.join(RESULTS, 'null_metrics_relocate.csv'),
            'relocate_pop': os.path.join(RESULTS, 'null_metrics_relocate_pop.csv')}


def _entry_nodes(city, f):
    """The intersections from which amenity f can be entered."""
    return city.feat_nodes[city.feat_ptr[f]:city.feat_ptr[f + 1]]


def _measures_from_sources(city, cfg, sources, active, w):
    """The measures when the amenities of need c are at the intersections sources[c]."""
    cd = np.full((len(sources), city.coords.shape[0]), np.inf)
    for c, src in enumerate(sources):
        if len(src):
            cd[c] = dijkstra(city.A, directed=False, indices=np.unique(src), min_only=True)
    to_min = 60.0 / (1000.0 * cfg['speed_kmh'])
    m_min = np.where(active, aggregate(cd, cfg['agg']) * to_min, np.inf)
    return _measures(city.A, m_min, w, cfg['minutes'], cfg['target'])


def _done(out_csv, place, keys):
    """The rows of a city that a result file has already."""
    if not os.path.exists(out_csv):
        return set()
    prev = pd.read_csv(out_csv, usecols=['place'] + keys)
    prev = prev[prev.place == place]
    return set(map(tuple, prev[keys].to_numpy().tolist()))


def null_model(place, n_iter=100, kind='labels', config=None, seed=0, out_csv=None, processed=PROCESSED):
    # written to Results/per_city/null_<kind>/<place>.csv unless out_csv is given
    """Random versions of a city. The number of amenities of every need stays the same.
      'labels'        the needs are shuffled among the sites of the amenities, so the sites stay the same
      'relocate'      every amenity of the study area moves to a random intersection of the study area
      'relocate_pop'  as 'relocate', but an intersection is drawn in proportion to its residents"""
    cfg = {**MAIN, **(config or {})}
    out_csv = out_csv or per_city_csv(f'null_{kind}', place)
    os.makedirs(os.path.dirname(out_csv) or '.', exist_ok=True)
    done = _done(out_csv, place, ['iter'])
    if len(done) >= n_iter:
        return None
    city = City(npz_path(place, processed))
    names, _ = city.class_dist(cfg['basket'])
    f_idx, labels = city.basket_features(cfg['basket'])
    w, active, _ = city.weights(cfg['weight'], cfg['boundary'])
    first = city.feat_nodes[city.feat_ptr[f_idx]] if f_idx.size else np.zeros(0, int)
    inside = active[first] if f_idx.size else np.zeros(0, bool)
    act_nodes = np.flatnonzero(active)
    p = None
    if kind == 'relocate_pop' and w[act_nodes].sum() > 0:
        p = w[act_nodes] / w[act_nodes].sum()
    rng = np.random.default_rng(seed + {'labels': 0, 'relocate': 1, 'relocate_pop': 2}[kind])
    rows = []
    for it in range(1, n_iter + 1):
        if kind == 'labels':                       # drawn also for finished iterations, so a restart
            perm = rng.permutation(labels)         # goes on with the same random numbers
        else:
            moved = rng.choice(act_nodes, size=int(inside.sum()), p=p) if act_nodes.size else np.zeros(0, int)
        if (it,) in done:
            continue
        if kind == 'labels':
            sources = [np.concatenate([_entry_nodes(city, f) for f in f_idx[perm == c]] or [np.zeros(0, int)])
                       for c in range(len(names))]
        else:
            lab_in, lab_out = labels[inside], labels[~inside]
            out_idx = f_idx[~inside]
            sources = [np.concatenate([moved[lab_in == c]] +
                                      [_entry_nodes(city, f) for f in out_idx[lab_out == c]])
                       for c in range(len(names))]
        rows.append(dict(place=place, null=kind, iter=it, **_measures_from_sources(city, cfg, sources, active, w)))
        if len(rows) == 10 or it == n_iter:
            pd.DataFrame(rows).to_csv(out_csv, mode='a', header=not os.path.exists(out_csv), index=False)
            rows = []
    return pd.read_csv(out_csv).query('place == @place')


def thinning(place, fracs=(0.1, 0.2, 0.3), reps=10, config=None, seed=0, out_csv=None, processed=PROCESSED):
    """The measures after a random share of the amenities is deleted: how much would the results change if
    OpenStreetMap missed these amenities? Written to Results/per_city/thinning/<city>.csv unless out_csv is given."""
    cfg = {**MAIN, **(config or {})}
    out_csv = out_csv or per_city_csv('thinning', place)
    os.makedirs(os.path.dirname(out_csv) or '.', exist_ok=True)
    done = _done(out_csv, place, ['frac', 'rep'])
    if len(done) >= len(fracs) * reps:
        return None
    city = City(npz_path(place, processed))
    names, _ = city.class_dist(cfg['basket'])
    f_idx, labels = city.basket_features(cfg['basket'])
    w, active, _ = city.weights(cfg['weight'], cfg['boundary'])
    rng = np.random.default_rng(seed + 10)
    rows = []
    for frac in fracs:
        for rep in range(1, reps + 1):
            keep = rng.random(f_idx.size) >= frac
            if (float(frac), rep) in {(float(a), b) for a, b in done}:
                continue
            sources = [np.concatenate([_entry_nodes(city, f) for f in f_idx[keep & (labels == c)]] or
                                      [np.zeros(0, int)]) for c in range(len(names))]
            rows.append(dict(place=place, frac=frac, rep=rep,
                             **_measures_from_sources(city, cfg, sources, active, w)))
    if rows:
        pd.DataFrame(rows).to_csv(out_csv, mode='a', header=not os.path.exists(out_csv), index=False)
    return pd.read_csv(out_csv).query('place == @place')


# ---------------------------------------------------------------------------
# 7. Placement of new amenities
# ---------------------------------------------------------------------------
_trapz = getattr(np, 'trapezoid', None) or np.trapz
EFFORT_POINTS = {'+10%': 0.1, '+20%': 0.2, '+50%': 0.5, '+100%': 1.0}   # added / existing amenities


def curve_measures(df, existing, target=0.95, f_max=0.5, window=0.02, grid_step=0.0025):
    """Numbers that describe the curve of one rule. The effort is f = added / (existing + added), so f = 1/11 means
    10% more amenities and f = 1/2 means twice as many amenities.
      share_start                  residents in the largest area before any addition (share)
      share_at_+10% ...            the same after adding 10%, 20%, 50% and 100% of the existing amenities
      effort_to_target             effort at which the target (95%) is reached; added_per_existing is D95
      auc_to_doubling              mean share over the efforts from 0 to f_max
      max_slope, f_at_max_slope    steepest rise of the share, over windows of width `window`
    After the target, the last value of the curve is kept. A run that stopped earlier gives no value beyond its
    end."""
    df = df.sort_values('step')
    a = df.services_cum.to_numpy(float)
    y = df.lcc_frac.to_numpy(float)
    out = dict(share_start=float(y[0]), existing_amenities=int(existing))
    if existing <= 0 or len(df) < 2:
        return out
    f = a / (existing + a)
    reached = bool((y >= target).any())
    f_end, y_end = f[-1], y[-1]

    def y_at(x):
        x = np.atleast_1d(np.asarray(x, float))
        v = np.interp(x, f, y)
        return np.where(x <= f_end + 1e-12, v, y_end if reached else np.nan)

    for lab, r in EFFORT_POINTS.items():
        out[f'share_at_{lab}'] = float(y_at(r / (1 + r))[0])
    hit = np.flatnonzero(y >= target)
    out['effort_to_target'] = float(f[hit[0]]) if hit.size else np.nan
    out['added_per_existing'] = float(a[hit[0]] / existing) if hit.size else np.nan
    xs = np.arange(0.0, f_max + grid_step / 2, grid_step)
    ys = y_at(xs)
    out['auc_to_doubling'] = float(_trapz(ys, xs) / f_max) if np.isfinite(ys).all() else np.nan
    upper = min(f_end, f_max)
    x0 = xs[xs + window <= upper + 1e-12]
    if x0.size:
        sl = (y_at(x0 + window) - y_at(x0)) / window
        i = int(np.nanargmax(sl))
        out['max_slope'], out['f_at_max_slope'] = float(sl[i]), float(x0[i])
        out['share_at_max_slope'] = float(y_at(x0[i])[0])
    return out


def run_interventions(place, config=None, strategies=('connector', 'coverage', 'worst', 'random', 'cascade'),
                      grid_m=None, mode='bottleneck', max_services=50000, seed=0, time_limit_s=None,
                      max_candidates=15000, out_root=None, processed=PROCESSED, overwrite=False, verbose=True):
    """Adds amenities with the placement rules until the largest area holds the target share of the residents.
    Writes every step, a summary with the number of added amenities, and the measures of the curves. grid_m=None:
    the candidate sites are on a grid of 500 m, or a coarser one if it has more than `max_candidates` cells."""
    cfg = {**MAIN, **(config or {})}
    city = City(npz_path(place, processed))
    out_dir = os.path.join(out_root or os.path.join(RESULTS, 'Interventions'), city.place)
    summ_path = os.path.join(out_dir, 'strategy_summary.csv')
    if os.path.exists(summ_path) and not overwrite:
        prev = pd.read_csv(summ_path)
        if set(strategies) <= set(prev.strategy):
            if verbose:
                print(f"  {place}: interventions done earlier")
            return prev, pd.read_csv(os.path.join(out_dir, 'strategy_steps.csv'))
    names, cd = city.class_dist(cfg['basket'])
    w, active, wkind = city.weights(cfg['weight'], cfg['boundary'])
    D = cfg['speed_kmh'] * 1000.0 / 60.0 * cfg['minutes']
    os.makedirs(out_dir, exist_ok=True)
    f_idx, _ = city.basket_features(cfg['basket'])
    first = city.feat_nodes[city.feat_ptr[f_idx]] if f_idx.size else np.zeros(0, int)
    existing = int(active[first].sum()) if first.size else 0
    a_km2 = (city.meta.get('area_km2') or {}).get(cfg['boundary'])
    if grid_m is None:
        area = a_km2 if a_km2 else np.prod(np.ptp(city.coords[active], axis=0)) / 1e6
        grid_m = float(max(500.0, np.sqrt(area * 1e6 / max_candidates)))
    model = cs.ConnectorModel(city.stub_graph(), cd, w, D, mode, active=active)
    model.class_names = names
    say = print if verbose else (lambda *a, **k: None)
    say(f"[{place}] largest 15-minute area {model.lcc_frac:.1%}, coverage {model.cov_frac:.1%}, "
        f"{existing:,} existing amenities")
    model.build_candidates(grid_m, verbose=verbose)
    steps = []
    for s in strategies:
        t0 = time.time()
        say(f"  - {s}")
        recs = cs.run_cascade(model, target=cfg['target'], verbose=verbose) if s == 'cascade' else \
            cs.run_greedy(model, s, target=cfg['target'], max_services=max_services, seed=seed, verbose=verbose,
                          lazy=True, time_limit_s=time_limit_s)
        for r in recs:
            r['seconds'] = round(time.time() - t0, 1)
        steps.extend(recs)
    steps = pd.DataFrame(steps)
    steps['effort'] = steps.services_cum / (existing + steps.services_cum) if existing else np.nan
    steps['grid_m'] = grid_m
    steps.to_csv(os.path.join(out_dir, 'strategy_steps.csv'), index=False)
    pop = float(w.sum()) if wkind == 'residents' else np.nan
    rows = []
    for s, df in steps.groupby('strategy', sort=False):
        hit = df[df.lcc_frac >= cfg['target']]
        n = int(hit.services_cum.iloc[0]) if len(hit) else np.nan
        rows.append(dict(
            place=place, strategy=s, reached=len(hit) > 0, services=n,
            sites=int(hit.step.iloc[0]) if len(hit) and s != 'cascade' else np.nan,
            services_per_100k_residents=n / pop * 1e5 if pop and np.isfinite(n) else np.nan,
            services_per_km2=n / a_km2 if a_km2 and np.isfinite(n) else np.nan, final_lcc=float(df.lcc_frac.iloc[-1]),
            seconds=float(df.seconds.iloc[-1]),
            stopped=str(df['stopped'].dropna().iloc[0]) if 'stopped' in df and df['stopped'].notna().any() else '',
            **curve_measures(df, existing, cfg['target'])))
    summ = pd.DataFrame(rows)
    summ.to_csv(summ_path, index=False)
    cs.plot_strategies(steps, cfg['target'], os.path.join(out_dir, 'fig_strategies.png'),
                       f"{city.city}: amenities needed for {cfg['target']:.0%} in one 15-minute area")
    say(summ[['strategy', 'reached', 'services', 'effort_to_target', 'share_at_+10%', 'auc_to_doubling']]
        .to_string(index=False))
    return summ, steps


def compare_strategies(root=os.path.join(RESULTS, 'Interventions'), out_dir=RESULTS, f_max=0.5, plot=True):
    """One table with the measures of all runs, how often each rule needs fewer amenities than each other rule, and a
    figure with the median curve of every rule."""
    summaries, curves = [], {}
    for d in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        sp, st = os.path.join(root, d, 'strategy_summary.csv'), os.path.join(root, d, 'strategy_steps.csv')
        if os.path.exists(sp) and os.path.exists(st):
            summaries.append(pd.read_csv(sp))
            curves[d] = pd.read_csv(st)
    if not summaries:
        print("no intervention results yet")
        return None
    tab = pd.concat(summaries, ignore_index=True)
    tab.to_csv(os.path.join(out_dir, 'strategy_measures.csv'), index=False)
    strats = list(dict.fromkeys(tab.strategy))
    full = tab.groupby('place').strategy.nunique()            # compare only cities with every rule
    full = set(full[full == len(strats)].index)
    if len(full) >= 2:
        tab = tab[tab.place.isin(full)]
        curves = {d: c for d, c in curves.items() if d in full}
    wins = []
    for a in strats:
        for b in strats:
            if a == b:
                continue
            pa = tab[tab.strategy == a].set_index('place')
            pb = tab[tab.strategy == b].set_index('place')
            common = pa.index.intersection(pb.index)
            ea, eb = pa.loc[common, 'effort_to_target'], pb.loc[common, 'effort_to_target']
            both = ea.notna() & eb.notna()
            ua, ub = pa.loc[common, 'auc_to_doubling'], pb.loc[common, 'auc_to_doubling']
            okc = ua.notna() & ub.notna()
            wins.append(dict(strategy=a, versus=b, cities=int(len(common)),
                             cities_both_reached=int(both.sum()),
                             share_less_effort=float((ea[both] < eb[both]).mean()) if both.any() else np.nan,
                             median_effort_ratio=float((ea[both] / eb[both]).median()) if both.any() else np.nan,
                             share_higher_auc=float((ua[okc] > ub[okc]).mean()) if okc.any() else np.nan))
    wins = pd.DataFrame(wins)
    wins.to_csv(os.path.join(out_dir, 'strategy_wins.csv'), index=False)
    if plot:
        _plot_effort_curves(tab, curves, strats, os.path.join(out_dir, 'fig_strategy_effort_curves.png'), f_max)
    return tab, wins


def _plot_effort_curves(tab, curves, strats, path, f_max):
    """Median curve of every rule against the effort, with the quartiles."""
    import matplotlib.pyplot as plt
    xs = np.linspace(0, f_max, 201)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw=dict(width_ratios=[3, 2]))
    for ax in (a1, a2):
        cs._style(ax)
    for s in strats:
        Y = []
        for d, st in curves.items():
            df = st[st.strategy == s].sort_values('step')
            if len(df) < 2 or df.effort.isna().all():
                continue
            reached = bool((df.lcc_frac >= 0.95).any())
            v = np.interp(xs, df.effort, df.lcc_frac)
            v = np.where(xs <= df.effort.iloc[-1], v, df.lcc_frac.iloc[-1] if reached else np.nan)
            Y.append(v)
        if not Y:
            continue
        Y = np.array(Y)
        c = cs.SERIES.get(s, cs.INK2)
        a1.plot(xs, np.nanmedian(Y, 0), color=c, lw=2, label=f'{s} (n={len(Y)})')
        a1.fill_between(xs, np.nanpercentile(Y, 25, 0), np.nanpercentile(Y, 75, 0), color=c, alpha=0.15, lw=0)
    for r, lab in ((0.1, '+10%'), (0.5, '+50%'), (1.0, '×2')):
        a1.axvline(r / (1 + r), color=cs.GRID, lw=1)
        a1.text(r / (1 + r), 0.02, lab, color=cs.INK2, fontsize=8, ha='center')
    a1.axhline(0.95, color=cs.INK2, lw=1, ls=':')
    a1.set_xlabel('Effort: added / (existing + added) amenities')
    a1.set_ylabel('Share of residents in the largest 15-minute area')
    a1.set_ylim(0, 1.02)
    a1.legend(frameon=False, fontsize=8, loc='upper left')
    a1.set_title('Median across cities (shaded: middle 50%)', loc='left', fontsize=11)
    data = [tab[tab.strategy == s].effort_to_target.dropna().to_numpy() for s in strats]
    a2.boxplot(data, showfliers=False)
    for i, (s, dd) in enumerate(zip(strats, data), 1):
        a2.scatter(np.full(dd.size, i) + np.random.default_rng(i).uniform(-0.15, 0.15, dd.size), dd, s=6,
                   color=cs.SERIES.get(s, cs.INK2), alpha=0.6, lw=0)
    a2.set_xticks(range(1, len(strats) + 1))
    a2.set_xticklabels(strats, rotation=30, fontsize=9)
    a2.set_ylabel('Effort to reach 95%')
    a2.set_title('Effort to target, per city', loc='left', fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 8. Summary of the robustness checks
# ---------------------------------------------------------------------------
SENS_MEASURES = ('median_min', 'largest_cluster', 'coverage', 't_target_min', 'fragmentation')


def sensitivity_summary(out_dir=RESULTS, measures=SENS_MEASURES, plot=True):
    """Three tables and a figure: how much every other setting changes the ranking of the cities and the values, the
    same for deleted amenities, and the place of every city among its random versions."""
    import warnings
    from scipy.stats import spearmanr
    warnings.filterwarnings('ignore', message='An input array is constant')
    out = {}
    if os.path.isdir(os.path.join(out_dir, 'per_city')):
        combine_results(out_dir=out_dir)
    mp = os.path.join(out_dir, 'city_metrics.csv')
    if os.path.exists(mp):
        m = pd.read_csv(mp)
        if 'boundary_ok' in m:
            m = m[m.boundary_ok.astype(bool)]
        base = m[m.variant == 'main'].set_index('place')
        rows = []
        for v, df in m.groupby('variant', sort=False):
            if v == 'main':
                continue
            df = df.set_index('place')
            for meas in measures:
                if meas not in df:
                    continue
                j = base[[meas]].join(df[[meas]], rsuffix='_v').replace([np.inf, -np.inf], np.nan).dropna()
                if len(j) < 5:
                    continue
                rho = spearmanr(j[meas], j[meas + '_v'])[0]
                rows.append(dict(variant=v, measure=meas, cities=len(j), rank_correlation_with_main=rho,
                                 median_change=float((j[meas + '_v'] - j[meas]).median())))
        out['rank'] = pd.DataFrame(rows)
        out['rank'].to_csv(os.path.join(out_dir, 'sensitivity_rank_stability.csv'), index=False)
        if plot and len(out['rank']):
            _heatmap(out['rank'], os.path.join(out_dir, 'fig_sensitivity_rank_stability.png'))
        tp = os.path.join(out_dir, 'thinning_metrics.csv')
        if os.path.exists(tp):
            t = pd.read_csv(tp)
            rows = []
            for frac, df in t.groupby('frac'):
                med = df.groupby('place')[list(measures)].median()
                for meas in measures:
                    j = base[[meas]].join(med[[meas]], rsuffix='_t').replace([np.inf, -np.inf], np.nan).dropna()
                    if len(j) >= 5:
                        rows.append(dict(frac_deleted=frac, measure=meas, cities=len(j),
                                         rank_correlation_with_main=spearmanr(j[meas], j[meas + '_t'])[0],
                                         median_change=float((j[meas + '_t'] - j[meas]).median())))
            out['thinning'] = pd.DataFrame(rows)
            out['thinning'].to_csv(os.path.join(out_dir, 'sensitivity_thinning.csv'), index=False)
        rows = []
        for kind, p in NULL_CSV.items():
            if not os.path.exists(p):
                continue
            nl = pd.read_csv(p)
            for place, df in nl.groupby('place'):
                if place not in base.index:
                    continue
                for meas in ('median_min', 'largest_cluster', 'coverage'):
                    real, sim = base.loc[place, meas], df[meas].replace([np.inf, -np.inf], np.nan).dropna()
                    if not len(sim) or not np.isfinite(real):
                        continue
                    better = (sim > real).mean() if meas == 'median_min' else (sim < real).mean()
                    rows.append(dict(place=place, null=kind, measure=meas, real=real, null_median=sim.median(),
                                     share_of_nulls_worse_than_real=float(better), n_null=len(sim)))
        out['null'] = pd.DataFrame(rows)
        out['null'].to_csv(os.path.join(out_dir, 'null_vs_real.csv'), index=False)
    return out


def _heatmap(rank, path):
    """Rank correlations of all settings with the main one."""
    import matplotlib.pyplot as plt
    piv = rank.pivot(index='variant', columns='measure', values='rank_correlation_with_main')
    fig, ax = plt.subplots(figsize=(1.4 * piv.shape[1] + 3, 0.32 * piv.shape[0] + 1.5))
    im = ax.imshow(piv.to_numpy(float), cmap='viridis', vmin=0, vmax=1, aspect='auto')
    ax.set_xticks(range(piv.shape[1]))
    ax.set_xticklabels(piv.columns, rotation=30, ha='right', fontsize=9)
    ax.set_yticks(range(piv.shape[0]))
    ax.set_yticklabels(piv.index, fontsize=8)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7, color='white' if v < 0.6 else 'black')
    fig.colorbar(im, ax=ax, label='Rank correlation with the main setting')
    ax.set_title('How much each choice reorders cities', loc='left', fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 9. A look at the study area of one city
# ---------------------------------------------------------------------------
def refresh_study_area(place, boundary_dir='Study_areas', processed=PROCESSED):
    """Marks again which intersections are in the study area, from the saved boundaries. If something changed, the
    measures of the city are deleted, so they are computed again. Returns True in this case."""
    path = npz_path(place, processed)
    with np.load(path, allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    bnd = pd.read_pickle(os.path.join(boundary_dir, f'{place}.pkl')).to_crs(str(data['crs']))
    geom = dict(zip(list(bnd['role']), bnd.geometry.values))
    if geom.get('main') is None:
        return False
    new = contains_xy(geom['main'], data['coords'])
    if np.array_equal(new, data['inside_main']):
        return False
    data['inside_main'] = new
    meta = json.loads(str(data['meta']))
    meta['nodes_main'] = int(new.sum())
    data['meta'] = np.array(json.dumps(meta))
    np.savez_compressed(path, **data)
    import glob
    for f in glob.glob(os.path.join(glob.escape(PER_CITY), '*', glob.escape(place) + '.csv')) + \
            [os.path.join(RESULTS, 'curves', f'{place}.csv')]:
        if os.path.exists(f):
            os.remove(f)
    return True


def plot_study_area(place, processed=PROCESSED, path=None, show=True):
    """Map of the intersections inside and outside the boundaries, to check a city by eye."""
    import matplotlib
    if not show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    city = City(npz_path(place, processed))
    xy, ins = city.coords, city.inside
    fig, ax = plt.subplots(figsize=(9, 9))
    s = float(np.clip(3e4 / len(xy), 0.2, 4))
    m, a = ins['main'], ins['admin']
    for mask, col, lab in ((~m & ~a, '#d6d5cf', 'buffer only (routed, not measured)'),
                           (a & ~m, '#eda100', 'city limits outside the study area'),
                           (m & ~a, '#7fb0ea', 'study area' + (' outside city limits' if a.any() else '')),
                           (m & a, '#184a8c', 'study area inside city limits')):
        if not mask.any() and col != '#7fb0ea':
            continue
        ax.scatter(xy[mask, 0], xy[mask, 1], s=s, c=col, lw=0, label=f'{lab} ({mask.sum():,})', rasterized=True)
    ax.set_aspect('equal')
    ax.set_axis_off()
    ax.legend(markerscale=6, frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    ax.set_title(f"{city.place}: study area check", loc='left')
    path = path or os.path.join(RESULTS, f'study_area_{city.place}.png')
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches='tight')
    if show:
        plt.show()
    plt.close(fig)
    return path


if __name__ == '__main__':
    if 'ipykernel' in sys.modules:
        print("minuteness loaded. Start with: process_city('Dallas, USA', pop_raster=...) then city_metrics(...)")
    else:
        import argparse
        ap = argparse.ArgumentParser(description='Process and measure every downloaded city.')
        ap.add_argument('--pop-raster', default=None)
        ap.add_argument('--places', nargs='*', default=None)
        ap.add_argument('--null', type=int, default=0, help='also run this many null-model shuffles per city')
        a = ap.parse_args()
        run_all(a.places, a.pop_raster)
        if a.null:
            for p in (a.places or sorted(f[:-4] for f in os.listdir(PROCESSED) if f.endswith('.npz'))):
                null_model(p, a.null)
