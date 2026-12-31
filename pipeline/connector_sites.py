#!/usr/bin/env python3
"""
connector_sites.py - street graph, percolation measures, and the rules that place new amenities.

For one city, this file
    1. builds the walking graph from the streets and keeps its largest connected component,
    2. attaches the amenities to the graph and computes the walking distance to the nearest amenity of every need,
    3. computes the percolation curve: the share of the residents in the largest area, the coverage, the
       susceptibility chi, whose peak gives the critical time tau_c, and the exact t95,
    4. adds amenities one site at a time until the largest 15-minute area holds 95% of the residents.

The five rules
    connector   the site where the largest area grows most per added amenity
    coverage    the site where most residents get access per added amenity
    worst       the intersection with the longest walk
    random      a random intersection without access
    cascade     worst-first with a minimum distance between new sites, on grids of 2 km, 1 km, 500 m and finer

A new site gets every need that is more than 15 minutes away, and its cost is the number of these needs
(mode='bottleneck'). With mode='bundle', every new site gets all needs.

The connector and the coverage rule give the same result as if every candidate site were evaluated again after every
step. This would be slow, so only the candidates near the last site are evaluated again (class _LazyEvaluations).

In the paper, these functions are called by minuteness.run_interventions. The file can also be used alone, with one
file of streets and one of amenities:

    python connector_sites.py --city Dallas
"""

import argparse
import difflib
import json
import os
import sys
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

# A candidate site must bring at least one new resident within 15 minutes of every need. This is the rule in the
# paper. With ALLOW_BRIDGES = True (or run_greedy(..., bridges=True)), the connector can also choose a site that
# brings no new resident but joins two areas. Such a site matters when the last gaps are streets without residents
# (Appendix H).
ALLOW_BRIDGES = False

# ---------------------------------------------------------------------------
# Amenity classes for using this file alone. The seven needs of the paper are defined in minuteness.py.
# ---------------------------------------------------------------------------
AMENITY_CLASSES = {
    'Sustenance': ['bar', 'bar;restaurant', 'biergarten', 'cafe', 'cafe;restaurant', 'candies', 'deli',
                   'fast_food', 'food_court', 'ice_cream', 'pastries', 'pub', 'restaurant'],
    'Education': ['beauty_school', 'college', 'dancing_school', 'dojo', 'driving_school', 'kindergarten',
                  'language_school', 'library', 'music_school', 'prep_school', 'research_institute',
                  'sailing_school', 'school', 'school primary education', 'training', 'university'],
    'Transportation': ['bicycle_parking', 'bicycle_rental', 'bicycle_rental;left_luggage',
                       'bicycle_repair_station', 'bus_station', 'car_rental', 'car_sharing', 'car_wash',
                       'charging_station', 'ferry_terminal', 'flight_attendant', 'fuel', 'motorcycle_parking',
                       'motorcycle_rental', 'parking', 'parking_entrance', 'parking_space',
                       'restaurant;bicycle_parking', 'signs', 'taxi', 'ticket_booth', 'traffic_park',
                       'vehicle_inspection'],
    'Financial': ['atm', 'bank', 'bank;atm;coworking_space', 'bureau_de_change', 'money_transfer',
                  'stock_exchange'],
    'Healthcare': ['Centro de Oftalmología', 'clinic', 'dentist', 'disused:doctors', 'doctors', 'healthcare',
                   'hospital', 'nursing_home', 'pharmacy', 'social_facility', 'therapist', 'veterinary'],
    'Entertainment': ['arts_centre', 'brothel', 'casino', 'cinema', 'community_centre', 'conference_center',
                      'conference_centre', 'event_venue', 'events_venue', 'exhibition_centre',
                      'exhibition_hall', 'fountain', 'gambling', 'garden', 'hackerspace', 'hackspace',
                      'lan_gaming_centre', 'love_hotel', 'nightclub', 'planetarium', 'shelter', 'shower',
                      'smoking_area', 'social_centre', 'stripclub', 'studio', 'theatre'],
    'Public_Service': ['courthouse', 'fire_station', 'letter_box', 'office', 'police', 'post_box',
                       'post_depot', 'post_office', 'prison', 'public_bookcase', 'public_building', 'union'],
}
CLASS_NAMES = list(AMENITY_CLASSES)


# ---------------------------------------------------------------------------
# 1. Reading streets and amenities
# ---------------------------------------------------------------------------
_EXTS = ('.pkl', '.pickle', '.geojson', '.gpkg', '.shp', '.parquet')
_SKIP_EXTS = ('.csv', '.txt', '.json', '.xlsx', '.ipynb', '.png', '.md')


def _city_base(filename: str) -> str:
    """'Dallas, USA.pkl' -> 'Dallas'"""
    name = filename
    for e in _EXTS:
        if name.lower().endswith(e):
            name = name[:-len(e)]
            break
    return name.split(',')[0].strip()


def _street_variants(base: str):
    """Possible names of the street file of a city."""
    return [base, base.replace(' ', '_'), f"{base}.pkl", f"{base.replace(' ', '_')}.pkl",
            f"{base}, USA", f"{base}, USA.pkl"]


def _listdir(d):
    """Names of the data files in a folder."""
    if not os.path.isdir(d):
        raise FileNotFoundError(f"Folder '{d}' not found (working directory is {os.getcwd()}). "
                                f"Run from the folder that contains it, or pass the full path.")
    return sorted(f for f in os.listdir(d) if not f.startswith('.') and not f.lower().endswith(_SKIP_EXTS))


def list_cities(street_dir='Street', spatial_dir='Spatial', show=True) -> pd.DataFrame:
    """Every amenity file and the street file of the same city (None if there is none)."""
    spatial_files, street_files = _listdir(spatial_dir), _listdir(street_dir)
    street_lower = {s.lower(): s for s in street_files}
    rows = []
    for sp in spatial_files:
        base = _city_base(sp)
        st = next((street_lower[v.lower()] for v in _street_variants(base) if v.lower() in street_lower), None)
        rows.append(dict(city=base, spatial_file=sp, street_file=st))
    df = pd.DataFrame(rows, columns=['city', 'spatial_file', 'street_file'])
    if show:
        print(f"{len(df)} amenity files, {df.street_file.notna().sum()} matched to a street file "
              f"(Street: {street_dir}, Spatial: {spatial_dir})")
    return df


def find_city_files(city: str, street_dir='Street', spatial_dir='Spatial'):
    """Street file and amenity file of a city, with suggestions if nothing matches the name."""
    df = list_cities(street_dir, spatial_dir, show=False)
    base = city.split(',')[0].strip().lower()
    hit = df[df.city.str.lower() == base]
    if hit.empty:
        close = difflib.get_close_matches(city, df.city.tolist(), n=5, cutoff=0.6)
        raise FileNotFoundError(f"No amenity file for '{city}' in '{spatial_dir}'. Close names: {close}")
    if len(hit) > 1:
        exact = hit[hit.spatial_file.str.lower().isin([f"{city.lower()}.pkl", city.lower()])]
        if len(exact) == 1:
            hit = exact
        else:
            raise ValueError(f"Several amenity files match '{city}': {hit.spatial_file.tolist()}. "
                             f"Pass spatial_file=... explicitly.")
    row = hit.iloc[0]
    if pd.isna(row.street_file):
        close = difflib.get_close_matches(row.city, _listdir(street_dir), n=5, cutoff=0.6)
        raise FileNotFoundError(f"Amenity file '{row.spatial_file}' found, but no street file in "
                                f"'{street_dir}' named any of {_street_variants(row.city)}. Close names: {close}")
    return os.path.join(street_dir, row.street_file), os.path.join(spatial_dir, row.spatial_file)


def _read_any(path):
    """Reads a pickled GeoDataFrame or a GeoJSON, GeoPackage, shapefile or Parquet file."""
    low = path.lower()
    if low.endswith(('.geojson', '.gpkg', '.shp')):
        import geopandas as gpd
        return gpd.read_file(path)
    if low.endswith('.parquet'):
        import geopandas as gpd
        return gpd.read_parquet(path)
    obj = pd.read_pickle(path)
    if not hasattr(obj, 'geometry') and hasattr(obj, 'edges') and hasattr(obj, 'nodes'):
        import osmnx as ox                       # a pickled OSMnx graph instead of an edge table
        obj = ox.graph_to_gdfs(obj, nodes=False)
    if not hasattr(obj, 'geometry'):
        raise TypeError(f"{path} contains a {type(obj).__name__}, not a GeoDataFrame")
    return obj


def _utm_for(gdf):
    """The UTM zone in which the data lie."""
    try:
        return gdf.estimate_utm_crs()
    except Exception:                            # geopandas < 0.9
        b = gdf.to_crs("EPSG:4326").total_bounds
        lon, lat = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        zone = int((lon + 180) // 6) + 1
        return f"EPSG:{(32600 if lat >= 0 else 32700) + zone}"


def _to_metric(gdf):
    """Projects to the local UTM zone, unless the data already have a local projection in meters. Web Mercator is
    projected again, because its meters are stretched away from the equator."""
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    crs = gdf.crs
    try:
        unit = (crs.axis_info[0].unit_name or '').lower()
    except Exception:
        unit = ''
    if crs.is_geographic or not unit.startswith(('metre', 'meter')) or crs.to_epsg() == 3857:
        gdf = gdf.to_crs(_utm_for(gdf))
    return gdf


def load_street_edges(path: str, verbose=True):
    """Reads the streets: the projection, the two endpoints of every segment, and its length in meters."""
    streets = _to_metric(_read_any(path))
    crs = streets.crs
    geoms = streets.geometry.values
    if 'length' in streets.columns:
        stored = pd.to_numeric(streets['length'], errors='coerce').to_numpy(float)
    else:
        stored = np.full(len(streets), np.nan)
    U, V, L, G = [], [], [], []
    skipped = 0
    for geom, st in zip(geoms, stored):
        if geom is None or geom.is_empty:
            skipped += 1
            continue
        kind = geom.geom_type
        if kind == 'LineString':
            parts, use_stored = [geom], np.isfinite(st)
        elif kind == 'MultiLineString':
            parts, use_stored = list(geom.geoms), False
        else:
            skipped += 1
            continue
        for p in parts:
            c = p.coords
            if len(c) < 2:
                continue
            U.append(c[0][:2])
            V.append(c[-1][:2])
            G.append(p.length)
            L.append(st if use_stored else p.length)
    if not U:
        raise ValueError(f"{path}: no LineString geometries found")
    L, G = np.asarray(L, float), np.asarray(G, float)
    # a 'length' column can be in the wrong units (for example degrees), so it is compared with the geometry
    ok = (G > 1) & (L > 0)
    if ok.sum() > 100:
        ratio = np.median(L[ok] / G[ok])
        if not 0.8 < ratio < 1.25:
            if verbose:
                print(f"    stored 'length' differs from geometric length (median ratio {ratio:.2f}); "
                      f"using geometric lengths in {crs}")
            L = G
    if verbose and skipped:
        print(f"    skipped {skipped:,} rows without a line geometry")
    return crs, np.asarray(U, float), np.asarray(V, float), L


def load_pois(path: str, crs, class_map=AMENITY_CLASSES):
    """Reads the amenities: coordinates and class. The data are projected before the centroids are taken."""
    pois = _read_any(path)
    if 'amenity' not in pois.columns:
        raise KeyError(f"{path} has no 'amenity' column (columns: {list(pois.columns)[:15]} ...)")
    tag_to_idx = {t: i for i, (c, tags) in enumerate(class_map.items()) for t in tags}
    pois = pois[pois['amenity'].isin(list(tag_to_idx))]
    pois = pois[pois.geometry.notna()]
    pois = pois[~pois.geometry.is_empty]
    if len(pois) == 0:
        raise ValueError(f"{path}: no amenities with a tag in the basket")
    if pois.crs is None:
        pois = pois.set_crs("EPSG:4326")
    pois = pois.to_crs(crs)
    pts = pois.geometry.centroid
    xy = np.column_stack([pts.x.to_numpy(float), pts.y.to_numpy(float)])
    cls = pois['amenity'].map(tag_to_idx).to_numpy(int)
    keep = np.isfinite(xy).all(axis=1)
    return xy[keep], cls[keep]


def check_inputs(city: str, street_dir='Street', spatial_dir='Spatial', street_file=None, spatial_file=None):
    """Prints what is inside the two files of a city, to find out why a file cannot be read."""
    print(f"working directory: {os.getcwd()}")
    if street_file and spatial_file:
        st, sp = street_file, spatial_file
    else:
        st, sp = find_city_files(city, street_dir, spatial_dir)
    print(f"street file : {st}\namenity file: {sp}")
    for label, p in (('street', st), ('amenity', sp)):
        obj = _read_any(p)
        kinds = obj.geometry.geom_type.value_counts().to_dict() if len(obj) else {}
        print(f"\n[{label}] {type(obj).__name__}, {len(obj):,} rows, CRS={obj.crs}")
        print(f"  geometry types: {kinds}")
        print(f"  columns: {list(obj.columns)[:20]}{' ...' if obj.shape[1] > 20 else ''}")
        if label == 'street':
            print(f"  has 'length' column: {'length' in obj.columns}")
        else:
            if 'amenity' in obj.columns:
                tag_to_cls = {t: c for c, tags in AMENITY_CLASSES.items() for t in tags}
                per = obj['amenity'].map(tag_to_cls).value_counts()
                print("  amenities per class: " + ", ".join(f"{c}={int(per.get(c, 0))}" for c in CLASS_NAMES))
            else:
                print("  NO 'amenity' column")
    crs, u, v, length = load_street_edges(st)
    print(f"\nprojected to {crs}; {len(u):,} street segments, median length {np.median(length):.0f} m")
    xy, cls = load_pois(sp, crs)
    ends = np.vstack([u, v])
    inside = bool((xy.min(0) >= ends.min(0) - 5000).all() and (xy.max(0) <= ends.max(0) + 5000).all())
    print(f"{len(xy):,} amenities in the basket; amenity bbox inside street bbox: {inside}")
    print("inputs look usable.")


def load_population_weights(coords: np.ndarray, crs, raster_path: str):
    """Shares the population of every raster cell among the intersections inside it."""
    import rasterio
    from pyproj import Transformer
    with rasterio.open(raster_path) as src:
        tr = Transformer.from_crs(crs, src.crs, always_xy=True)
        x, y = tr.transform(coords[:, 0], coords[:, 1])
        rows, cols = rasterio.transform.rowcol(src.transform, x, y)
        rows, cols = np.asarray(rows), np.asarray(cols)
        inside = (rows >= 0) & (rows < src.height) & (cols >= 0) & (cols < src.width)
        band = src.read(1, masked=True).filled(0).astype(float)
    band[band < 0] = 0
    w = np.zeros(len(coords))
    cell = rows[inside] * band.shape[1] + cols[inside]
    uniq, inv, counts = np.unique(cell, return_inverse=True, return_counts=True)
    pop = band.ravel()[uniq]
    w[np.flatnonzero(inside)] = pop[inv] / counts[inv]
    return w


# ---------------------------------------------------------------------------
# 2. Street graph and walking distances
# ---------------------------------------------------------------------------
@dataclass
class StreetGraph:
    """The street network of a city."""
    coords: np.ndarray            # coordinates in meters (N x 2), only the largest component
    A: csr_matrix                 # symmetric matrix with the street lengths in meters
    n_nodes_raw: int
    n_components_raw: int
    lcc_node_share: float
    lcc_length_share: float
    info: dict = field(default_factory=dict)


def build_graph(u_xy, v_xy, length, decimals: int = 3) -> StreetGraph:
    """Graph with the endpoints of the segments as nodes. Of parallel streets, the shortest one counts, and only the
    largest connected component is kept."""
    pts = np.round(np.vstack([u_xy, v_xy]), decimals)
    uniq, inv = np.unique(pts, axis=0, return_inverse=True)
    inv = inv.ravel()
    m = len(u_xy)
    a, b = inv[:m], inv[m:]
    length = np.asarray(length, float)
    keep = (a != b) & np.isfinite(length)
    a, b, length = a[keep], b[keep], length[keep]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    length = np.where(length <= 0, 1e-6, length)       # a length of zero would mean 'no street' in the sparse matrix
    # keep the shortest of parallel streets
    order = np.lexsort((length, hi, lo))
    lo, hi, length = lo[order], hi[order], length[order]
    first = np.ones(len(lo), bool)
    first[1:] = (lo[1:] != lo[:-1]) | (hi[1:] != hi[:-1])
    lo, hi, length = lo[first], hi[first], length[first]

    n = len(uniq)
    A = coo_matrix((np.r_[length, length], (np.r_[lo, hi], np.r_[hi, lo])), shape=(n, n)).tocsr()
    ncomp, lab = connected_components(A, directed=False)
    sizes = np.bincount(lab)
    big = np.argmax(sizes)
    keep_nodes = np.flatnonzero(lab == big)
    edge_in = (lab[lo] == big)
    total_len = length.sum()
    lcc_len = length[edge_in].sum()
    A_l = A[keep_nodes][:, keep_nodes].tocsr()
    return StreetGraph(coords=uniq[keep_nodes], A=A_l, n_nodes_raw=n, n_components_raw=int(ncomp),
                       lcc_node_share=len(keep_nodes) / n,
                       lcc_length_share=float(lcc_len / total_len) if total_len > 0 else 1.0)


def snap_pois(graph: StreetGraph, poi_xy, poi_cls, n_classes: int, max_snap_m: float = 200.0):
    """Nearest intersection of every amenity. Amenities that are farther than max_snap_m from every intersection
    are left out."""
    tree = cKDTree(graph.coords)
    d, idx = tree.query(poi_xy, distance_upper_bound=max_snap_m)
    ok = np.isfinite(d)
    sources = [np.unique(idx[ok & (poi_cls == c)]) for c in range(n_classes)]
    return sources, int((~ok).sum())


def class_distances(graph: StreetGraph, sources) -> np.ndarray:
    """Meters from every intersection to the nearest amenity of every class (inf if there is none)."""
    n = graph.A.shape[0]
    out = np.full((len(sources), n), np.inf)
    for c, src in enumerate(sources):
        if len(src):
            out[c] = dijkstra(graph.A, directed=False, indices=src, min_only=True)
    return out


# ---------------------------------------------------------------------------
# 3. Percolation measures
# ---------------------------------------------------------------------------
def _components(A, mask, w):
    """Connected areas of the intersections in mask: the number of the area of every intersection (-1 outside), and
    the residents of every area."""
    idx = np.flatnonzero(mask)
    labels = np.full(A.shape[0], -1, dtype=np.int64)
    if idx.size == 0:
        return labels, np.zeros(0)
    nc, lab = connected_components(A[idx][:, idx], directed=False)
    labels[idx] = lab
    return labels, np.bincount(lab, weights=w[idx], minlength=nc)


def largest_cluster(A, mask, w) -> float:
    """Residents of the largest connected area."""
    _, cw = _components(A, mask, w)
    return float(cw.max()) if cw.size else 0.0


def exact_t_target(A, m_min, w, frac=0.95) -> float:
    """The walking time at which the largest area first holds the share frac of the residents. P_inf never decreases
    with the walking time, so a binary search over the walking times of the intersections finds it exactly."""
    W = w.sum()
    vals = np.unique(m_min[np.isfinite(m_min)])
    if vals.size == 0 or largest_cluster(A, m_min <= vals[-1], w) < frac * W:
        return float('inf')
    lo, hi = 0, vals.size - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if largest_cluster(A, m_min <= vals[mid], w) >= frac * W:
            hi = mid
        else:
            lo = mid + 1
    return float(vals[lo])


def percolation_curve(A, m_min, w, taus):
    """Largest area, coverage and susceptibility at the walking times taus. chi = (sum of s^2 - S_max^2) / W, where
    s are the residents of the areas, S_max is the largest area, and W are all residents."""
    W = w.sum()
    rows = []
    for t in taus:
        mask = m_min <= t
        _, cw = _components(A, mask, w)
        L = cw.max() if cw.size else 0.0
        chi = ((cw ** 2).sum() - L ** 2) / W if cw.size else 0.0
        rows.append((t, L / W, w[mask].sum() / W, chi))
    return pd.DataFrame(rows, columns=['tau_min', 'P_inf', 'coverage', 'chi'])


def weighted_quantile(x, w, q):
    """Quantile of x over the residents w. It is infinite if too many residents have no finite value."""
    ok = np.isfinite(x)
    if not ok.all() and w[~ok].sum() / w.sum() > 1 - q:
        return float('inf')
    order = np.argsort(np.where(ok, x, np.inf))
    cw = np.cumsum(w[order]) / w.sum()
    return float(np.where(ok, x, np.inf)[order][np.searchsorted(cw, q)])


# ---------------------------------------------------------------------------
# 4. The effect of one new site
# ---------------------------------------------------------------------------
class ConnectorModel:
    """The current walking distances of a city, and the effect of adding amenities at a site.

    An intersection is occupied when every need is within D meters. A new site can only change intersections within
    D of the site. So the effect of a candidate is exact when it is computed from the intersections in this
    neighborhood (its ball) and the current areas, without computing the whole city again. """

    def __init__(self, graph: StreetGraph, dmat0, w, D_m: float, mode='bottleneck', active=None):
        """active: mask of the intersections of the study area. The distances use the whole network, but only active
        intersections can be occupied, counted, or chosen as sites."""
        assert mode in ('bottleneck', 'bundle')
        self.g, self.A, self.w = graph, graph.A, np.asarray(w, float)
        n = graph.A.shape[0]
        self.active = np.ones(n, bool) if active is None else np.asarray(active, bool)
        self.class_names = CLASS_NAMES
        self.dmat0 = np.asarray(dmat0, float)
        self.C = self.dmat0.shape[0]
        self.D, self.mode = D_m, mode
        self.W = self.w.sum()
        self.cand = np.zeros(0, dtype=np.int64)
        self.ball_idx, self.ball_d = [], []
        self.reset()

    # ---- current state ----
    def reset(self):
        """Back to the map without new amenities."""
        self.dmat = self.dmat0.copy()
        self._refresh()

    def _refresh(self):
        """Occupied intersections and connected areas after a change."""
        self.maxd = self.dmat.max(axis=0)
        self.occ = (self.maxd <= self.D) & self.active
        self.labels, self.comp_w = _components(self.A, self.occ, self.w)
        self.L = float(self.comp_w.max()) if self.comp_w.size else 0.0

    @property
    def lcc_frac(self):
        """Share of the residents in the largest area."""
        return self.L / self.W

    @property
    def cov_frac(self):
        """Share of the residents with access to all needs."""
        return self.w[self.occ].sum() / self.W

    def classes_for(self, k):
        """The needs that a new site at intersection k would get."""
        if self.mode == 'bundle':
            return np.ones(self.C, bool)
        return self.dmat[:, k] > self.D

    # ---- candidate sites ----
    def build_candidates(self, grid_m=300.0, batch=32, verbose=True):
        """One candidate in every grid cell: the intersection nearest to the center of the cell that is not a
        15-minute place. The ball of every candidate is stored."""
        self.grid_m = grid_m
        un = np.flatnonzero(~self.occ & self.active)
        if un.size == 0:
            self.cand = un
            self.cand_r, self.cand_tree = np.zeros(0), None
            return
        xy = self.g.coords[un]
        cell = np.floor(xy / grid_m).astype(np.int64)
        center = (cell + 0.5) * grid_m
        d2 = ((xy - center) ** 2).sum(1)
        key = cell[:, 0] * 10_000_019 + cell[:, 1]
        order = np.lexsort((d2, key))
        first = np.ones(order.size, bool)
        first[1:] = key[order][1:] != key[order][:-1]
        self.cand = un[order[first]]
        t0 = time.time()
        self.ball_idx, self.ball_d = [], []
        for s in range(0, self.cand.size, batch):
            rows = dijkstra(self.A, directed=False, indices=self.cand[s:s + batch], limit=self.D)
            for r in np.atleast_2d(rows):
                nz = np.flatnonzero(np.isfinite(r))
                self.ball_idx.append(nz.astype(np.int64))
                self.ball_d.append(r[nz])
        # How far the effect of a candidate can reach in a straight line: its ball and one more street, because an
        # occupied neighbor can join a new piece to an existing area. Needed for the fast update.
        maxedge = np.asarray(self.A.max(axis=1).todense()).ravel()
        xy_all = self.g.coords
        self.cand_r = np.array([np.sqrt(((xy_all[b] - xy_all[k]) ** 2).sum(1)).max() + 1.01 * maxedge[b].max()
                                if b.size else 0.0 for k, b in zip(self.cand, self.ball_idx)])
        self.cand_tree = cKDTree(xy_all[self.cand])
        if verbose:
            sz = np.array([b.size for b in self.ball_idx])
            print(f"    {self.cand.size:,} candidate sites ({grid_m:.0f} m grid), "
                  f"median {np.median(sz):.0f} nodes within a 15-min walk, {time.time() - t0:.1f}s")

    def evaluate(self, ci):
        """Effect of new amenities at candidate ci, or None if nothing would change."""
        k = self.cand[ci]
        if self.occ[k]:
            return None
        S = self.classes_for(k)
        if not S.any():
            return None
        B, delta = self.ball_idx[ci], self.ball_d[ci]
        un = ~self.occ[B] & self.active[B]
        B, delta = B[un], delta[un]
        sub = self.dmat[:, B]
        new = np.where(S[:, None], np.minimum(sub, delta[None, :]), sub)
        nj = B[(new <= self.D).all(axis=0)]
        ns = int(S.sum())
        res = dict(ci=ci, node=int(k), n_services=ns, classes=S, new_nodes=nj,
                   cov_gain=float(self.w[nj].sum()), lcc_gain=0.0, reconnected=0.0,
                   n_clusters_joined=0, new_cluster=0.0, rep=None)
        if nj.size == 0:
            return res
        rows = self.A[nj]
        nc, sl = connected_components(rows[:, nj], directed=False)
        sw = np.bincount(sl, weights=self.w[nj], minlength=nc)
        coo = rows.tocoo()
        lab = self.labels[coo.col]
        keep = lab >= 0
        if not keep.any():
            res['new_cluster'] = float(sw.max())
            res['lcc_gain'] = max(0.0, float(sw.max()) - self.L)
            return res
        ue, first_i, inv = np.unique(lab[keep], return_index=True, return_inverse=True)
        ne = ue.size
        g = coo_matrix((np.ones(inv.size), (sl[coo.row[keep]], nc + inv.ravel())),
                       shape=(nc + ne, nc + ne))
        ng, gl = connected_components(g, directed=False)
        exw = self.comp_w[ue]
        tot = np.bincount(gl, weights=np.r_[sw, exw], minlength=ng)
        eg = gl[nc:]
        sum_ex = np.bincount(eg, weights=exw, minlength=ng)
        max_ex = np.zeros(ng)
        np.maximum.at(max_ex, eg, exw)
        cnt_ex = np.bincount(eg, minlength=ng)
        res['new_cluster'] = float(tot.max())
        res['lcc_gain'] = max(0.0, float(tot.max()) - self.L)
        res['reconnected'] = float((sum_ex - max_ex).sum())
        res['n_clusters_joined'] = int(np.clip(cnt_ex - 1, 0, None).sum())
        # stored for refresh_result(): one intersection of every area that the site touches, its group, and the
        # residents of the new pieces in every group (added up in the same order as above)
        res['rep'] = coo.col[keep][first_i]
        res['rep_g'] = eg
        res['pieces_g'] = np.bincount(gl[:nc], weights=sw, minlength=ng)
        return res

    def refresh_result(self, res):
        """Updates a stored evaluation when nothing within its reach has changed, but the areas that it touches may
        have grown elsewhere. Returns None if two of these areas have merged; then evaluate() is needed again."""
        if res is None or res['rep'] is None:
            return res
        cur = self.labels[res['rep']]
        order = np.argsort(cur, kind='stable')
        cl = cur[order]
        if (cl[1:] == cl[:-1]).any():
            return None
        eg = res['rep_g'][order]
        exw = self.comp_w[cl]
        tot = res['pieces_g'].copy()
        np.add.at(tot, eg, exw)
        ng = tot.size
        sum_ex = np.bincount(eg, weights=exw, minlength=ng)
        max_ex = np.zeros(ng)
        np.maximum.at(max_ex, eg, exw)
        res['new_cluster'] = float(tot.max())
        res['reconnected'] = float((sum_ex - max_ex).sum())
        res['rep'], res['rep_g'] = res['rep'][order], eg
        return res

    def evaluate_all(self):
        """Effect of every candidate site."""
        out = []
        for ci in range(self.cand.size):
            r = self.evaluate(ci)
            if r is not None:
                out.append(r)
        return out

    def add_site(self, k, S=None):
        """Adds the needs S at intersection k and returns the number of new amenities."""
        S = self.classes_for(k) if S is None else S
        if S.any():
            dist = dijkstra(self.A, directed=False, indices=int(k))
            self.dmat[S] = np.minimum(self.dmat[S], dist[None, :])
        self._refresh()
        return int(S.sum())

    def add_sites(self, sites, S_list):
        """Adds amenities at several sites at once."""
        S_arr = np.array(S_list, bool).reshape(len(sites), self.C)
        sites = np.asarray(sites)
        for c in range(self.C):
            src = sites[S_arr[:, c]]
            if src.size:
                d = dijkstra(self.A, directed=False, indices=src, min_only=True)
                self.dmat[c] = np.minimum(self.dmat[c], d)
        self._refresh()
        return int(S_arr.sum())

    def minutes(self, speed_kmh):
        """Walking time to the farthest need."""
        return self.maxd / 1000.0 / speed_kmh * 60.0


# ---------------------------------------------------------------------------
# 5. Placement rules
# ---------------------------------------------------------------------------
def _record(model, strategy, step, node, ns_cum, S):
    """One row of strategy_steps.csv."""
    x, y = model.g.coords[node] if node is not None else (np.nan, np.nan)
    names = getattr(model, 'class_names', CLASS_NAMES)
    cls = '' if S is None else '+'.join(names[c] if c < len(names) else str(c) for c in np.flatnonzero(S))
    return dict(strategy=strategy, step=step, node=-1 if node is None else int(node), x=x, y=y,
                classes_added=cls, services_cum=ns_cum,
                lcc_frac=model.lcc_frac, coverage_frac=model.cov_frac)


def _key(strategy):
    """What a rule maximizes. The second and third values decide between sites with the same gain."""
    if strategy == 'connector':
        return lambda r: (r['lcc_gain'] / r['n_services'], r['reconnected'] / r['n_services'],
                          r['cov_gain'] / r['n_services'])
    return lambda r: (r['cov_gain'] / r['n_services'], r['lcc_gain'] / r['n_services'])


class _LazyEvaluations:
    """Stored evaluations of all candidates between the steps of a run.

    A new site changes the walking times only within 15 minutes of the site. A candidate whose reach lies farther
    away keeps its evaluation, and only the sizes of the areas that it touches are updated. The choices are the
    same as with a full evaluation of every candidate in every step. As a check, all candidates are evaluated in
    full every `verify_every` steps and compared with the stored values."""

    def __init__(self, model, verify_every=200, bridges=False):
        self.m, self.verify_every, self.n, self.bridges = model, verify_every, 0, bridges
        self.cache = [model.evaluate(ci) for ci in range(model.cand.size)]

    def results(self):
        """The candidates that a rule can choose, with their gain in the largest area."""
        L = self.m.L
        out = []
        for r in self.cache:
            if r is None:
                continue
            if r['cov_gain'] > 0 or self.bridges:
                r['lcc_gain'] = max(0.0, r['new_cluster'] - L) if r['new_nodes'].size else 0.0
                if r['cov_gain'] > 0 or (self.bridges and r['lcc_gain'] > 0):
                    out.append(r)
        return out

    def update(self, k):
        """After a new site at intersection k: full evaluation of the candidates nearby, and an update of the sizes
        for the others."""
        m = self.m
        margin = 1.01 * m.D + 50.0
        near = m.cand_tree.query_ball_point(m.g.coords[k], float(m.cand_r.max()) + margin) if m.cand.size else []
        near = [ci for ci in near if np.hypot(*(m.g.coords[m.cand[ci]] - m.g.coords[k])) <= m.cand_r[ci] + margin]
        dirty = set(near)
        for ci in range(len(self.cache)):
            if ci in dirty:
                self.cache[ci] = m.evaluate(ci)
            elif self.cache[ci] is not None and self.cache[ci]['rep'] is not None:
                r = m.refresh_result(self.cache[ci])
                self.cache[ci] = m.evaluate(ci) if r is None else r
        self.n += 1
        if self.verify_every and self.n % self.verify_every == 0:
            self._verify()

    def _verify(self):
        """Compares every stored evaluation with a full one, and corrects it if they differ."""
        bad = 0
        for ci in range(len(self.cache)):
            full, c = self.m.evaluate(ci), self.cache[ci]
            same = (full is None and c is None) or (full is not None and c is not None and all(
                full[f] == c[f] for f in ('cov_gain', 'new_cluster', 'reconnected', 'n_services')))
            if not same:
                bad += 1
                self.cache[ci] = full
        if bad:
            print(f"    WARNING lazy evaluation: {bad} cached candidates differed from a full evaluation "
                  f"and were corrected (please report)")


def run_greedy(model: ConnectorModel, strategy: str, target=0.95, max_services=5000,
               seed=0, verbose=True, lazy=True, time_limit_s=None, verify_every=200, bridges=None):
    """Adds one site at a time until the largest area holds the share `target` of the residents.
    lazy          True: fast update; False: every candidate is evaluated in every step. The result is the same.
    time_limit_s  the run stops after this time and is then reported as not reaching the target
    bridges       only for the connector: also allow sites that bring no new resident but join areas (default: the
                  setting ALLOW_BRIDGES, which is False in the paper)"""
    model.reset()
    rng = np.random.default_rng(seed)
    recs = [_record(model, strategy, 0, None, 0, None)]
    ns_cum, step, t0 = 0, 0, time.time()
    smart = strategy in ('connector', 'coverage')
    bridges = bool(ALLOW_BRIDGES if bridges is None else bridges) and strategy == 'connector'

    def _keep(r):
        return r['cov_gain'] > 0 or (bridges and r['lcc_gain'] > 0)

    cand0 = (model.cand.copy(), list(model.ball_idx), list(model.ball_d),
             getattr(model, 'cand_r', None), getattr(model, 'cand_tree', None))
    rebuilt = []
    book = _LazyEvaluations(model, verify_every, bridges) if (smart and lazy) else None
    while model.lcc_frac < target and ns_cum < max_services:
        if time_limit_s and time.time() - t0 > time_limit_s:
            if verbose:
                print(f"    {strategy}: time limit reached after {step} steps")
            recs[-1]['stopped'] = 'time limit'
            break
        step += 1
        if smart:
            evals = book.results() if book else [r for r in model.evaluate_all() if _keep(r)]
            if not evals:
                # every candidate is now a 15-minute place, but other intersections are not: draw new candidates among
                # the intersections without access and go on
                model.build_candidates(getattr(model, 'grid_m', 300.0), verbose=False)
                rebuilt.append(step)
                book = _LazyEvaluations(model, verify_every, bridges) if lazy else None
                evals = book.results() if book else [r for r in model.evaluate_all() if _keep(r)]
                if not evals:
                    recs[-1]['stopped'] = recs[-1].get('stopped') or 'no site adds residents or joins areas'
                    break
            best = max(evals, key=_key(strategy))
            k, S = best['node'], best['classes']
        else:
            un = np.flatnonzero(~model.occ & model.active)
            if un.size == 0:
                break
            if strategy == 'worst':
                k = int(un[np.argmax(model.maxd[un])])
            elif strategy == 'random':
                k = int(rng.choice(un))
            else:
                raise ValueError(strategy)
            S = model.classes_for(k)
        ns_cum += model.add_site(k, S)
        if book is not None:
            book.update(k)
        recs.append(_record(model, strategy, step, k, ns_cum, S))
        if verbose and (step % 25 == 0 or model.lcc_frac >= target):
            print(f"    {strategy:9s} step {step:4d}: services {ns_cum:5d}, "
                  f"largest cluster {model.lcc_frac:6.1%}, coverage {model.cov_frac:6.1%} "
                  f"({time.time() - t0:.0f}s)")
    if rebuilt:
        if verbose:
            print(f"    {strategy}: candidate sites renewed at steps {rebuilt}")
        recs[-1]['candidates_renewed'] = len(rebuilt)
        # put the first candidates back, so that the next rule starts from the same set
        (model.cand, model.ball_idx, model.ball_d, model.cand_r, model.cand_tree) = cand0
    return recs


def run_cascade(model: ConnectorModel, spacings=(2000.0, 1000.0, 500.0), target=0.95, verbose=True,
                min_spacing=125.0):
    """Cascading grid: the intersections with the longest walks come first, and a new site must keep a minimum
    straight-line distance from all sites. When no site is left, the distance is reduced, first to the given
    spacings and then by halves down to min_spacing, until the target is reached."""
    model.reset()
    recs = [_record(model, 'cascade', 0, None, 0, None)]
    hubs_xy, ns_cum = [], 0
    spacings = list(spacings)
    while spacings and spacings[-1] / 2 >= min_spacing:
        spacings.append(spacings[-1] / 2)
    for layer, s in enumerate(spacings, 1):
        if model.lcc_frac >= target:
            break
        des = np.flatnonzero(~model.occ & model.active)
        des = des[np.argsort(-model.maxd[des], kind='stable')]
        grid = {}
        for (hx, hy) in hubs_xy:
            grid.setdefault((int(hx // s), int(hy // s)), []).append((hx, hy))
        chosen = []
        for k in des:
            x, y = model.g.coords[k]
            cx, cy = int(x // s), int(y // s)
            ok = True
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for (hx, hy) in grid.get((cx + dx, cy + dy), ()):
                        if (hx - x) ** 2 + (hy - y) ** 2 < s * s:
                            ok = False
                            break
                    if not ok:
                        break
                if not ok:
                    break
            if ok:
                chosen.append(k)
                grid.setdefault((cx, cy), []).append((x, y))
                hubs_xy.append((x, y))
        S_list = [model.classes_for(k) for k in chosen]
        ns_cum += model.add_sites(chosen, S_list) if chosen else 0
        r = _record(model, 'cascade', layer, None, ns_cum, None)
        r['classes_added'] = f'{len(chosen)} hubs at {s:.0f} m spacing'
        recs.append(r)
        if verbose:
            print(f"    cascade   layer {layer} ({s:.0f} m): {len(chosen)} hubs, services {ns_cum}, "
                  f"largest cluster {model.lcc_frac:6.1%}")
    return recs


# ---------------------------------------------------------------------------
# 6. Figures of one city
# ---------------------------------------------------------------------------
SERIES = {'connector': '#2a78d6', 'coverage': '#eb6834', 'worst': '#1baf7a',
          'random': '#eda100', 'cascade': '#e87ba4'}
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'


def _style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=10)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def plot_strategies(steps: pd.DataFrame, target, path, title):
    """Largest area against the number of new amenities, for every rule."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    _style(ax)
    for name, df in steps.groupby('strategy', sort=False):
        c = SERIES.get(name, INK2)
        if name == 'cascade':
            ax.plot(df.services_cum, df.lcc_frac, color=c, lw=1.5, ls='--', marker='o', ms=8,
                    mec='white', mew=1.5, label='cascade (2000/1000/500 m grid, then halving)')
        else:
            ax.plot(df.services_cum, df.lcc_frac, color=c, lw=2, label=name)
    ax.axhline(target, color=INK2, lw=1, ls=':')
    ax.text(0.01, target, f'{target:.0%} (t95 = 15 min)', transform=ax.get_yaxis_transform(),
            color=INK2, fontsize=9, va='bottom')
    ax.set_xlabel('Services added', color=INK, fontsize=11)
    ax.set_ylabel('Share in the largest 15-minute cluster', color=INK, fontsize=11)
    ax.set_ylim(0, 1.02)
    ax.set_title(title, color=INK, fontsize=12, loc='left')
    ax.legend(frameon=False, fontsize=9, loc='lower right')
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_percolation(curve: pd.DataFrame, summary, path, title):
    """Percolation curve of the city."""
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True, gridspec_kw=dict(height_ratios=[3, 2]))
    for a in (a1, a2):
        _style(a)
    a1.plot(curve.tau_min, curve.coverage, color='#eb6834', lw=2, label='coverage (access time ≤ τ)')
    a1.plot(curve.tau_min, curve.P_inf, color='#2a78d6', lw=2, label='largest connected cluster')
    a2.plot(curve.tau_min, curve.chi, color=INK2, lw=2)
    marks = [('15-min target', 15.0, ':'), (f"τc = {summary['tau_c_min']:.1f} min", summary['tau_c_min'], '--'),
             (f"t95 = {summary['t95_min']:.1f} min", summary['t95_min'], '-')]
    for lab, x, ls in marks:
        if np.isfinite(x):
            a1.axvline(x, color=INK2, lw=1, ls=ls, label=lab)
            a2.axvline(x, color=INK2, lw=1, ls=ls)
    a1.axhline(0.95, color=GRID, lw=1)
    a1.set_ylabel('Share of nodes / residents', color=INK)
    a1.set_ylim(0, 1.05)
    a1.legend(frameon=False, fontsize=9, loc='lower right')
    a2.set_ylabel('Susceptibility χ', color=INK)
    a2.set_xlabel('Walking-time threshold τ (min)', color=INK)
    a1.set_title(title, color=INK, fontsize=12, loc='left')
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_sites(model: ConnectorModel, extenders: pd.DataFrame, bridges: pd.DataFrame, crs, path, title,
               basemap=None):
    """Map of the 15-minute areas with two kinds of sites: 'extenders' increase the largest area most per amenity, and
    'bridges' join the most residents of separate areas. basemap: None, or a contextily provider such as 'osm'."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(9, 9))
    xy = model.g.coords
    occ = model.occ
    s = float(np.clip(3e4 / max(len(xy), 1), 0.2, 4.0))
    in_lcc = model.labels == (np.argmax(model.comp_w) if model.comp_w.size else -2)
    layers = [(~occ, '#c3c2b7', 'outside 15-min territory'),
              (occ & ~in_lcc, '#7fb0ea', 'other 15-min clusters'),
              (in_lcc, '#184a8c', 'largest 15-min cluster')]
    handles = []
    for mask, col, lab in layers:
        ax.scatter(xy[mask, 0], xy[mask, 1], s=s, c=col, lw=0, rasterized=True)
        handles.append(Line2D([], [], ls='None', marker='o', ms=6, mfc=col, mec='none', label=lab))
    for df, marker, col, prefix, metric, lab in (
            (extenders, '*', '#eb6834', 'E', 'lcc_gain_per_service', 'extender sites (grow the largest cluster)'),
            (bridges, 'D', '#1baf7a', 'B', 'reconnected_per_service', 'bridge sites (join separate clusters)')):
        if df is None or not len(df):
            continue
        v = df[metric]
        star = marker == '*'
        sz = (60 + 340 * v / max(v.max(), 1e-9)) if star else (90 + 260 * v / max(v.max(), 1e-9))
        if star:
            ax.scatter(df.x, df.y, s=sz, marker=marker, c=col, edgecolors='white', linewidths=1.0, zorder=5)
        else:   # hollow and on top, so a site that is both kinds shows both marks
            ax.scatter(df.x, df.y, s=sz, marker=marker, facecolors='none', edgecolors=col, linewidths=2.0,
                       zorder=6)
        handles.append(Line2D([], [], ls='None', marker=marker, ms=10 if star else 8,
                              mfc=col if star else 'none', mec='white' if star else col, mew=1 if star else 2,
                              label=f'{lab}; size = per service'))
        for r in df.head(10).itertuples():
            ax.annotate(f'{prefix}{r.rank}', (r.x, r.y), xytext=(6, 6) if star else (6, -12),
                        textcoords='offset points', fontsize=8, color=INK, zorder=7)
    if basemap:
        try:
            import contextily as cx
            src = cx.providers.OpenStreetMap.Mapnik if basemap == 'osm' else basemap
            cx.add_basemap(ax, crs=crs, source=src, alpha=0.5)
        except Exception as e:
            print(f"    basemap skipped: {e}")
    ax.set_axis_off()
    ax.set_aspect('equal')
    ax.set_title(title, color=INK, fontsize=12, loc='left')
    ax.legend(handles=handles, frameon=True, framealpha=0.9, edgecolor='none', fontsize=9, loc='lower left')
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def distinct_sites(sites: pd.DataFrame, n: int, min_sep_m: float, require='lcc_gain') -> pd.DataFrame:
    """The first n sites, without those within min_sep_m of a better one. Otherwise, neighboring grid cells would
    fill the list with nearly the same place."""
    kept = []
    for r in sites.itertuples():
        if getattr(r, require) <= 0:
            continue
        if all((r.x - k.x) ** 2 + (r.y - k.y) ** 2 >= min_sep_m ** 2 for k in kept):
            kept.append(r)
            if len(kept) == n:
                break
    out = pd.DataFrame(kept).drop(columns='Index', errors='ignore')
    if len(out):
        out['rank'] = np.arange(1, len(out) + 1)
    return out


# ---------------------------------------------------------------------------
# 7. All steps for one city
# ---------------------------------------------------------------------------
def analyze(city, u_xy, v_xy, length, poi_xy, poi_cls, out_dir, crs=None, pop_raster=None,
            speed_kmh=5.0, minutes_target=15.0, target_frac=0.95, max_snap_m=200.0,
            mode='bottleneck', grid_m=300.0, top_n=25, distinct_m=None,
            strategies=('connector', 'coverage', 'worst', 'random', 'cascade'),
            max_services=5000, tau_step=0.25, seed=0, make_figures=True, verbose=True,
            keep_previous=True, basemap=None):
    """Baseline measures, ranking of the candidate sites, and the placement rules, with tables and figures in out_dir.
    keep_previous: rules of an earlier run that are not computed now stay in strategy_steps.csv."""
    os.makedirs(out_dir, exist_ok=True)
    D = speed_kmh * 1000.0 / 60.0 * minutes_target
    t0 = time.time()
    say = print if verbose else (lambda *a, **k: None)

    say(f"[1/5] Building graph for {city} ...")
    g = build_graph(u_xy, v_xy, length)
    say(f"    {g.n_nodes_raw:,} raw nodes in {g.n_components_raw:,} components; "
        f"main network keeps {g.lcc_node_share:.1%} of nodes, {g.lcc_length_share:.1%} of street length")

    say("[2/5] Snapping amenities and routing per class ...")
    C = len(CLASS_NAMES)
    sources, dropped = snap_pois(g, poi_xy, poi_cls, C, max_snap_m)
    dmat = class_distances(g, sources)
    missing = [CLASS_NAMES[c] for c in range(C) if len(sources[c]) == 0]
    w = np.ones(g.coords.shape[0]) if pop_raster is None else load_population_weights(g.coords, crs, pop_raster)
    weight_kind = 'nodes' if pop_raster is None else 'residents'
    say(f"    {len(poi_xy) - dropped:,} amenities snapped, {dropped:,} dropped (> {max_snap_m:.0f} m from network)"
        + (f"; MISSING classes: {missing}" if missing else ""))
    np.savez_compressed(os.path.join(out_dir, 'node_fields.npz'), coords=g.coords.astype(np.float64),
                        dist_m=dmat.astype(np.float32), weight=w, classes=np.array(CLASS_NAMES),
                        crs=np.array(str(crs.to_wkt()) if crs is not None else ''))

    say("[3/5] Baseline percolation ...")
    model = ConnectorModel(g, dmat, w, D, mode)
    m_min = model.minutes(speed_kmh)
    t95 = exact_t_target(g.A, m_min, w, target_frac)
    fin = m_min[np.isfinite(m_min)]
    tau_max = float(min(np.max(fin) if fin.size else 0, max(3 * (t95 if np.isfinite(t95) else 60), 60)))
    curve = percolation_curve(g.A, m_min, w, np.arange(0, tau_max + tau_step, tau_step))
    tau_c = float(curve.tau_min[curve.chi.idxmax()]) if curve.chi.max() > 0 else float('nan')
    q95 = weighted_quantile(m_min, w, target_frac)
    bottleneck = np.argmax(dmat, axis=0)
    bshare = {CLASS_NAMES[c]: float(w[(bottleneck == c) & ~model.occ].sum() / max(w[~model.occ].sum(), 1e-12))
              for c in range(C)}
    summary = dict(city=city, mode=mode, weight=weight_kind, speed_kmh=speed_kmh, minutes_target=minutes_target,
                   D_m=D, nodes=int(g.coords.shape[0]), raw_nodes=g.n_nodes_raw,
                   raw_components=g.n_components_raw, main_network_node_share=g.lcc_node_share,
                   main_network_length_share=g.lcc_length_share, amenities_dropped=dropped,
                   missing_classes=missing, coverage_15=model.cov_frac, largest_cluster_15=model.lcc_frac,
                   t95_min=t95, q95_min=q95, fragmentation_gap_min=t95 - q95, tau_c_min=tau_c,
                   bottleneck_class_share_outside=bshare)
    curve.to_csv(os.path.join(out_dir, 'percolation_curve.csv'), index=False)
    say(f"    t95 = {t95:.2f} min, q95 = {q95:.2f} min (gap {t95 - q95:.2f}), tau_c = {tau_c:.2f} min, "
        f"coverage at 15 min = {model.cov_frac:.1%}, largest cluster = {model.lcc_frac:.1%}")

    say("[4/5] Ranking connector sites ...")
    model.build_candidates(grid_m, verbose=verbose)
    evals = model.evaluate_all()
    rows = []
    for r in evals:
        x, y = g.coords[r['node']]
        rows.append(dict(node=r['node'], x=x, y=y,
                         classes_to_add='+'.join(CLASS_NAMES[c] for c in np.flatnonzero(r['classes'])),
                         n_services=r['n_services'], lcc_gain=r['lcc_gain'], reconnected=r['reconnected'],
                         clusters_joined=r['n_clusters_joined'], newly_within_15=r['cov_gain'],
                         lcc_gain_per_service=r['lcc_gain'] / r['n_services'],
                         reconnected_per_service=r['reconnected'] / r['n_services']))
    sites = pd.DataFrame(rows)
    if len(sites):
        sites = sites.sort_values(['lcc_gain_per_service', 'reconnected', 'newly_within_15'],
                                  ascending=False).reset_index(drop=True)
        sites.insert(0, 'rank', np.arange(1, len(sites) + 1))
        if crs is not None:
            try:
                from pyproj import Transformer
                lon, lat = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True).transform(sites.x, sites.y)
                sites['lon'], sites['lat'] = lon, lat
            except Exception:
                pass
    sites.to_csv(os.path.join(out_dir, 'connector_sites_all.csv'), index=False)
    sep = distinct_m if distinct_m is not None else D / 2
    top = distinct_sites(sites, top_n, sep, require='lcc_gain')
    top.to_csv(os.path.join(out_dir, 'connector_sites_top.csv'), index=False)
    bridges = pd.DataFrame()
    if len(sites):
        bridges = distinct_sites(sites.sort_values(['reconnected_per_service', 'reconnected'], ascending=False),
                                 top_n, sep, require='reconnected')
    bridges.to_csv(os.path.join(out_dir, 'bridge_sites_top.csv'), index=False)
    if len(top):
        say(f"    best extender adds {top.iloc[0].classes_to_add} and grows the largest cluster by "
            f"{top.iloc[0].lcc_gain:,.0f} {weight_kind}")
    if len(bridges):
        say(f"    best bridge adds {bridges.iloc[0].classes_to_add} and joins {bridges.iloc[0].reconnected:,.0f} "
            f"{weight_kind} from {int(bridges.iloc[0].clusters_joined)} separate cluster(s)")
    summary['n_bridge_sites'] = int((sites.reconnected > 0).sum()) if len(sites) else 0

    say("[5/5] Comparing placement strategies ...")
    all_steps = []
    for s in strategies:
        say(f"  - {s}")
        recs = run_cascade(model, target=target_frac, verbose=verbose) if s == 'cascade' else \
            run_greedy(model, s, target=target_frac, max_services=max_services, seed=seed, verbose=verbose)
        t_final = exact_t_target(g.A, model.minutes(speed_kmh), w, target_frac)
        for r in recs:
            r['t95_final_min'] = t_final
        all_steps.extend(recs)
    steps = pd.DataFrame(all_steps)
    steps['grid_m'] = grid_m
    prev_path = os.path.join(out_dir, 'strategy_steps.csv')
    if keep_previous and os.path.exists(prev_path):
        prev = pd.read_csv(prev_path)
        prev = prev[~prev.strategy.isin(list(strategies))]
        if len(prev):
            say(f"    keeping earlier results for: {', '.join(prev.strategy.unique())}")
            steps = pd.concat([prev, steps], ignore_index=True)
    steps.to_csv(prev_path, index=False)
    res = []
    for s, df in steps.groupby('strategy', sort=False):
        hit = df[df.lcc_frac >= target_frac]
        res.append(dict(strategy=s, reached_t95_le_15=len(hit) > 0,
                        services_to_target=int(hit.services_cum.iloc[0]) if len(hit) else None,
                        sites_to_target=int(hit.step.iloc[0]) if len(hit) and s != 'cascade' else None,
                        final_lcc_frac=float(df.lcc_frac.iloc[-1]), final_t95_min=float(df.t95_final_min.iloc[-1])))
    comp = pd.DataFrame(res)
    comp.to_csv(os.path.join(out_dir, 'strategy_summary.csv'), index=False)
    summary['strategies'] = res
    with open(os.path.join(out_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2, default=lambda o: None if isinstance(o, float) and not np.isfinite(o) else o)

    if make_figures:
        model.reset()
        plot_percolation(curve, summary, os.path.join(out_dir, 'fig_percolation.png'),
                         f'{city}: 15-minute percolation ({weight_kind})')
        plot_strategies(steps, target_frac, os.path.join(out_dir, 'fig_strategies.png'),
                        f'{city}: services needed to reach t95 ≤ {minutes_target:.0f} min ({mode} mode)')
        plot_sites(model, top, bridges, crs, os.path.join(out_dir, 'fig_connector_sites.png'),
                   f'{city}: where single interventions grow or join the 15-minute territory',
                   basemap=basemap)
    say(f"\nDone in {time.time() - t0:.0f}s. Outputs in {out_dir}")
    say(comp.to_string(index=False))
    return summary, sites, steps


def run_city(city, street_dir='Street', spatial_dir='Spatial', out='Connector_Analysis',
             street_file=None, spatial_file=None, mode='bottleneck', pop_raster=None, speed_kmh=5.0,
             minutes_target=15.0, show=True, **kwargs):
    """Reads the files of one city and runs analyze(). Extra keyword arguments go to analyze(), for example
    grid_m=500 or strategies=('connector', 'coverage'). Returns the summary, the candidate sites and the steps of
    the rules."""
    if street_file and spatial_file:
        street, spatial = street_file, spatial_file
    else:
        street, spatial = find_city_files(city, street_dir, spatial_dir)
    print(f"Street:    {street}\nAmenities: {spatial}")
    crs, u, v, length = load_street_edges(street)
    poi_xy, poi_cls = load_pois(spatial, crs)
    tag = f"{city.split(',')[0].strip().replace(' ', '_')}_{mode}_{speed_kmh:g}kmh_{minutes_target:g}min" + \
          ('_pop' if pop_raster else '_nodes')
    out_dir = os.path.join(out, tag)
    res = analyze(city, u, v, length, poi_xy, poi_cls, out_dir, crs=crs, pop_raster=pop_raster,
                  speed_kmh=speed_kmh, minutes_target=minutes_target, mode=mode, **kwargs)
    if show and _in_notebook():
        try:
            from IPython.display import Image, display
            for f in ('fig_percolation.png', 'fig_strategies.png', 'fig_connector_sites.png'):
                fp = os.path.join(out_dir, f)
                if os.path.exists(fp):
                    display(Image(filename=fp, width=800))
        except Exception:
            pass
    return res


def _in_notebook():
    """True in a Jupyter notebook."""
    try:
        from IPython import get_ipython
        ip = get_ipython()
        return ip is not None and 'IPKernelApp' in ip.config
    except Exception:
        return 'ipykernel' in sys.argv[0]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--city', help='city name as in the names of the amenity files, for example Dallas')
    ap.add_argument('--street-dir', default='Street')
    ap.add_argument('--spatial-dir', default='Spatial')
    ap.add_argument('--street-file', help='exact street pickle (overrides matching)')
    ap.add_argument('--spatial-file', help='exact amenity pickle (overrides matching)')
    ap.add_argument('--out', default='Connector_Analysis')
    ap.add_argument('--mode', choices=['bottleneck', 'bundle'], default='bottleneck')
    ap.add_argument('--pop-raster', help='WorldPop/GHS-POP GeoTIFF for resident weighting')
    ap.add_argument('--speed', type=float, default=5.0, help='walking speed km/h')
    ap.add_argument('--minutes', type=float, default=15.0)
    ap.add_argument('--target', type=float, default=0.95)
    ap.add_argument('--snap', type=float, default=200.0, help='max amenity snapping distance (m)')
    ap.add_argument('--grid', type=float, default=300.0, help='candidate-site grid (m); larger = faster')
    ap.add_argument('--top', type=int, default=25)
    ap.add_argument('--distinct', type=float, default=None,
                    help='min spacing (m) between listed top sites; default half a 15-min walk')
    ap.add_argument('--max-services', type=int, default=5000)
    ap.add_argument('--strategies', default='connector,coverage,worst,random,cascade')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--basemap', choices=['none', 'osm'], default='none', help='map background (default none)')
    ap.add_argument('--list', action='store_true', help='list matched cities and exit')
    ap.add_argument('--check', action='store_true', help='inspect the input files and exit')
    a = ap.parse_args(argv)

    notebook = _in_notebook()                 # started with %run in a notebook
    if not notebook:
        import matplotlib
        matplotlib.use('Agg')                 # in a terminal: save the figures without a window
    if a.list:
        print(list_cities(a.street_dir, a.spatial_dir).to_string(index=False))
        return
    if not a.city:
        ap.error('--city is required (or use --list to see the cities it can find)')
    if a.check:
        check_inputs(a.city, a.street_dir, a.spatial_dir, a.street_file, a.spatial_file)
        return
    run_city(a.city, a.street_dir, a.spatial_dir, a.out, a.street_file, a.spatial_file, mode=a.mode,
             pop_raster=a.pop_raster, speed_kmh=a.speed, minutes_target=a.minutes, show=notebook,
             target_frac=a.target, max_snap_m=a.snap, grid_m=a.grid, top_n=a.top, distinct_m=a.distinct,
             strategies=tuple(a.strategies.split(',')), max_services=a.max_services, seed=a.seed,
             basemap=None if a.basemap == 'none' else a.basemap)


if __name__ == '__main__':
    if _in_notebook() and '--city' not in sys.argv and '--list' not in sys.argv:
        # pasted into a notebook cell: the arguments belong to Jupyter
        print("connector_sites loaded. Call run_city('Dallas'), list_cities() or check_inputs('Dallas').")
    else:
        main()
