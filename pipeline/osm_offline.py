"""
osm_offline.py - streets and amenities from the region files of Geofabrik (used for all cities of the paper).

    choose_region       the smallest region file that holds a city and its buffer (a state, a country ...). Cities
                        at a border can need several files, which are joined.
    get_region_file     downloads a region file once and compares its checksum
    batch_extract       cuts many cities out of a region file with osmium
    city_from_cut       reads streets and amenities of one city, with the rules of OSMnx for streets that can be
                        walked
    building_area       area of the mapped buildings of a city, for the completeness of the map

The date of the map is stored for every city. The program osmium is needed once on the computer:

    conda create -y -n osmtools -c conda-forge osmium-tool

run_pipeline.py finds it in this environment.
"""
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import osm_download as od

GEOFABRIK_INDEX = 'https://download.geofabrik.de/index-v1.json'
WORK = 'osm_work'                    # region files and temporary files
LOG = 'download_log.csv'


# ---------------------------------------------------------------------------
# osmium
# ---------------------------------------------------------------------------
def find_osmium(path=None):
    """Path of the osmium program: the given one, one on the PATH, or one in a conda environment."""
    if path and os.path.exists(path):
        return path
    hit = shutil.which('osmium')
    if hit:
        return hit
    pats = ['~/anaconda3/envs/*/bin/osmium', '~/miniconda3/envs/*/bin/osmium', '~/miniforge3/envs/*/bin/osmium',
            '~/.conda/envs/*/bin/osmium', '~/anaconda3/bin/osmium', '~/miniconda3/bin/osmium']
    for p in pats:
        found = sorted(glob.glob(os.path.expanduser(p)))
        if found:
            return found[0]
    try:
        base = subprocess.run(['conda', 'info', '--base'], capture_output=True, text=True, timeout=60).stdout.strip()
        found = sorted(glob.glob(os.path.join(base, 'envs', '*', 'bin', 'osmium')))
        if found:
            return found[0]
    except Exception:
        pass
    raise FileNotFoundError("osmium not found. Install it once with:\n"
                            "    conda create -y -n osmtools -c conda-forge osmium-tool")


def _run(cmd):
    """Runs a command and raises an error with its message if it fails."""
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(map(str, cmd[:3]))} ... failed: {r.stderr.strip()[:400]}")
    return r.stdout


# ---------------------------------------------------------------------------
# Geofabrik catalogue and region choice
# ---------------------------------------------------------------------------
def _rings(geom):
    """Outer rings and holes of a GeoJSON polygon."""
    if geom['type'] == 'Polygon':
        polys = [geom['coordinates']]
    elif geom['type'] == 'MultiPolygon':
        polys = geom['coordinates']
    else:
        return []
    return [(np.asarray(p[0], float)[:, :2], [np.asarray(h, float)[:, :2] for h in p[1:]]) for p in polys]


def _area(rings):
    a = 0.0
    for ext, holes in rings:
        for r, sgn in [(ext, 1)] + [(h, -1) for h in holes]:
            x, y = r[:, 0], r[:, 1]
            a += sgn * 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    return a


def _inside(rings, pts):
    """True for the points inside the rings."""
    from matplotlib.path import Path
    out = np.zeros(len(pts), bool)
    for ext, holes in rings:
        m = Path(ext).contains_points(pts)
        for h in holes:
            m &= ~Path(h).contains_points(pts)
        out |= m
    return out


def load_index(path=os.path.join(WORK, 'geofabrik_index.json'), max_age_days=30):
    """The catalogue of Geofabrik with the outline and the link of every region. It is stored for a month."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path) or time.time() - os.path.getmtime(path) > max_age_days * 86400:
        _download(GEOFABRIK_INDEX, path)
    with open(path) as f:
        fc = json.load(f)
    regions = []
    for ft in fc['features']:
        pr, g = ft['properties'], ft.get('geometry')
        url = (pr.get('urls') or {}).get('pbf')
        if not g or not url:
            continue
        rings = _rings(g)
        if not rings:
            continue
        allpts = np.vstack([ext for ext, _ in rings])
        regions.append(dict(id=pr['id'], name=pr.get('name', pr['id']), url=url, rings=rings, area=_area(rings),
                            parent=pr.get('parent'), bbox=(*allpts.min(0), *allpts.max(0))))
    return regions


def choose_region(regions, outline_lonlat):
    """Smallest region that contains the whole download area of a city."""
    best = None
    lo, hi = outline_lonlat.min(0), outline_lonlat.max(0)
    for r in sorted(regions, key=lambda r: r['area']):
        bb = r.get('bbox')
        if bb is not None and (lo[0] < bb[0] or lo[1] < bb[1] or hi[0] > bb[2] or hi[1] > bb[3]):
            continue
        if _inside(r['rings'], outline_lonlat).all():
            return r
    return best


def choose_region_set(regions, outline_lonlat, max_parts=4, ratio=0.5):
    """Region files that together hold the download area. Usually this is one file. For a city at a border, such as
    Tijuana, Detroit or Hamburg, two to four small files are used in place of a whole country or continent."""
    single = choose_region(regions, outline_lonlat)
    cover, left = [], np.asarray(outline_lonlat)
    by_area = sorted(regions, key=lambda r: r['area'])
    while len(left) and len(cover) < max_parts:
        p = left[:1]
        best = None
        for r in by_area:
            bb = r.get('bbox')
            if bb is not None and not (bb[0] <= p[0, 0] <= bb[2] and bb[1] <= p[0, 1] <= bb[3]):
                continue
            if _inside(r['rings'], p).all():
                best = r
                break
        if best is None:
            break
        cover.append(best)
        left = left[~_inside(best['rings'], left)]
    if not len(left) and cover and (single is None or len(cover) == 1 or single.get('parent') is None
                                    or sum(r['area'] for r in cover) < ratio * single['area']):
        return cover if len(cover) > 1 or single is None else [single]
    return [single] if single else []


def merge_files(osmium, paths, out):
    """Joins several region files. Objects that are in more than one of them are kept once."""
    _run([osmium, 'merge'] + list(paths) + ['-o', out, '-O'])
    return out


def _outline_points(geom, step=0.01):
    """Points about 1 km apart on the outline of a polygon."""
    pts = []
    for ext, _ in od_poly_parts(geom):
        seg = np.hypot(*np.diff(ext, axis=0).T)
        s = np.r_[0, np.cumsum(seg)]
        at = np.arange(0, s[-1] + 1e-12, step) if s[-1] > 0 else np.array([0.0])
        pts.append(np.column_stack([np.interp(at, s, ext[:, 0]), np.interp(at, s, ext[:, 1])]))
        pts.append(ext)
    return np.vstack(pts)


def od_poly_parts(geom):
    from minuteness import _poly_parts
    return _poly_parts(geom)


# ---------------------------------------------------------------------------
# Downloads
# ---------------------------------------------------------------------------
def _download(url, path, chunk=1 << 20, retries=5):
    """Downloads a file. After a failure it waits and starts again."""
    import requests
    tmp = path + '.part'
    for attempt in range(retries):
        try:
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(tmp, 'wb') as f:
                    for b in r.iter_content(chunk):
                        f.write(b)
            os.replace(tmp, path)
            return path
        except Exception as e:
            wait = 60 * (attempt + 1)
            print(f"      download failed ({type(e).__name__}: {str(e)[:120]}); retrying in {wait} s")
            time.sleep(wait)
    raise RuntimeError(f"could not download {url}")


def remote_size(url):
    """Size of a file on the server in bytes, or 0 if it is not known."""
    try:
        import requests
        r = requests.head(url, timeout=60, allow_redirects=True)
        return int(r.headers.get('Content-Length', 0))
    except Exception:
        return 0


def _md5(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def get_region_file(region, work=WORK):
    """Downloads a region file, unless a complete copy is already there."""
    os.makedirs(work, exist_ok=True)
    path = os.path.join(work, region['url'].rsplit('/', 1)[-1])
    md5_path = path + '.md5'
    for attempt in range(3):
        if not os.path.exists(md5_path):
            _download(region['url'] + '.md5', md5_path)
        expected = open(md5_path).read().split()[0].strip()
        if not os.path.exists(path):
            print(f"    downloading {region['name']} ({region['url'].rsplit('/', 1)[-1]}) ...", flush=True)
            _download(region['url'], path)
        if _md5(path) == expected:
            return path
        print("    checksum mismatch (incomplete or updated file); downloading again", flush=True)
        os.remove(path)
        os.remove(md5_path)
    raise RuntimeError(f"{region['name']}: download keeps failing its checksum")


def snapshot_date(osmium, pbf):
    """Date of the map in a region file."""
    try:
        out = _run([osmium, 'fileinfo', '-g', 'header.option.osmosis_replication_timestamp', pbf]).strip()
        return out or ''
    except Exception:
        return ''


# ---------------------------------------------------------------------------
# Streets that can be walked
# ---------------------------------------------------------------------------
FALLBACK_WALK_FILTER = ('["highway"]["area"!~"yes"]["access"!~"private"]'
                        '["highway"!~"abandoned|bus_guideway|construction|cycleway|motor|no|planned|platform|'
                        'proposed|raceway|razed"]["foot"!~"no"]["service"!~"private"]')


def walk_filter_string(ox):
    """The filter that the installed version of OSMnx uses for walking."""
    for getter in (lambda: ox._overpass._get_network_filter('walk'),
                   lambda: ox.downloader._get_osm_filter('walk')):
        try:
            f = getter()
            if isinstance(f, str) and '"highway"' in f:
                return f
        except Exception:
            pass
    return FALLBACK_WALK_FILTER


def parse_filter(f):
    """Splits a filter such as ['highway']['area'!~'yes'] into a list of (key, operator, value)."""
    return [(k, op or 'has', v) for k, op, v in re.findall(r'\["([^"]+)"(?:(!~|~|!=|=)"([^"]*)")?\]', f)]


def edge_passes(tags, conds):
    """True if the tags of a street fulfill all conditions of the filter."""
    for k, op, v in conds:
        val = tags.get(k)
        if isinstance(val, list):
            val = ';'.join(map(str, val))
        val = None if val is None else str(val)
        if op == 'has' and val is None:
            return False
        if op == '~' and (val is None or not re.search(v, val)):
            return False
        if op == '!~' and val is not None and re.search(v, val):
            return False
        if op == '=' and val != v:
            return False
        if op == '!=' and val == v:
            return False
    return True


def walk_graph_from_xml(ox, path, polygon=None):
    """Walking network from an .osm file, in the same way as OSMnx does it for data from the Overpass API: read all
    streets, leave out those that the filter excludes, simplify, and keep the largest connected part."""
    conds = parse_filter(walk_filter_string(ox))
    keys = sorted({k for k, _, _ in conds})
    s = ox.settings
    old = list(getattr(s, 'useful_tags_way', []))
    s.useful_tags_way = sorted(set(old) | set(keys))
    try:
        G = ox.graph_from_xml(path, bidirectional=True, simplify=False, retain_all=True)
    finally:
        s.useful_tags_way = old
    drop = [(u, v, k) for u, v, k, d in G.edges(keys=True, data=True) if not edge_passes(d, conds)]
    G.remove_edges_from(drop)
    G.remove_nodes_from([n for n in list(G.nodes) if G.degree(n) == 0])
    simplify = getattr(ox, 'simplify_graph', None) or ox.simplification.simplify_graph
    G = simplify(G)
    if polygon is not None:                     # cut at the outline, as graph_from_polygon does
        try:
            G = ox.truncate.truncate_graph_polygon(G, polygon, truncate_by_edge=False)
        except TypeError:
            G = ox.truncate.truncate_graph_polygon(G, polygon)
    trunc = getattr(getattr(ox, 'truncate', None), 'largest_component', None)
    if trunc is not None:
        G = trunc(G, strongly=False)
    else:
        G = ox.utils_graph.get_largest_component(G, strongly=False)
    return G


# ---------------------------------------------------------------------------
# One city from a region file
# ---------------------------------------------------------------------------
def _amenity_filter_args(tags):
    """The tags in the form that osmium expects."""
    args = []
    for k, v in tags.items():
        args.append(f'nwr/{k}' if v is True else f"nwr/{k}={','.join(v)}")
    return args


def _write_polygon(geom, path):
    from shapely.geometry import mapping
    with open(path, 'w') as f:
        json.dump({'type': 'Feature', 'properties': {}, 'geometry': mapping(geom)}, f)


def batch_extract(osmium, pbf, items, out_dir, batch=50):
    """Cuts many cities out of one region file. osmium reads the file once for `batch` cities.
    items: list of (name, outline). Returns {name: path of its map}."""
    os.makedirs(out_dir, exist_ok=True)
    out_dir = os.path.abspath(out_dir)        # osmium reads the paths relative to its configuration file
    out = {}
    for b0 in range(0, len(items), batch):
        chunk = items[b0:b0 + batch]
        extracts = []
        for name, geom in chunk:
            safe = re.sub(r'[^A-Za-z0-9_.-]+', '_', name)[:120]
            poly = os.path.join(out_dir, f'{safe}.geojson')
            _write_polygon(geom, poly)
            extracts.append(dict(output=f'{safe}.osm.pbf', polygon=dict(file_name=poly, file_type='geojson')))
            out[name] = os.path.join(out_dir, f'{safe}.osm.pbf')
        cfg = os.path.join(out_dir, f'extracts_{b0}.json')
        with open(cfg, 'w') as f:
            json.dump(dict(directory=out_dir, extracts=extracts), f)
        _run([osmium, 'extract', '-c', cfg, '-s', 'complete_ways', pbf, '--overwrite'])
        for name, _ in chunk:
            poly = out[name][:-len('.osm.pbf')] + '.geojson'
            if os.path.exists(poly):
                os.remove(poly)
        os.remove(cfg)
    return out


def city_from_cut(osmium, ox, cut, extent, tags, street_path, spatial_path, tmp):
    """Streets and amenities of one city from its cut-out map, in the same format as osm_download.py."""
    os.makedirs(tmp, exist_ok=True)
    n_edges = n_feat = None
    if not os.path.exists(street_path):
        streets = os.path.join(tmp, 'streets.osm')
        _run([osmium, 'tags-filter', cut, 'w/highway', '-o', streets, '-O'])
        G = walk_graph_from_xml(ox, streets, extent)
        edges = ox.graph_to_gdfs(G, nodes=False)
        pd.to_pickle(edges, street_path)
        n_edges = len(edges)
    if not os.path.exists(spatial_path):
        amen = os.path.join(tmp, 'amenities.osm')
        _run([osmium, 'tags-filter', cut] + _amenity_filter_args(tags) + ['-o', amen, '-O'])
        feat_fn = getattr(ox, 'features_from_xml')
        try:
            gdf = feat_fn(amen, polygon=extent, tags=tags)
        except Exception as e:
            if type(e).__name__ not in ('InsufficientResponseError', 'EmptyOverpassResponse'):
                raise
            gdf = od._empty_gdf()
        pd.to_pickle(gdf, spatial_path)
        n_feat = len(gdf)
    return n_edges, n_feat


def extract_city(osmium, ox, pbf, place, extent, tags, street_path, spatial_path, work=WORK):
    """Cuts one city out of a region file and stores its streets and amenities."""
    tmp = os.path.join(work, 'city_tmp')
    os.makedirs(tmp, exist_ok=True)
    poly = os.path.join(tmp, 'area.geojson')
    _write_polygon(extent, poly)
    cut = os.path.join(tmp, 'city.osm.pbf')
    _run([osmium, 'extract', '-p', poly, '-s', 'complete_ways', pbf, '-o', cut, '-O'])
    try:
        return city_from_cut(osmium, ox, cut, extent, tags, street_path, spatial_path, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def building_area(osmium, cut, area_lonlat, tmp):
    """Area (km2) and number of the buildings in OpenStreetMap inside an outline. The completeness of the map is
    this area divided by the built-up area of the GHSL database (similar to Herfort et al. 2023). A building counts
    as inside when its first corner is inside."""
    os.makedirs(tmp, exist_ok=True)
    b = os.path.join(tmp, 'buildings.osm.pbf')
    js = os.path.join(tmp, 'buildings.geojsonseq')
    _run([osmium, 'tags-filter', cut, 'a/building', '-o', b, '-O'])
    _run([osmium, 'export', b, '-f', 'geojsonseq', '--geometry-types=polygon', '-o', js, '-O'])
    parts = list(od_poly_parts(area_lonlat))
    lon0, lat0 = np.mean(np.vstack([e for e, _ in parts]), axis=0)
    kx, ky = 111320.0 * np.cos(np.radians(lat0)), 110540.0          # meters per degree near the city
    firsts, areas = [], []
    with open(js) as f:
        for line in f:
            line = line.strip().lstrip('\x1e')
            if not line:
                continue
            try:
                g = json.loads(line)['geometry']
            except Exception:
                continue
            polys = [g['coordinates']
                     ] if g['type'] == 'Polygon' else g['coordinates'] if g['type'] == 'MultiPolygon' else []
            a, first = 0.0, None
            for poly in polys:
                for k, ring in enumerate(poly):
                    r = np.asarray(ring, float)
                    if r.shape[0] < 3:
                        continue
                    x, y = (r[:, 0] - lon0) * kx, (r[:, 1] - lat0) * ky
                    ra = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
                    a += -ra if k else ra
                    if first is None:
                        first = r[0]
            if first is not None and a > 0:
                firsts.append(first)
                areas.append(a)
    if not areas:
        return dict(osm_building_km2=0.0, osm_buildings=0)
    firsts, areas = np.asarray(firsts), np.asarray(areas)
    inside = np.zeros(len(firsts), bool)
    from matplotlib.path import Path
    for ext, holes in parts:
        m = Path(ext).contains_points(firsts)
        for h in holes:
            m &= ~Path(h).contains_points(firsts)
        inside |= m
    return dict(osm_building_km2=float(areas[inside].sum() / 1e6), osm_buildings=int(inside.sum()))


# ---------------------------------------------------------------------------
# Check of the boundaries
# ---------------------------------------------------------------------------
def _norm(name):
    import unicodedata
    t = unicodedata.normalize('NFKD', str(name)).encode('ascii', 'ignore').decode().lower()
    return re.sub(r'[^a-z0-9 ]+', ' ', t).strip()


def boundary_report(boundary_dir='Boundaries', out_csv=os.path.join('Results', 'boundary_check.csv'), show=True,
                    failed=None):
    """A table for checking the boundaries by eye: areas, the urban center of every city, and warnings (wrong place
    found, no urban center, two cities in one urban center, unusual size). failed: {place: error} for cities
    without a study area."""
    import difflib
    rows = []
    for f in sorted(os.listdir(boundary_dir)) if os.path.isdir(boundary_dir) else []:
        if not f.endswith('.pkl'):
            continue
        place = f[:-4]
        b = pd.read_pickle(os.path.join(boundary_dir, f))
        a = dict(zip(b['role'], pd.to_numeric(b['area_km2'], errors='coerce')))
        uc_id = b['uc_id'].iloc[0] if 'uc_id' in b.columns else None
        uc_name = b['uc_name'].iloc[0] if 'uc_name' in b.columns else None
        city = place.split(',')[0].strip()
        sim = np.nan
        if uc_name is not None and not pd.isna(uc_name):
            x, y = _norm(city), _norm(uc_name)
            sim = 1.0 if (x and y and (x in y or y in x)) else difflib.SequenceMatcher(None, x, y).ratio()
        rows.append(dict(place=place, uc_id=None if pd.isna(uc_id) else str(uc_id), uc_name=uc_name,
                         name_similarity=sim, admin_km2=a.get('admin'), uc_km2=a.get('uc'), study_km2=a.get('main'),
                         download_km2=a.get('extent'),
                         extent_kind=b['extent_kind'].iloc[0] if 'extent_kind' in b.columns else '',
                         searched=b['query'].iloc[0] if 'query' in b.columns else place,
                         city_limits=b['city_limits'].iloc[0] if 'city_limits' in b.columns else ''))
    rep = pd.DataFrame(rows)
    failed = {p: e for p, e in (failed or {}).items() if p not in set(rep.get('place', []))}
    if rep.empty and not failed:
        return rep
    if rep.empty:
        rep = pd.DataFrame(columns=['place', 'uc_id', 'uc_name', 'name_similarity', 'admin_km2', 'uc_km2',
                                    'study_km2', 'download_km2', 'extent_kind', 'searched', 'city_limits'])
    shared = rep[rep.uc_id.notna()].groupby('uc_id').place.apply(list)
    flags = []
    for r in rep.itertuples():
        fl = []
        if r.admin_km2 is None or pd.isna(r.admin_km2):
            fl.append('study area = urban centre (configured)' if str(r.city_limits).startswith(
                'not used (urban centre chosen') else 'no city limits found (study area = urban centre)')
        if r.uc_id is None or pd.isna(r.uc_km2):
            fl.append('no urban centre found')
        elif r.name_similarity < 0.6:
            fl.append(f'urban centre is named "{r.uc_name}"')
        if r.uc_id is not None and len(shared.get(r.uc_id, [])) > 1:
            others = [p for p in shared[r.uc_id] if p != r.place]
            fl.append(f'same urban centre as {others}')
        if r.study_km2 is not None and r.study_km2 < 20:
            fl.append('study area under 20 km2')
        if r.admin_km2 and r.study_km2 is not None and r.study_km2 < 0.25 * r.admin_km2:
            fl.append('study area under 25% of city limits')
        if r.uc_km2 and r.admin_km2 and r.admin_km2 > 5 * r.uc_km2:
            fl.append('city limits over 5x the urban centre')
        if 'too large' in str(r.extent_kind):
            fl.append('download area = study area + buffer (union too large)')
        flags.append('; '.join(fl))
    rep['warnings'] = flags
    if failed:
        rep = pd.concat(
            [pd.DataFrame([dict(place=p, warnings=f'FAILED (no study area): {e}') for p, e in failed.items()]), rep],
            ignore_index=True)
    os.makedirs(os.path.dirname(out_csv) or '.', exist_ok=True)
    rep.to_csv(out_csv, index=False)
    if show:
        bad = rep[rep.warnings != '']
        print(f"\nBoundary check: {len(rep)} cities, {len(bad)} with warnings (full table: {out_csv})")
        for r in bad.itertuples():
            print(f"  {r.place:35s} {r.warnings}")
    return rep


# ---------------------------------------------------------------------------
# Many cities
# ---------------------------------------------------------------------------
def download_all(places=None, from_folder='Spatial', ucdb_path=None, ucdb_layer=None, street_dir='Street_2026',
                 spatial_dir='Spatial_2026', boundary_dir='Boundaries', osmium=None, keep_regions=False,
                 tags=None, buffer_m=2000.0, max_union_km2=4000.0, work=WORK, boundaries_only=False, queries=None,
                 uc_ids=None):
    """Streets and amenities of a list of named cities. queries and uc_ids as in osm_download.download_all."""
    """Boundaries for every place (Nominatim + GHSL), then streets and amenities from Geofabrik region files,
    region by region. Restart-safe: finished cities and downloaded regions are reused."""
    import osmnx as ox
    if not boundaries_only:
        osmium = find_osmium(osmium)
        print(f"osmium: {osmium}")
    tags = tags or od.TAGS
    if places is None:
        places = sorted(f[:-4] if f.lower().endswith('.pkl') else f for f in os.listdir(from_folder)
                        if not f.startswith('.') and not f.lower().endswith(('.csv', '.txt', '.json')))
    for d in (street_dir, spatial_dir, boundary_dir, work, 'Results'):
        os.makedirs(d, exist_ok=True)

    def log(place, part, status, secs, n=0):
        pd.DataFrame([dict(place=place, part=part, status=status, seconds=round(secs, 1), n=n,
                           utc=datetime.now(timezone.utc).isoformat(timespec='seconds'))]).to_csv(
            LOG, mode='a', header=not os.path.exists(LOG), index=False)

    # 1. boundaries (at most one search per second)
    bnd, failed = {}, {}
    queries, uc_ids = queries or {}, uc_ids or {}
    for i, place in enumerate(places, 1):
        b_path = os.path.join(boundary_dir, f'{place}.pkl')
        if os.path.exists(b_path):
            b = pd.read_pickle(b_path)
            if od.saved_boundaries_current(b, place, queries.get(place), uc_ids.get(place)):
                bnd[place] = b
                continue
            gone = od.remove_city_outputs(place, street_dir, spatial_dir)
            print(f"[boundary {i}/{len(places)}] {place}: new search ({od.fix_label(place, queries.get(place))}) "
                  f"or saved area under 1 km² -> rebuilding"
                  f"{'; removed ' + str(len(gone)) + ' old outputs' if gone else ''}", flush=True)
            os.remove(b_path)
        t0 = time.time()
        try:
            b = od.build_boundaries(place, ucdb_path, ucdb_layer, buffer_m, max_union_km2, queries.get(place),
                                    uc_ids.get(place))
            pd.to_pickle(b, b_path)
            bnd[place] = b
            a = dict(zip(b['role'], b['area_km2']))
            note = '' if 'admin' in a else '  (no city limits: study area = urban centre)'
            print(f"[boundary {i}/{len(places)}] {place}: city limits {a.get('admin', 0):,.0f} km², urban centre "
                  f"{a.get('uc', 0):,.0f} km², study area {a.get('main', 0):,.0f} km²{note}", flush=True)
            log(place, 'boundary', 'ok', time.time() - t0, len(b))
        except Exception as e:
            failed[place] = f'{type(e).__name__}: {str(e)[:200]}'
            print(f"[boundary {i}/{len(places)}] {place}: FAILED {failed[place]}", flush=True)
            log(place, 'boundary', f'failed: {failed[place]}', time.time() - t0)
        time.sleep(1.1)
    boundary_report(boundary_dir, failed=failed)
    if boundaries_only:
        return [p for p in places if p not in bnd]

    # 2. region file of every city
    todo = {p: b for p, b in bnd.items()
            if not (os.path.exists(os.path.join(street_dir, f"{p.split(',')[0].strip()}.pkl"))
                    and os.path.exists(os.path.join(spatial_dir, f'{p}.pkl')))}
    if not todo:
        print("all cities already have streets and amenities")
        return []
    regions = load_index(os.path.join(work, 'geofabrik_index.json'))
    groups, unplaced = {}, []
    for p, b in todo.items():
        extent = b.geometry.values[list(b['role']).index('extent')]
        r = choose_region(regions, _outline_points(extent))
        if r is None:
            unplaced.append(p)
        else:
            groups.setdefault(r['id'], (r, []))[1].append(p)
    if unplaced:
        print(f"no single Geofabrik region contains: {unplaced}")
    print(f"{len(todo)} cities in {len(groups)} region files", flush=True)

    # 3. one region after the other
    dates = []
    for gi, (rid, (region, members)) in enumerate(sorted(groups.items(), key=lambda kv: kv[0]), 1):
        print(f"\n[region {gi}/{len(groups)}] {region['name']}: {', '.join(members)}", flush=True)
        t0 = time.time()
        try:
            pbf = get_region_file(region, work)
        except Exception as e:
            for p in members:
                log(p, 'region file', f'failed: {type(e).__name__}: {str(e)[:200]}', time.time() - t0)
            print(f"    FAILED to get the region file: {e}", flush=True)
            continue
        snap = snapshot_date(osmium, pbf)
        for p in members:
            t1 = time.time()
            city = p.split(',')[0].strip()
            try:
                b = todo[p]
                extent = b.geometry.values[list(b['role']).index('extent')]
                ne, nf = extract_city(osmium, ox, pbf, p, extent, tags, os.path.join(street_dir, f'{city}.pkl'),
                                      os.path.join(spatial_dir, f'{p}.pkl'), work)
                print(f"    {p}: streets {ne if ne is not None else 'kept'}, amenities "
                      f"{nf if nf is not None else 'kept'} ({time.time() - t1:.0f} s)", flush=True)
                log(p, 'geofabrik', 'ok', time.time() - t1, (ne or 0) + (nf or 0))
                dates.append(dict(place=p, region=region['id'], osm_snapshot=snap))
            except Exception as e:
                print(f"    {p}: FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
                log(p, 'geofabrik', f'failed: {type(e).__name__}: {str(e)[:300]}', time.time() - t1)
        if not keep_regions:
            for f in (pbf, pbf + '.md5'):
                if os.path.exists(f):
                    os.remove(f)
    if dates:
        dp = os.path.join('Results', 'osm_snapshot_dates.csv')
        old = pd.read_csv(dp) if os.path.exists(dp) else pd.DataFrame()
        pd.concat([old, pd.DataFrame(dates)], ignore_index=True) \
            .drop_duplicates('place', keep='last').to_csv(dp, index=False)
    left = [p for p in places if not (os.path.exists(os.path.join(street_dir, f"{p.split(',')[0].strip()}.pkl"))
                                      and os.path.exists(os.path.join(spatial_dir, f'{p}.pkl')))]
    print(f"\nFinished: {len(places) - len(left)} of {len(places)} cities have streets and amenities.")
    if left:
        print(f"Still missing (see {LOG}): {left}")
    return left
