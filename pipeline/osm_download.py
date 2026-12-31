"""
osm_download.py - boundaries, streets and amenities of a city from OpenStreetMap.

    parse_fix, build_boundaries    the study area of a city: its city limits, its urban center, and the larger area
                                   that is downloaded (2 km around it)
    download_all                   streets and amenities of a list of cities from the Overpass API

The cities of the paper are read from the region files of Geofabrik (osm_offline.py), which is much faster for
thousands of cities. The functions for the boundaries are used by both ways. For a few cities, the Overpass API is
enough:

    python osm_download.py --ucdb GHS_UCDB_THEME_GHSL_GLOBE_R2024A.gpkg

The API is a shared public service. This script sends one request at a time, stores every answer, and waits after a
refusal.

Output
    Boundaries/<city>.pkl       the outlines 'admin' (city limits), 'uc' (urban center), 'main' (study area) and
                                'extent'
    Street_2026/<city>.pkl      streets of the extent that can be walked
    Spatial_2026/<city>.pkl     amenities of the extent
"""
import argparse
import os
import sys
import time
from datetime import datetime, timezone

import pandas as pd

try:
    from minuteness import download_tags
    TAGS = download_tags()
except Exception:                       # minuteness.py is not in this folder
    TAGS = {'amenity': True, 'shop': ['bakery', 'butcher', 'convenience', 'greengrocer', 'supermarket'],
            'highway': ['bus_stop'], 'public_transport': ['platform', 'station'],
            'railway': ['halt', 'station', 'subway_entrance', 'tram_stop'],
            'leisure': ['fitness_centre', 'park', 'pitch', 'playground', 'sports_centre', 'swimming_pool']}
WAITS_S = (60, 300, 900)              # waiting times before the next attempts
# Public Overpass servers (OpenStreetMap wiki, October 2026). After a refusal, the next attempt uses the next server.
# Private.coffee asks to be told about large projects in advance.
OVERPASS_SERVERS = ['https://overpass-api.de/api', 'https://overpass.private.coffee/api',
                    'https://maps.mail.ru/osm/tools/overpass/api']
NO_RETRY = ('ValueError', 'TypeError', 'KeyError', 'CacheOnlyModeInterrupt'
            )  # the name is wrong, so another attempt does not help


def _configure(ox, cache_folder, timeout_s, overpass_url, max_query_km2=1000.0):
    """Settings of OSMnx: store every answer, wait for a free slot, and request large areas in pieces."""
    s = ox.settings
    s.use_cache = True
    s.cache_folder = cache_folder
    if hasattr(s, 'max_query_area_size'):
        s.max_query_area_size = max_query_km2 * 1e6   # large cities are requested in pieces
    if hasattr(s, 'overpass_rate_limit'):
        s.overpass_rate_limit = True              # wait for a free slot of the server
    setattr(s, 'requests_timeout' if hasattr(s, 'requests_timeout') else 'timeout', timeout_s)
    if overpass_url:
        s.overpass_url = overpass_url
    if hasattr(s, 'log_console'):
        s.log_console = False
    if hasattr(s, 'log_file'):                       # messages of OSMnx go to osmnx_logs/
        s.log_file = True
        if hasattr(s, 'logs_folder'):
            s.logs_folder = 'osmnx_logs'


def _call_with_deadline(fn, deadline_s):
    """Runs fn in a child process and stops it after deadline_s seconds, because OSMnx can wait forever for a busy
    server. On Windows, fn runs without this limit."""
    import multiprocessing as mp
    import tempfile
    if not deadline_s or 'fork' not in mp.get_all_start_methods():
        return fn()
    fd, path = tempfile.mkstemp(suffix='.pkl')
    os.close(fd)

    def child():
        try:
            out = ('ok', fn())
        except BaseException as e:            # the name of the error decides whether to try again
            out = ('err', type(e).__name__, str(e)[:500])
        pd.to_pickle(out, path)

    proc = mp.get_context('fork').Process(target=child, daemon=True)
    proc.start()
    proc.join(deadline_s)
    try:
        if proc.is_alive():
            proc.terminate()
            proc.join(10)
            raise TimeoutError(f'no answer within {deadline_s / 60:.0f} min')
        if proc.exitcode != 0 or os.path.getsize(path) == 0:
            raise RuntimeError(f'download process ended unexpectedly (exit code {proc.exitcode})')
        out = pd.read_pickle(path)
    finally:
        if os.path.exists(path):
            os.remove(path)
    if out[0] == 'err':
        raise type(out[1], (Exception,), {})(out[2])
    return out[1]


def _retry(fn, label, log, waits=None, on_retry=None):
    """Runs a download again after a pause if it fails. Returns the result, a status text and the time."""
    waits = WAITS_S if waits is None else waits
    for attempt in range(len(waits) + 1):
        if attempt and on_retry:
            on_retry(attempt)
        t0 = time.time()
        try:
            out = fn()
            return out, 'ok', time.time() - t0
        except Exception as e:
            if type(e).__name__ in ('InsufficientResponseError', 'EmptyOverpassResponse'):
                return None, 'ok: nothing matched', time.time() - t0
            msg = f"{type(e).__name__}: {str(e)[:160]}"
            if attempt == len(waits) or type(e).__name__ in NO_RETRY:
                return None, f'failed: {msg}', time.time() - t0
            print(f"      {label}: {msg} -> waiting {waits[attempt]} s, then retrying")
            log(label, f'retry after: {msg}', time.time() - t0, 0)
            time.sleep(waits[attempt])


def _empty_gdf():
    import geopandas as gpd
    return gpd.GeoDataFrame({'geometry': []}, geometry='geometry', crs='EPSG:4326')


# ---------------------------------------------------------------------------
# Study area
# ---------------------------------------------------------------------------
_LAYER_SHOWN = set()
_PERMANENT = set()


def _ucdb_layer(path, layer):
    """The layer of the GHSL file with the outlines."""
    if layer:
        return layer
    names = []
    try:
        import pyogrio
        names = [str(n) for n in pyogrio.list_layers(path)[:, 0]]
    except Exception:
        try:
            import fiona
            names = list(fiona.listlayers(path))
        except Exception:
            pass
    # the layer with the outlines and not the one with the centroids
    pick = ([n for n in names if 'THEME_GHSL' in n.upper()] + [n for n in names if 'CENTROID' not in n.upper()]
            + names)
    if names and path not in _LAYER_SHOWN:
        print(f"    urban-centre file layers: {names}; using '{pick[0]}' (pass ucdb_layer=... to change)")
        _LAYER_SHOWN.add(path)
    return pick[0] if names else None


def choose_urban_centre(candidates, point, admin):
    """Number (in the list) of the urban center that contains the point of the city, or else of the one that
    overlaps its city limits most. None if there is no overlap."""
    for i, c in enumerate(candidates):
        if point is not None and c.contains(point):
            return i
    overlap = [c.intersection(admin).area for c in candidates]
    if not overlap or max(overlap) <= 0:
        return None
    return int(max(range(len(overlap)), key=overlap.__getitem__))


def _first_col(cols, keys):
    """The first column whose name contains one of the keys."""
    for k in keys:
        hit = [c for c in cols if k.lower() in str(c).lower()]
        if hit:
            return hit[0]
    return None


URBAN_CENTRE = 'urban centre'


def parse_fix(place, fix=None):
    """How to search for the city limits. fix is None (search the name of the city), another search name, a list of
    areas that together form the city, or 'urban centre' (no city limits; 'urban centre: <name>' tells where it
    is). Returns the search names, whether only the urban center is used, and the name for its location."""
    if fix is None:
        return [place], False, place
    if isinstance(fix, (list, tuple)):
        return [str(q) for q in fix], False, str(fix[0])
    fix = str(fix).strip()
    if fix.lower().startswith(URBAN_CENTRE):
        at = fix[len(URBAN_CENTRE):].lstrip(' :').strip()
        return [], True, at or place
    return [fix], False, fix


def fix_label(place, fix=None):
    """Text that is stored with the boundaries, to notice a changed fix in the next run."""
    qs, uc_only, at = parse_fix(place, fix)
    return f'{URBAN_CENTRE}: {at}' if uc_only else ' + '.join(qs)


def saved_boundaries_current(b, place, fix=None, uc_id=None):
    """False if the stored boundaries must be made again: the search or the urban center has changed, or the area
    is smaller than 1 km2, which means that the search found the wrong place."""
    stored = str(b['query'].iloc[0]) if 'query' in b.columns and len(b) else place
    if stored != fix_label(place, fix):
        return False
    if uc_id is not None:
        got = b['uc_id'].iloc[0] if 'uc_id' in b.columns and len(b) else None
        try:
            if got is None or int(float(got)) != int(uc_id):
                return False
        except (TypeError, ValueError):
            return False
    a = dict(zip(b['role'], pd.to_numeric(b['area_km2'], errors='coerce')))
    return not (a.get('main', 0) < 1 or ('admin' in a and a['admin'] < 1))


def remove_city_outputs(place, street_dir='Street_2026', spatial_dir='Spatial_2026', processed_dir='Processed',
                        results_dir='Results'):
    """Deletes everything that was computed for a city whose study area has changed. Returns the deleted files."""
    import glob
    import shutil
    gone = []
    for f in (os.path.join(street_dir,
                           f"{place.split(',')[0].strip()}.pkl"), os.path.join(spatial_dir, f'{place}.pkl'),
              os.path.join(processed_dir, f'{place}.npz'), os.path.join(results_dir, 'curves', f'{place}.csv')):
        if os.path.exists(f):
            os.remove(f)
            gone.append(f)
    d = os.path.join(results_dir, 'Interventions', place)
    if os.path.isdir(d):
        shutil.rmtree(d)
        gone.append(d)
    for f in glob.glob(os.path.join(glob.escape(results_dir), 'per_city', '*', glob.escape(place) + '.csv')):
        os.remove(f)
        gone.append(f)
    keep_logs = ('pipeline_log.csv', 'boundary_check.csv')
    for f in glob.glob(os.path.join(results_dir, '*.csv')):
        if os.path.basename(f) in keep_logs:
            continue
        try:
            t = pd.read_csv(f)
        except Exception:
            continue
        if 'place' in t.columns and (t['place'] == place).any():
            t[t['place'] != place].to_csv(f, index=False)
            gone.append(f'{f} (rows)')
    return gone


def _area_or_none(ox, q):
    """The area that Nominatim finds for the name q, or None and the reason."""
    try:
        a = ox.geocode_to_gdf(q).iloc[:1]
    except Exception as e:
        if type(e).__name__ not in ('TypeError', 'ValueError', 'InsufficientResponseError'):
            raise
        return None, f"'{q}': no area found"
    g = a.geometry.values[0]
    if g.geom_type not in ('Polygon', 'MultiPolygon'):
        return None, f"'{q}': found as a {g.geom_type}"
    if a.to_crs(a.estimate_utm_crs()).geometry.values[0].area < 1e6:
        return None, f"'{q}': found as an area under 1 km2"
    return a, ''


def build_boundaries(place, ucdb_path=None, ucdb_layer=None, buffer_m=2000.0, max_union_km2=4000.0, query=None,
                     uc_id=None):
    """The outlines of a city in longitude and latitude: 'admin', 'uc', 'main' and 'extent'. query is a fix
    (parse_fix), and uc_id is the number of the urban center if the automatic match is wrong. If Nominatim knows
    only a point for the name, the study area is the urban center at this point."""
    import geopandas as gpd
    import osmnx as ox
    from shapely.geometry import Point
    from shapely.ops import unary_union
    queries, uc_only, at = parse_fix(place, query)
    found, why = [], []
    for q in queries:
        a, w = _area_or_none(ox, q)
        if a is None:
            why.append(w)
        else:
            found.append(a)
    if uc_only:
        why = ['urban centre chosen in the configuration']
    adm = None
    if found:
        adm = gpd.GeoDataFrame(geometry=[unary_union([a.geometry.values[0] for a in found])], crs='EPSG:4326')
        first = found[0]
        if {'lat', 'lon'} <= set(first.columns):
            lon, lat = float(first['lon'].iloc[0]), float(first['lat'].iloc[0])
        else:
            rp = first.geometry.values[0].representative_point()
            lon, lat = rp.x, rp.y
    else:
        try:
            lat, lon = ox.geocode(at)            # a point is enough to find the urban center
        except Exception:
            if at == place:
                raise
            lat, lon = ox.geocode(place)
    pt = gpd.GeoDataFrame(geometry=[Point(lon, lat)], crs='EPSG:4326')
    utm = (adm if adm is not None else pt).estimate_utm_crs()
    point = pt.to_crs(utm).geometry.values[0]
    admin = adm.to_crs(utm).geometry.values[0].buffer(0) if adm is not None else None
    pin, uc, uc_id, uc_name = uc_id, None, None, None
    if ucdb_path:
        layer = _ucdb_layer(ucdb_path, ucdb_layer)
        if pin is not None:
            cand = gpd.read_file(ucdb_path, layer=layer, where=f'ID_UC_G0 = {int(pin)}')
            if not len(cand):
                raise ValueError(f'urban centre ID_UC_G0 = {int(pin)} is not in {ucdb_path}')
        else:
            mask = adm if adm is not None else gpd.GeoDataFrame(
                geometry=pt.to_crs(utm).buffer(5000).to_crs('EPSG:4326').values, crs='EPSG:4326')
            cand = gpd.read_file(ucdb_path, layer=layer, mask=mask)
        if len(cand):
            cand = cand.to_crs(utm)
            k = 0 if pin is not None else choose_urban_centre(
                list(cand.geometry.values), point, admin if admin is not None else point.buffer(5000))
            if k is not None:
                uc = cand.geometry.values[k].buffer(0)
                idc = _first_col(cand.columns, ['ID_UC_G0', 'ID_HDC_G0', 'ID_UC', 'id'])
                nmc = _first_col(cand.columns, ['GC_UCN_MAI', 'UC_NM_MN', 'NAME_MAIN', 'name'])
                uc_id = None if idc is None else str(cand[idc].iloc[k])
                uc_name = None if nmc is None else str(cand[nmc].iloc[k])
    why = '; '.join(why)
    if admin is None and uc is None:
        raise ValueError(f"{why or 'no area found'} and no urban centre at its location; use another search name")
    if admin is None:
        main, union = uc, uc
    elif uc is None:
        main, union = admin, admin
    else:
        main = admin.intersection(uc)
        if main.is_empty:
            main = admin
        union = admin.union(uc)
    if union.area / 1e6 <= max_union_km2:
        extent, kind = union.buffer(buffer_m), 'city limits ∪ urban centre + buffer'
    else:
        extent, kind = main.buffer(buffer_m), 'study area + buffer (union too large)'
    rows = [('admin', admin), ('uc', uc), ('main', main), ('extent', extent)]
    rows = [(r, g) for r, g in rows if g is not None]
    if admin is None:
        limits = f'not used ({why}); study area = urban centre'
    else:
        limits = 'found' + (f' (not found: {why})' if why else '')
    out = gpd.GeoDataFrame({'role': [r for r, _ in rows], 'area_km2': [g.area / 1e6 for _, g in rows],
                            'extent_kind': kind, 'uc_id': uc_id, 'uc_name': uc_name, 'place': place,
                            'query': fix_label(place, query), 'city_limits': limits},
                           geometry=[g for _, g in rows], crs=utm).to_crs('EPSG:4326')
    return out


# ---------------------------------------------------------------------------
# Batch download
# ---------------------------------------------------------------------------
def download_all(places=None, from_folder='Spatial', ucdb_path=None, ucdb_layer=None, street_dir='Street_2026',
                 spatial_dir='Spatial_2026', boundary_dir='Boundaries', cache_folder='osmnx_cache', pause_s=30,
                 timeout_s=600, overpass_url=None, tags=None, waits=None, buffer_m=2000.0, max_union_km2=4000.0,
                 servers=None, passes=3, pass_pause_s=1800, max_query_km2=1000.0, deadline_min=60, queries=None,
                 uc_ids=None):
    """Boundaries, streets and amenities of every place ('City, Country').
    places        None takes the names of the files in from_folder
    ucdb_path     GHSL file with the urban centers; without it, the study area is the city limits
    queries       {place: fix}, see parse_fix
    uc_ids        {place: number of the urban center}
    servers       Overpass servers that are used in turn after a failure
    passes        how often the cities that failed are tried again
    deadline_min  time limit for one download"""
    import osmnx as ox
    servers = list(servers or ([overpass_url] if overpass_url else OVERPASS_SERVERS))
    _configure(ox, cache_folder, timeout_s, servers[0], max_query_km2)

    def switch(attempt):
        ox.settings.overpass_url = servers[attempt % len(servers)]
        print(f"      trying server {ox.settings.overpass_url}")

    if places is None:
        places = sorted(f[:-4] if f.lower().endswith('.pkl') else f for f in os.listdir(from_folder)
                        if not f.startswith('.') and not f.lower().endswith(('.csv', '.txt', '.json')))
    for n in range(1, passes + 1):
        todo = _download_pass(ox, places, ucdb_path, ucdb_layer, street_dir, spatial_dir, boundary_dir, pause_s,
                              tags, waits, buffer_m, max_union_km2, switch, n, deadline_min * 60, queries or {},
                              uc_ids or {})
        ox.settings.overpass_url = servers[0]
        if not todo:
            break
        if n < passes:
            print(f"Pass {n}: {len(todo)} cities incomplete; waiting {pass_pause_s} s before pass {n + 1}")
            time.sleep(pass_pause_s)
        else:
            print(f"Incomplete after {passes} passes: {todo}  (rerun later; finished cities are skipped)")
    if _PERMANENT:
        print(f"Place names to fix (not found or not an area): {sorted(_PERMANENT)}")
    return todo


def _download_pass(ox, places, ucdb_path, ucdb_layer, street_dir, spatial_dir, boundary_dir, pause_s, tags,
                   waits, buffer_m, max_union_km2, switch, pass_no, deadline_s=3600, queries=None, uc_ids=None):
    """One attempt for every city in the list. Returns the cities that failed."""
    queries, uc_ids = queries or {}, uc_ids or {}
    tags = tags or TAGS
    if not ucdb_path and pass_no == 1:
        print("NOTE: no ucdb_path given -> study area = city limits only. Pass the GHS-UCDB file for the paper.")
    for d in (street_dir, spatial_dir, boundary_dir):
        os.makedirs(d, exist_ok=True)
    log_path = 'download_log.csv'

    def log(label, status, secs, n):
        row = pd.DataFrame([dict(place=label.split(' | ')[0], part=label.split(' | ')[-1], status=status,
                                 seconds=round(secs, 1), n=n,
                                 utc=datetime.now(timezone.utc).isoformat(timespec='seconds'))])
        row.to_csv(log_path, mode='a', header=not os.path.exists(log_path), index=False)

    graph_fn = ox.graph_from_polygon
    feat_fn = getattr(ox, 'features_from_polygon', None) or getattr(ox, 'geometries_from_polygon')
    for i, place in enumerate(places, 1):
        city = place.split(',')[0].strip()
        b_path = os.path.join(boundary_dir, f'{place}.pkl')
        st_path = os.path.join(street_dir, f'{city}.pkl')
        sp_path = os.path.join(spatial_dir, f'{place}.pkl')
        if all(os.path.exists(p) for p in (b_path, st_path, sp_path)) and saved_boundaries_current(
                pd.read_pickle(b_path), place, queries.get(place), uc_ids.get(place)):
            print(f"[{i}/{len(places)}] {place}: done earlier")
            continue
        print(f"[{i}/{len(places)}] {place}")
        bnd = pd.read_pickle(b_path) if os.path.exists(b_path) else None
        if bnd is not None and not saved_boundaries_current(bnd, place, queries.get(place), uc_ids.get(place)):
            gone = remove_city_outputs(place, street_dir, spatial_dir)
            print(f"    boundary fix changed or saved area under 1 km² -> rebuilding"
                  f"{'; removed ' + str(len(gone)) + ' old outputs' if gone else ''}")
            bnd = None
        if bnd is None:
            bnd, status, secs = _retry(
                lambda: build_boundaries(place, ucdb_path, ucdb_layer, buffer_m, max_union_km2, queries.get(place),
                                         uc_ids.get(place)),
                f'{place} | boundary', log, waits, switch)
            if bnd is None:
                if status.startswith('ok') or any(t in status for t in NO_RETRY):
                    _PERMANENT.add(place)                 # the name is the problem, so do not try again
                log(f'{place} | boundary', 'failed: place not found' if status.startswith('ok') else status, secs, 0)
                print(f"    boundary {status}; skipping this city (check the place name)")
                continue
            log(f'{place} | boundary', status, secs, len(bnd))
            pd.to_pickle(bnd, b_path)
            a = dict(zip(bnd['role'], bnd['area_km2']))
            print(f"    city limits {a.get('admin', 0):,.0f} km², urban centre {a.get('uc', 0):,.0f} km², "
                  f"study area {a.get('main', 0):,.0f} km², download {a.get('extent', 0):,.0f} km²")
        extent = bnd.geometry.values[list(bnd['role']).index('extent')]
        for part, path, fn in (
                ('streets', st_path, lambda: ox.graph_to_gdfs(graph_fn(extent, network_type='walk'), nodes=False)),
                ('amenities', sp_path, lambda: feat_fn(extent, tags=tags))):
            if os.path.exists(path):
                continue
            gdf, status, secs = _retry(lambda f=fn: _call_with_deadline(f, deadline_s), f'{place} | {part}', log,
                                       waits, switch)
            if gdf is None and status.startswith('ok'):
                gdf = _empty_gdf()
            if gdf is not None:
                pd.to_pickle(gdf, path)
            log(f'{place} | {part}', status, secs, 0 if gdf is None else len(gdf))
            print(f"    {part}: {status}, {0 if gdf is None else len(gdf):,} rows, {secs:.0f} s")
        if i < len(places):
            time.sleep(pause_s)
    todo = [p for p in places if p not in _PERMANENT and not all(os.path.exists(x) for x in (
        os.path.join(boundary_dir, f'{p}.pkl'), os.path.join(street_dir, f"{p.split(',')[0].strip()}.pkl"),
        os.path.join(spatial_dir, f'{p}.pkl')))]
    print(f"Pass {pass_no} finished: {len(places) - len(todo)} of {len(places)} cities complete. Log: {log_path}")
    return todo


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--places', nargs='*', default=None, help='"City, Country" names; default: --from-folder')
    ap.add_argument('--from-folder', default='Spatial')
    ap.add_argument('--ucdb', default=None, help='GHS-UCDB R2024A GeoPackage')
    ap.add_argument('--ucdb-layer', default=None)
    ap.add_argument('--pause', type=float, default=30)
    ap.add_argument('--overpass-url', default=None, help='another Overpass server, if the main one is busy')
    a = ap.parse_args(argv)
    download_all(a.places, a.from_folder, a.ucdb, a.ucdb_layer, pause_s=a.pause, overpass_url=a.overpass_url)



if __name__ == '__main__':
    if 'ipykernel' in sys.modules:
        print(
            "osm_download loaded. Run: download_all(['Dallas, USA'], ucdb_path=...)  then  "
            "download_all(ucdb_path=...)"
        )
    else:
        main()
