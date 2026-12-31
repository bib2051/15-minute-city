"""
osm_vintage.py - what is inside older OpenStreetMap downloads, and the tags that they lack.

The first downloads of this project (2023) contain only features with the tag amenity=*, so supermarkets, parks and
bus stops are missing. The Overpass API can also return the map of an earlier date. This script lists the tags in
the files, and downloads the missing tags for the date of each file.

    python extras/osm_vintage.py --inventory
    python extras/osm_vintage.py --fetch --date 2023-03-01 --cities Dallas Basel
"""
import argparse
import os
import re
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

try:                                    # the classes of the earlier circuity papers
    import extras_common            # noqa: F401  (sets the path to the other folders)
    from connector_sites import AMENITY_CLASSES as CIRCUITY_CLASSES
except Exception:                       # without them, only the new needs are counted
    CIRCUITY_CLASSES = {}

# ---------------------------------------------------------------------------
# Needs and their tags
# ---------------------------------------------------------------------------
BASKET_15MIN = {
    'Food supply': {'shop': ['supermarket', 'convenience', 'greengrocer', 'bakery', 'butcher'],
                    'amenity': ['marketplace']},
    'Healthcare': {'amenity': ['pharmacy', 'doctors', 'clinic', 'dentist', 'hospital', 'healthcare']},
    'Education & childcare': {'amenity': ['school', 'kindergarten', 'childcare']},
    'Transit': {'highway': ['bus_stop'],
                'public_transport': ['platform', 'station'],
                'railway': ['station', 'halt', 'tram_stop', 'subway_entrance'],
                'amenity': ['bus_station', 'ferry_terminal']},
    'Green space': {'leisure': ['park', 'playground']},
    'Culture & community': {'amenity': ['library', 'community_centre', 'social_centre', 'arts_centre',
                                        'cinema', 'theatre']},
    'Everyday services': {'amenity': ['bank', 'atm', 'post_office', 'townhall', 'money_transfer',
                                      'bureau_de_change']},
}
KEYS = ['amenity', 'shop', 'leisure', 'highway', 'public_transport', 'railway']


def extra_tags(basket=BASKET_15MIN):
    """The tags other than amenity=*, in the form that OSMnx expects."""
    out = {}
    for spec in basket.values():
        for k, vals in spec.items():
            if k != 'amenity':
                out.setdefault(k, set()).update(vals)
    return {k: sorted(v) for k, v in out.items()}


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------
_SKIP_EXTS = ('.csv', '.txt', '.json', '.xlsx', '.ipynb', '.png', '.md', '.py')


def _list_spatial(d):
    if not os.path.isdir(d):
        raise FileNotFoundError(f"Folder '{d}' not found (working directory is {os.getcwd()}).")
    return sorted(f for f in os.listdir(d) if not f.startswith(('.', '_')) and not f.lower().endswith(_SKIP_EXTS)
                  and os.path.isfile(os.path.join(d, f)))


def _stem(f):
    return f[:-4] if f.lower().endswith('.pkl') else f


def _city(f):
    return _stem(f).split(',')[0].strip()


def _file_date(path):
    return datetime.fromtimestamp(os.path.getmtime(path), tz=timezone.utc).date().isoformat()


def _select(files, cities):
    if not cities:
        return files
    want = {c.lower().strip() for c in ([cities] if isinstance(cities, str) else cities)}
    hit = [f for f in files if f.lower() in want or _stem(f).lower() in want or _city(f).lower() in want]
    missing = want - {x.lower() for f in hit for x in (f, _stem(f), _city(f))}
    if missing:
        print(f"  not found in the amenity folder: {sorted(missing)}")
    return hit


def _col(gdf, key):
    return gdf[key] if key in set(map(str, gdf.columns)) else None


def cache_dates(cache_dir='cache'):
    """Dates of the map in the stored answers of the Overpass API."""
    if not cache_dir or not os.path.isdir(cache_dir):
        return pd.Series([], dtype=str)
    stamps = []
    for f in os.listdir(cache_dir):
        if f.endswith('.json'):
            with open(os.path.join(cache_dir, f), 'rb') as fh:
                head = fh.read(4096).decode('utf-8', 'ignore')
            m = re.search(r'"timestamp_osm_base"\s*:\s*"([^"]+)"', head)
            if m:
                stamps.append(m.group(1))
    return pd.Series(sorted(stamps), dtype=str)


# ---------------------------------------------------------------------------
# 1. Inventory
# ---------------------------------------------------------------------------
def inventory(spatial_dir='Spatial', out_prefix='OSM_Inventory', cache_dir='cache', show=True):
    """Counts the features of every file by tag, and how many of them belong to each need. A feature without an
    amenity tag means that other tags were also downloaded. Writes two tables and returns them."""
    rows, values = [], {}
    for f in _list_spatial(spatial_dir):
        path = os.path.join(spatial_dir, f)
        r = dict(city=_city(f), file=f, file_date=_file_date(path))
        try:
            gdf = pd.read_pickle(path)
        except Exception as e:
            r['error'] = f"{type(e).__name__}: {str(e)[:150]}"
            rows.append(r)
            continue
        r['n_features'] = len(gdf)
        am = _col(gdf, 'amenity')
        for k in KEYS:
            s = _col(gdf, k)
            r[f'n_{k}'] = 0 if s is None else int(s.notna().sum())
            if k != 'amenity':
                r[f'n_{k}_without_amenity'] = (0 if s is None else
                                               int((s.notna() & (am.isna() if am is not None else True)).sum()))
        for cls, tags in CIRCUITY_CLASSES.items():
            r[f'current: {cls}'] = 0 if am is None else int(am.isin(tags).sum())
        for cls, spec in BASKET_15MIN.items():
            m = np.zeros(len(gdf), dtype=bool)
            for k, vals in spec.items():
                s = _col(gdf, k)
                if s is not None:
                    m |= s.isin(vals).to_numpy()
            r[f'15min: {cls}'] = int(m.sum())
        rows.append(r)
        if am is not None:
            for v, c in am.dropna().astype(str).value_counts().items():
                acc = values.setdefault(v, [0, 0])
                acc[0] += 1
                acc[1] += int(c)

    by_city = pd.DataFrame(rows)
    cur = {t: c for c, ts in CIRCUITY_CLASSES.items() for t in ts}
    new = {v: c for c, spec in BASKET_15MIN.items() for v in spec.get('amenity', [])}
    vals = pd.DataFrame([dict(amenity=v, n_cities=a[0], n_features=a[1], current_class=cur.get(v, ''),
                              basket_15min_class=new.get(v, '')) for v, a in values.items()],
                        columns=['amenity', 'n_cities', 'n_features', 'current_class', 'basket_15min_class'])
    vals = vals.sort_values(['n_cities', 'n_features'], ascending=False).reset_index(drop=True)
    by_city.to_csv(f'{out_prefix}_by_city.csv', index=False)
    vals.to_csv(f'{out_prefix}_amenity_values.csv', index=False)
    if show:
        _print_inventory(by_city, vals, cache_dates(cache_dir), out_prefix)
    return by_city, vals


def _print_inventory(by_city, vals, stamps, out_prefix):
    ok = by_city[by_city['error'].isna()] if 'error' in by_city.columns else by_city
    n = len(ok)
    print(f"{len(by_city)} amenity files, {n} readable, median {ok.n_features.median():.0f} features per city")
    d = pd.to_datetime(ok.file_date)
    print(f"File dates: {d.min().date()} to {d.max().date()}; by year: "
          f"{d.dt.year.value_counts().sort_index().to_dict()}")
    if len(stamps):
        print(f"OSMnx cache: {len(stamps)} Overpass responses, data dated {stamps.iloc[0]} to {stamps.iloc[-1]}")
    print("\nWas each key part of the 2023 query? (features carrying it without any amenity tag)")
    for k in KEYS[1:]:
        col = f'n_{k}_without_amenity'
        has = int((ok[f'n_{k}'] > 0).sum())
        alone = int((ok[col] > 0).sum())
        verdict = ('yes' if alone > 0.5 * n else 'no' if alone == 0 else 'partly')
        print(f"  {k:<17} present in {has:>4} cities, on its own in {alone:>4} -> queried: {verdict}")
    print("\nProposed 15-minute classes with what is already in the files:")
    for cls in BASKET_15MIN:
        c = ok[f'15min: {cls}']
        print(f"  {cls:<23} zero in {int((c == 0).sum()):>4} of {n} cities, median {c.median():.0f}")
    other = vals[(vals.current_class == '') & (vals.basket_15min_class == '')].head(25)
    if len(other):
        print("\nMost widespread amenity values in neither basket (check none is essential):")
        print('  ' + ', '.join(f"{a} ({c})" for a, c in zip(other.amenity, other.n_cities)))
    print(f"\nWritten: {out_prefix}_by_city.csv, {out_prefix}_amenity_values.csv")


# ---------------------------------------------------------------------------
# 2. Download of the missing tags
# ---------------------------------------------------------------------------
def _date_for(path, date, earliest='2022-01-01', latest='2024-12-31'):
    """Date for a city: the date of its file ('mtime'), if it lies between earliest and latest, or the given date."""
    if date is None:
        return None
    if date != 'mtime':
        return pd.Timestamp(date).strftime('%Y-%m-%dT00:00:00Z')
    d = _file_date(path)
    if earliest <= d <= latest:
        return f'{d}T00:00:00Z'
    raise ValueError(f"file date {d} is outside {earliest}..{latest} (files copied since?); "
                     f"pass date='YYYY-MM-DD' with the 2023 download date")


def _slim(gdf, tags):
    keep = [c for c in ['amenity', 'name', *tags] if c in set(map(str, gdf.columns))] + ['geometry']
    return gdf[keep]


def _empty():
    try:
        import geopandas as gpd
        return gpd.GeoDataFrame({'geometry': []}, geometry='geometry', crs='EPSG:4326')
    except ImportError:
        return pd.DataFrame({'geometry': []})


def fetch_extra(spatial_dir='Spatial', out_dir='Spatial_extra', date='mtime', cities=None, places=None,
                tags=None, overwrite=False, timeout_s=900, verbose=True):
    """Downloads the missing tags of every city for a date and writes them to out_dir. Finished cities are skipped.

    date      'mtime' (the date of the file), 'YYYY-MM-DD', or None for the map of today
    places    {name of the file: name for the search}, if they differ
    """
    import osmnx as ox
    tags = tags or extra_tags()
    places = {k.lower(): v for k, v in (places or {}).items()}
    files = _select(_list_spatial(spatial_dir), cities)
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, '_fetch_log.csv')
    fetch = getattr(ox, 'features_from_place', None) or getattr(ox, 'geometries_from_place')
    t_attr = 'requests_timeout' if hasattr(ox.settings, 'requests_timeout') else 'timeout'
    old_settings, old_timeout = ox.settings.overpass_settings, getattr(ox.settings, t_attr)
    log = []
    try:
        setattr(ox.settings, t_attr, timeout_s)
        for i, f in enumerate(files, 1):
            out = os.path.join(out_dir, f if f.lower().endswith('.pkl') else f + '.pkl')
            if os.path.exists(out) and not overwrite:
                if verbose:
                    print(f"[{i}/{len(files)}] {_stem(f)}: already done")
                continue
            place = places.get(f.lower()) or places.get(_stem(f).lower()) or places.get(_city(f).lower()) \
                or _stem(f)
            row = dict(file=f, place=place, osm_date='', status='', n_features=0, seconds=0.0,
                       logged=datetime.now().isoformat(timespec='seconds'))
            try:
                iso = _date_for(os.path.join(spatial_dir, f), date)
            except ValueError as e:
                row['status'] = f'skipped: {e}'
                log.append(row)
                print(f"[{i}/{len(files)}] {_stem(f)}: {row['status']}")
                continue
            row['osm_date'] = iso or 'current'
            ox.settings.overpass_settings = ('[out:json][timeout:{timeout}]' +
                                             (f'[date:"{iso}"]' if iso else '') + '{maxsize}')
            t0 = time.time()
            try:
                gdf = _slim(fetch(place, tags=tags), tags)
                row['status'] = 'ok'
            except Exception as e:
                if type(e).__name__ in ('InsufficientResponseError', 'EmptyOverpassResponse'):
                    gdf, row['status'] = _empty(), 'ok: no matching features'
                else:
                    row['status'] = f"error: {type(e).__name__}: {str(e)[:200]}"
                    gdf = None
            row['seconds'] = round(time.time() - t0, 1)
            if gdf is not None:
                pd.to_pickle(gdf, out)
                row['n_features'] = len(gdf)
                for k in tags:
                    s = _col(gdf, k)
                    row[f'n_{k}'] = 0 if s is None else int(s.notna().sum())
            log.append(row)
            if verbose:
                extra = ', '.join(f"{k} {row.get(f'n_{k}', 0)}" for k in tags) if gdf is not None else ''
                print(f"[{i}/{len(files)}] {_stem(f)} @ {row['osm_date'][:10]}: {row['status']} "
                      f"({row['seconds']} s) {extra}")
    finally:
        ox.settings.overpass_settings = old_settings
        setattr(ox.settings, t_attr, old_timeout)
        if log:
            new = pd.DataFrame(log)
            if os.path.exists(log_path):
                new = pd.concat([pd.read_csv(log_path), new], ignore_index=True)
            new.to_csv(log_path, index=False)
    return pd.DataFrame(log)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--inventory', action='store_true', help='list what the amenity files contain')
    ap.add_argument('--fetch', action='store_true', help='download the missing tags as of the 2023 date')
    ap.add_argument('--spatial', default='Spatial')
    ap.add_argument('--out', default='Spatial_extra')
    ap.add_argument('--date', default='mtime', help="'mtime' (default), YYYY-MM-DD, or 'current'")
    ap.add_argument('--cities', nargs='*', default=None)
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args(argv)
    if not (a.inventory or a.fetch):
        ap.error('choose --inventory and/or --fetch')
    if a.inventory:
        inventory(a.spatial)
    if a.fetch:
        fetch_extra(a.spatial, a.out, date=None if a.date == 'current' else a.date, cities=a.cities,
                    overwrite=a.overwrite)


def _in_notebook():
    return 'ipykernel' in sys.modules or any('ipykernel' in x for x in sys.argv[:1])


if __name__ == '__main__':
    if _in_notebook():
        print("osm_vintage loaded. Run: by_city, values = inventory()  then  fetch_extra(cities=['Dallas'])")
    else:
        main()
