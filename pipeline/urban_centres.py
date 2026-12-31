"""
urban_centres.py - the cities of the study: all urban centers of the GHSL database (GHS-UCDB R2024A).

An urban center is the study area itself, so all cities have the same definition of a boundary. For some well-known
cities the city limits are also stored, as another boundary for a robustness check ('boundary=admin').

    catalogue   Results/urban_centres.csv with the name, country, population, area, income group and region of
                every urban center, and Study_areas/<key>.pkl with its outline and the outline of the download area
                (2 km larger). The key of a city is 'UC<number> <name>, <country>', for example 'UC6090 Dhaka,
                Bangladesh'.
    build       downloads, processes and measures the cities. Large cities come first, and cities in the same
                region file of Geofabrik are done together: the file is downloaded once, the cities are cut out
                with osmium, and the rest runs in parallel. Region files and pieces are deleted after use, so the
                disk does not fill up.
    run_stage   runs the null models, the test with deleted amenities, or the placement rules in parallel

run_pipeline.py calls these functions. Finished cities are skipped, so the same command can be started again.
"""
import multiprocessing as mp
import os
import re
import shutil
import time
import unicodedata
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import minuteness as mn
import osm_download as od
import osm_offline as oo

STUDY_DIR = 'Study_areas'
NAMED_DIR = 'Boundaries'
STREET_DIR, SPATIAL_DIR = 'Street_2026', 'Spatial_2026'
CATALOGUE = os.path.join('Results', 'urban_centres.csv')
REGIONS = os.path.join('Results', 'region_assignment_v2.csv')   # cities at a border can need several region files
LOG = os.path.join('Results', 'build_log.csv')
TASK_LOG = os.path.join('Results', 'pipeline_log.csv')

# beginnings of the column names in the GHSL file (the year follows: 2025, or the latest year)
COLS = {'uc_id': 'ID_UC_G0', 'name': 'GC_UCN_MAI', 'country': 'GC_CNT_GAD', 'pop': 'GC_POP_TOT',
        'area_km2': 'GC_UCA_KM2', 'income': 'GC_DEV_WIG', 'sdg_region': 'GC_DEV_USR',
        'plausibility': 'GC_PLS_SCR', 'builtup_m2': 'GH_BUS_TOT', 'lon': 'GC_UCC_LON', 'lat': 'GC_UCC_LAT',
        'capital': 'GC_UCM_CAP'}


# ---------------------------------------------------------------------------
# Names and the catalogue
# ---------------------------------------------------------------------------
def _col(columns, prefix, year=2025):
    """Name of a column for a year, or for the latest year before it."""
    cols = [str(c) for c in columns]
    if prefix in cols:
        return prefix
    if f'{prefix}_{year}' in cols:
        return f'{prefix}_{year}'
    hits = sorted(c for c in cols if c.startswith(prefix + '_') and re.fullmatch(r'\d{4}', c[len(prefix) + 1:]))
    older = [c for c in hits if int(c[-4:]) <= year]
    return (older or hits or [None])[-1]


def _clean(t):
    t = re.sub(r'[\\/:*?"<>|,\n\r\t]+', ' ', str(t))
    return re.sub(r'\s+', ' ', t).strip()


def make_key(uc_id, name, country):
    """Name of a city that is unique and safe as a file name: 'UC6090 Dhaka, Bangladesh'."""
    return f"UC{int(uc_id)} {_clean(name)[:60]}, {_clean(country)[:40]}"


def _norm(t):
    t = unicodedata.normalize('NFKD', str(t)).encode('ascii', 'ignore').decode().lower()
    return re.sub(r'[^a-z0-9]+', '', t)


def _utm_epsg(lon, lat):
    """Number of the UTM zone."""
    zone = np.clip(np.floor((np.asarray(lon) + 180) / 6).astype(int) + 1, 1, 60)
    return np.where(np.asarray(lat) >= 0, 32600 + zone, 32700 + zone)


def _named_city_limits(named_dir=NAMED_DIR):
    """{number of the urban center: (name of the city, its city limits)} for the cities with stored city limits. If
    two of them lie in one urban center, the one that gives the urban center its name is kept."""
    out = {}
    if not os.path.isdir(named_dir):
        return out
    for f in sorted(os.listdir(named_dir)):
        if not f.endswith('.pkl'):
            continue
        try:
            b = pd.read_pickle(os.path.join(named_dir, f))
        except Exception:
            continue
        roles = list(b['role'])
        if 'admin' not in roles or 'uc_id' not in b.columns or pd.isna(b['uc_id'].iloc[0]):
            continue
        uid = int(float(b['uc_id'].iloc[0]))
        place = f[:-4]
        named_after = _norm(place.split(',')[0]) in _norm(b['uc_name'].iloc[0]) if 'uc_name' in b.columns else False
        label = str(b['query'].iloc[0]) if 'query' in b.columns else place
        if uid not in out or (named_after and not out[uid][3]):
            out[uid] = (place, b.geometry.values[roles.index('admin')], label, named_after)
    return {k: v[:3] for k, v in out.items()}


def build_catalogue(ucdb, layer=None, study_dir=STUDY_DIR, named_dir=NAMED_DIR, buffer_m=2000.0, out_csv=CATALOGUE,
                    verbose=True):
    """Writes the catalogue and one file with outlines per urban center. Files that did not change are not written
    again."""
    import geopandas as gpd
    layer = od._ucdb_layer(ucdb, layer)
    try:                                       # only these columns, because the file has about 550
        import pyogrio
        fields = list(pyogrio.read_info(ucdb, layer=layer)['fields'])
        want = [c for c in (_col(fields, v) for v in COLS.values()) if c]
        g = gpd.read_file(ucdb, layer=layer, columns=want)
    except Exception:
        g = gpd.read_file(ucdb, layer=layer)
    cols = {k: _col(g.columns, v) for k, v in COLS.items()}
    miss = [COLS[k] for k in ('uc_id', 'name', 'country', 'pop') if cols[k] is None]
    if miss:
        raise KeyError(f"{ucdb} (layer {layer}) has no {miss}; columns are e.g. {list(g.columns)[:20]}")
    cat = pd.DataFrame({k: g[c].to_numpy() for k, c in cols.items() if c is not None})
    cat['uc_id'] = pd.to_numeric(cat['uc_id']).astype(int)
    for k in ('pop', 'area_km2', 'plausibility', 'builtup_m2', 'lon', 'lat'):
        if k in cat:
            cat[k] = pd.to_numeric(cat[k].replace('-', np.nan), errors='coerce')
    g = g.to_crs('EPSG:4326')
    if 'lon' not in cat or cat['lon'].isna().any():
        rp = g.geometry.representative_point()
        cat['lon'] = cat['lon'].fillna(pd.Series(rp.x.to_numpy())) if 'lon' in cat else rp.x.to_numpy()
        cat['lat'] = cat['lat'].fillna(pd.Series(rp.y.to_numpy())) if 'lat' in cat else rp.y.to_numpy()
    cat['key'] = [make_key(i, n, c) for i, n, c in zip(cat.uc_id, cat.name, cat.country)]
    named = _named_city_limits(named_dir)
    cat['named_city'] = [named[i][0] if i in named else '' for i in cat.uc_id]
    os.makedirs(study_dir, exist_ok=True)
    epsg = _utm_epsg(cat['lon'].to_numpy(), cat['lat'].to_numpy())
    written = changed = 0
    for code in np.unique(epsg):
        idx = np.flatnonzero(epsg == code)
        gz = g.iloc[idx].to_crs(int(code))
        for i, geom in zip(idx, gz.geometry.values):
            key, uid = cat.key.iat[i], int(cat.uc_id.iat[i])
            path = os.path.join(study_dir, f'{key}.pkl')
            want = f'{named[uid][0]} ({named[uid][2]})' if uid in named else 'not used'
            if os.path.exists(path):
                try:
                    old = pd.read_pickle(path)
                    if 'city_limits' in old.columns and str(old['city_limits'].iloc[0]) == want:
                        continue
                except Exception:
                    pass
                od.remove_city_outputs(key, STREET_DIR, SPATIAL_DIR)
                changed += 1
            uc = geom.buffer(0)
            rows = [('uc', uc), ('main', uc), ('extent', uc.buffer(buffer_m))]
            if uid in named:
                adm = gpd.GeoSeries([named[uid][1]], crs='EPSG:4326').to_crs(int(code)).values[0].buffer(0)
                part = adm.intersection(uc)
                if not part.is_empty and part.area > 1e5:
                    rows.append(('admin', part))
            out = gpd.GeoDataFrame({'role': [r for r, _ in rows], 'area_km2': [x.area / 1e6 for _, x in rows],
                                    'extent_kind': 'urban centre + buffer', 'uc_id': str(uid),
                                    'uc_name': str(cat.name.iat[i]), 'place': key, 'query': 'GHSL urban centre',
                                    'city_limits': want},
                                   geometry=[x for _, x in rows], crs=int(code)).to_crs('EPSG:4326')
            pd.to_pickle(out, path)
            written += 1
    cat = cat.sort_values('pop', ascending=False).reset_index(drop=True)
    os.makedirs(os.path.dirname(out_csv) or '.', exist_ok=True)
    cat.to_csv(out_csv, index=False)
    if verbose:
        print(f"catalogue: {len(cat):,} urban centres in {cat.country.nunique()} countries -> {out_csv}; "
              f"{written:,} study-area files written ({changed} changed), {len(named)} with city limits")
    return cat


def load_catalogue(path=CATALOGUE):
    """The list of all urban centers."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run  python run_pipeline.py catalogue  first")
    cat = pd.read_csv(path, keep_default_na=False, na_values=[''])
    cat['named_city'] = cat['named_city'].fillna('') if 'named_city' in cat else ''
    return cat


def resolve(names, cat):
    """Keys of the cities for names such as 'Dallas', 'Paris, France' or '6090'. The largest match is taken."""
    out = []
    for n in names:
        s = str(n).strip()
        if s in set(cat.key):
            out.append(s)
            continue
        m = re.fullmatch(r'(?:UC)?(\d+)', s)
        if m:
            hit = cat[cat.uc_id == int(m.group(1))]
        else:
            city, _, country = s.partition(',')
            hit = cat[cat.name.map(_norm) == _norm(city)]
            if country.strip():
                c = _norm(country.replace('USA', 'United States').replace('UK', 'United Kingdom'))
                hit = hit[hit.country.map(_norm).str.contains(c, regex=False)] if len(hit) else hit
            if hit.empty:
                hit = cat[cat.named_city.map(lambda x: _norm(str(x).split(',')[0])) == _norm(city)]
        if hit.empty:
            print(f"  '{s}': no urban centre with that name in the catalogue")
            continue
        k = hit.sort_values('pop', ascending=False).key.iloc[0]
        if len(hit) > 1:
            print(f"  '{s}': {len(hit)} urban centres match; using the largest, {k}")
        out.append(k)
    return out


# ---------------------------------------------------------------------------
# Regions
# ---------------------------------------------------------------------------
def _extent(key, study_dir=STUDY_DIR, role='extent'):
    """An outline of a city from its file in Study_areas/."""
    b = pd.read_pickle(os.path.join(study_dir, f'{key}.pkl'))
    return b.geometry.values[list(b['role']).index(role)]


def assign_regions(keys, regions, study_dir=STUDY_DIR, path=REGIONS):
    """{key: region file of Geofabrik that holds the city and its buffer}. The result is stored."""
    known = {}
    if os.path.exists(path):
        t = pd.read_csv(path, keep_default_na=False)
        known = dict(zip(t.key, t.region))
    new = [k for k in keys if k not in known]
    if new:
        print(f"  finding the region file of {len(new):,} urban centres ...", flush=True)
        for k in new:
            try:
                rs = oo.choose_region_set(regions, oo._outline_points(_extent(k, study_dir)))
                known[k] = '+'.join(sorted(r['id'] for r in rs))
            except Exception as e:
                known[k] = ''
                print(f"    {k}: {type(e).__name__}: {e}")
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        pd.DataFrame({'key': list(known), 'region': list(known.values())}).to_csv(path, index=False)
    return {k: known.get(k, '') for k in keys}


# ---------------------------------------------------------------------------
# One city (runs in a worker process)
# ---------------------------------------------------------------------------
def _street_path(key):
    """File with the streets of a city."""
    return os.path.join(STREET_DIR, f"{key.split(',')[0].strip()}.pkl")


def build_one(job):
    """From the cut-out map of a city to its processed file and its measures."""
    t0 = time.time()
    key = job['key']
    tmp = os.path.join(job['work'], 'tmp', f'{os.getpid()}')
    st, sp = _street_path(key), os.path.join(SPATIAL_DIR, f'{key}.pkl')
    res = dict(place=key, region=job.get('region', ''), status='ok')
    try:
        import osmnx as ox
        b = pd.read_pickle(os.path.join(job['study_dir'], f'{key}.pkl'))
        roles = list(b['role'])
        extent, uc = b.geometry.values[roles.index('extent')], b.geometry.values[roles.index('uc')]
        ne, nf = oo.city_from_cut(job['osmium'], ox, job['cut'], extent, job['tags'], st, sp, tmp)
        extra = dict(osm_snapshot=job.get('snapshot', ''), region=job.get('region', ''))
        try:
            extra.update(oo.building_area(job['osmium'], job['cut'], uc, tmp))
        except Exception as e:
            res['building_note'] = f'{type(e).__name__}: {str(e)[:120]}'
        mn.process_city(key, STREET_DIR, SPATIAL_DIR, job['study_dir'], pop_raster=job.get('pop'), verbose=False,
                        extra_meta=extra)
        mn.city_metrics(key)
        res.update(edges=ne, amenities=nf, osm_building_km2=extra.get('osm_building_km2'))
    except Exception as e:
        res['status'] = f'{type(e).__name__}: {str(e)[:300]}'
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        for f in ([] if job.get('keep') else [st, sp]) + [job['cut']]:
            if f and os.path.exists(f):
                os.remove(f)
    res['seconds'] = round(time.time() - t0, 1)
    return res


def _pool_map(fn, jobs, workers, big=()):
    """Runs fn over the jobs in worker processes. Very large cities run first and one at a time, because they need
    much memory. Every job has its own process, which gives its memory back after the city."""
    ctx = mp.get_context('fork') if 'fork' in mp.get_all_start_methods() else mp.get_context()
    big = set(big)
    first = [j for j in jobs if j['key'] in big]
    rest = [j for j in jobs if j['key'] not in big]
    for group, n in ((first, 1), (rest, max(1, int(workers)))):
        if not group:
            continue
        if n == 1 and len(group) == 1 and ctx.get_start_method() != 'fork':
            yield fn(group[0])
            continue
        with ctx.Pool(min(n, len(group)), maxtasksperchild=1) as pool:
            for r in pool.imap_unordered(fn, group):
                yield r


def _log(row, path=LOG):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    row = {**row, 'utc': datetime.now(timezone.utc).isoformat(timespec='seconds')}
    pd.DataFrame([row]).to_csv(path, mode='a', header=not os.path.exists(path), index=False)


def _failures(path=LOG):
    """How often every city has failed."""
    if not os.path.exists(path):
        return {}
    t = pd.read_csv(path, usecols=['place', 'status'])
    return t[t.status != 'ok'].groupby('place').size().to_dict()


def is_built(key):
    """True if the city has its measures."""
    return os.path.exists(mn.per_city_csv('city_metrics', key))


# ---------------------------------------------------------------------------
# The build: tiers -> regions -> batches -> workers
# ---------------------------------------------------------------------------
def build(only=None, tiers=(1_000_000, 100_000, 0), workers=4, extract_batch=50, big_km2=1500.0, osmium=None,
          pop_raster=None, keep_downloads=False, keep_regions=False, min_free_gb=40.0, max_attempts=2,
          work=oo.WORK, study_dir=STUDY_DIR, tags=None):
    """Downloads, processes and measures the cities (all of them, or only these keys). Finished cities are skipped."""
    cat = load_catalogue()
    pop = dict(zip(cat.key, cat['pop']))
    area = dict(zip(cat.key, cat.area_km2)) if 'area_km2' in cat else {}
    keys = list(cat.key) if only is None else list(only)
    tags = tags or od.TAGS
    osmium = oo.find_osmium(osmium)
    for d in (STREET_DIR, SPATIAL_DIR, work, 'Results'):
        os.makedirs(d, exist_ok=True)

    # processed earlier, but without measures
    for k in keys:
        if not is_built(k) and os.path.exists(mn.npz_path(k)):
            try:
                mn.city_metrics(k)
            except Exception as e:
                print(f"  {k}: measures failed: {e}")

    fails = _failures()
    gave_up = [k for k in keys if not is_built(k) and fails.get(k, 0) >= max_attempts]
    if gave_up:
        print(f"  {len(gave_up)} urban centres failed {max_attempts} times and are skipped "
              f"(see {LOG}; raise MAX_ATTEMPTS to retry): {gave_up[:5]}{' ...' if len(gave_up) > 5 else ''}")
    regions = oo.load_index(os.path.join(work, 'geofabrik_index.json'))
    by_id = {r['id']: r for r in regions}

    def region_of(rid):                        # 'a+b' means that several files are joined
        if '+' not in rid:
            return by_id[rid]
        parts = [by_id[x] for x in rid.split('+')]
        return dict(id=rid, name=' + '.join(p['name'] for p in parts), parts=parts, parent='merged',
                    url=parts[0]['url'])
    assign = assign_regions([k for k in keys if not is_built(k)], regions, study_dir)
    unplaced = [k for k, r in assign.items() if not r]
    if unplaced:
        print(f"  {len(unplaced)} urban centres lie in no single Geofabrik region file and are skipped: "
              f"{unplaced[:5]}{' ...' if len(unplaced) > 5 else ''}")
    thresholds = sorted(tiers, reverse=True) if tiers else [0]
    gave_up = set(gave_up)                     # and cities that fail in this run
    for t in thresholds:
        todo = [k for k in keys if pop.get(k, 0) >= t and not is_built(k) and k not in gave_up and assign.get(k)]
        if not todo:
            print(
                f"\n=== tier: at least {t:,.0f} people: nothing left to build (failed cities are retried on the "
                f"next run)",
                flush=True)
            continue
        groups = {}
        for k in todo:
            groups.setdefault(assign[k], []).append(k)
        order = sorted(groups, key=lambda r: -max(pop.get(k, 0) for k in groups[r]))
        print(f"\n=== tier: at least {t:,.0f} people -- {len(todo):,} urban centres in {len(groups)} region files",
              flush=True)
        for gi, rid in enumerate(order, 1):
            region = region_of(rid)
            members = [k for k in groups[rid] if not is_built(k)]
            if region.get('parent') is None:       # the file of a whole continent: do all its cities now
                members += [k for k, r in assign.items() if r == rid and k not in members and not is_built(k)
                            and k not in gave_up]
            members = [k for k in members if k not in gave_up]
            if not members:
                continue
            members.sort(key=lambda k: -pop.get(k, 0))
            free = shutil.disk_usage('.').free / 1e9
            need = 0
            for part in region.get('parts', [region]):
                if not os.path.exists(os.path.join(work, part['url'].rsplit('/', 1)[-1])):
                    need += oo.remote_size(part['url']) / 1e9 * (2 if 'parts' in region else 1)
            if free - need < min_free_gb:
                print(f"\nSTOPPED: {free:.0f} GB free, the {region['name']} file needs {need:.1f} GB and at least "
                      f"{min_free_gb:.0f} GB must stay free (MIN_FREE_GB). Free some space and run the same command "
                      f"again.", flush=True)
                return
            print(f"\n[{gi}/{len(order)}] {region['name']}: {len(members)} urban centres "
                  f"(largest {members[0]})", flush=True)
            t0 = time.time()
            try:
                if 'parts' in region:
                    files = [oo.get_region_file(part, work) for part in region['parts']]
                    pbf = oo.merge_files(
                        osmium, files,
                        os.path.join(work, 'merged_' + re.sub(r'[^A-Za-z0-9]+', '_', rid)[:80] + '.osm.pbf'))
                    if not keep_regions:
                        for f in files:
                            for g in (f, f + '.md5'):
                                if os.path.exists(g):
                                    os.remove(g)
                else:
                    pbf = oo.get_region_file(region, work)
            except Exception as e:
                print(f"    FAILED to get the region file: {e}", flush=True)
                for k in members:
                    _log(dict(place=k, region=rid, status=f'region file: {type(e).__name__}: {str(e)[:200]}'))
                    gave_up.add(k)
                continue
            snap = oo.snapshot_date(osmium, pbf)
            cut_dir = os.path.join(work, 'cuts')
            ok = 0
            for b0 in range(0, len(members), extract_batch):
                chunk = members[b0:b0 + extract_batch]
                try:
                    cuts = oo.batch_extract(osmium, pbf, [(k, _extent(k, study_dir)) for k in chunk], cut_dir,
                                            batch=extract_batch)
                except Exception as e:
                    print(f"    cutting out failed: {e}", flush=True)
                    for k in chunk:
                        _log(dict(place=k, region=rid, status=f'cut: {type(e).__name__}: {str(e)[:200]}'))
                        gave_up.add(k)
                    continue
                jobs = [dict(key=k, cut=cuts[k], region=rid, snapshot=snap, osmium=osmium, tags=tags, work=work,
                             study_dir=study_dir, pop=pop_raster, keep=keep_downloads) for k in chunk]
                big = [k for k in chunk if area.get(k, 0) > big_km2]
                for r in _pool_map(build_one, jobs, workers, big):
                    _log(r)
                    if r['status'] != 'ok':
                        gave_up.add(r['place'])
                    ok += r['status'] == 'ok'
                    mark = 'ok' if r['status'] == 'ok' else 'FAILED ' + r['status'][:150]
                    print(f"    {r['place']}: {mark} ({r['seconds']:.0f} s)", flush=True)
            print(f"    region done: {ok}/{len(members)} ok in {(time.time() - t0) / 60:.0f} min", flush=True)
            if not keep_regions:
                for f in (pbf, pbf + '.md5'):
                    if os.path.exists(f):
                        os.remove(f)
    n = sum(is_built(k) for k in keys)
    print(f"\nBuilt: {n:,} of {len(keys):,} urban centres (log: {LOG})", flush=True)


# ---------------------------------------------------------------------------
# Later stages in parallel
# ---------------------------------------------------------------------------
def _task(job):
    """One city of run_stage()."""
    t0 = time.time()
    fn = {'null': mn.null_model, 'thinning': mn.thinning, 'interventions': mn.run_interventions}[job['stage']]
    try:
        fn(job['key'], **job['kw'])
        status = 'ok'
    except Exception as e:
        status = f'{type(e).__name__}: {str(e)[:300]}'
    return dict(place=job['key'], stage=job['label'], status=status, seconds=round(time.time() - t0, 1))


def run_stage(stage, keys, kw_for, workers=4, big_km2=1500.0, label=None):
    """Runs 'null', 'thinning' or 'interventions' for these cities in parallel, the largest ones first.
    kw_for(key) gives the arguments for a city."""
    cat = load_catalogue()
    area = dict(zip(cat.key, cat.area_km2)) if 'area_km2' in cat else {}
    pop = dict(zip(cat.key, cat['pop']))
    keys = sorted([k for k in keys if os.path.exists(mn.npz_path(k))], key=lambda k: -pop.get(k, 0))
    label = label or stage
    jobs = [dict(key=k, stage=stage, label=label, kw=kw_for(k)) for k in keys]
    big = [k for k in keys if area.get(k, 0) > big_km2]
    print(f"[{label}] {len(jobs):,} urban centres, {workers} workers", flush=True)
    done = 0
    for r in _pool_map(_task, jobs, workers, big):
        done += 1
        _log({'place': r['place'], 'stage': r['stage'], 'status': r['status'], 'seconds': r['seconds']}, TASK_LOG)
        if r['status'] != 'ok' or done % 50 == 0 or done == len(jobs):
            print(f"  [{label} {done}/{len(jobs)}] {r['place']}: {r['status'][:150]}", flush=True)


def comparison_sample(cat, n=100, min_pop=1_000_000, always=(), seed=1):
    """Cities for the comparison of the placement rules: the cities in `always` and a random sample of the cities
    with at least min_pop inhabitants. Every income group has a share in proportion to its number of cities, but at
    least 10."""
    pool = cat[cat['pop'] >= min_pop].copy()
    pool['income'] = pool['income'].fillna('-').astype(str) if 'income' in pool else '-'
    pool = pool[pool.income != '-'] if (pool.income != '-').any() else pool
    rng = np.random.default_rng(seed)
    picks = [k for k in always if k in set(cat.key)]
    left = n - len(picks)
    groups = {g: sorted(k for k in d.key if k not in picks) for g, d in sorted(pool.groupby('income'))}
    want = {g: min(len(k), max(10, int(round(left * len(k) / len(pool))))) for g, k in groups.items()}
    while sum(want.values()) > left:  # take cities away from the largest groups until the total is n
        want[max(want, key=want.get)] -= 1
    for g, keys in groups.items():
        picks += [str(k) for k in rng.permutation(keys)[:want[g]]]
    return picks


def built_keys(min_pop=0, only=None):
    """Cities with a processed file and at least min_pop inhabitants."""
    cat = load_catalogue()
    keys = cat[cat['pop'] >= min_pop].key.tolist()
    if only is not None:
        keys = [k for k in keys if k in set(only)]
    return [k for k in keys if os.path.exists(mn.npz_path(k))]
