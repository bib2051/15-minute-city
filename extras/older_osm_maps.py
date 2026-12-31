"""
older_osm_maps.py - the measures of about 100 cities on the OpenStreetMap files of earlier years.

Geofabrik keeps the files of 1 January of every year. For a sample of cities, this script downloads them, computes
the measures for each year, and also repeats the last year with a buffer of 5 km in place of 2 km. It needs the
internet, the osmium program and the population raster, and it downloads many gigabytes.

    python extras/older_osm_maps.py --workers 10
"""
import argparse
import glob
import json
import os
import re
import requests
import shutil
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from extras_common import EXTRAS, extras_path      # first, because it sets the path
from common import (
    INCOME_ORDER, INCOME_SHORT, MINUTES, N_BOOT, R, SEED, STUDY_DIR, city_table, collect, fmt,
    median, pct, run_parallel, safe_name, save_csv, say, to_bool
)
import minuteness as mn
import osm_download as od
import osm_offline as oo
import run_pipeline as rp

DATES = ('220101', '240101', '260101')


def dated_urls(url, date):
    """Address of the file of 1 January. Geofabrik has moved its files to other folders, so the old and the new
    address are tried."""
    u = url.replace('-latest.osm.pbf', f'-{date}.osm.pbf')
    base, name = u.rsplit('/', 1)
    stem = name.split(f'-{date}')[0]
    alt = [u]
    if base.rsplit('/', 1)[-1] == stem:
        alt.append(f"{base.rsplit('/', 1)[0]}/{name}")
    else:
        alt.append(f'{base}/{stem}/{name}')
    return alt


def fetch(urls, path, min_mb=0.02):
    """Downloads a file and checks its size. After a failure it waits and tries again."""
    err = ''
    for attempt in range(4):
        for u in urls:
            try:
                with requests.get(u, stream=True, timeout=180, headers={'User-Agent': 'university research'}) as r:
                    if r.status_code == 404:
                        err = '404'
                        continue
                    r.raise_for_status()
                    want, got = int(r.headers.get('Content-Length', 0)), 0
                    with open(path + '.part', 'wb') as f:
                        for b in r.iter_content(1 << 20):
                            f.write(b)
                            got += len(b)
                if got < min_mb * 1e6 or (want and got != want):
                    raise IOError(f'incomplete file ({got:,} of {want:,} bytes)')
                os.replace(path + '.part', path)
                return u
            except Exception as e:
                err = f'{type(e).__name__}: {str(e)[:150]}'
        if err == '404':
            break
        time.sleep(60 * (attempt + 1))
    raise RuntimeError(f'could not download {urls[0]} ({err})')


def folders(tag):
    """Folders for the files of one year."""
    b = os.path.join(EXTRAS, 'snapshots', tag)
    d = {k: os.path.join(b, k) for k in ('streets', 'spatial', 'processed', 'areas')}
    for v in d.values():
        os.makedirs(v, exist_ok=True)
    return d


def outlines(key, buffer_m, out_dir):
    """The outlines of a city, with another buffer if buffer_m is given. Returns the outline of the download area."""
    import geopandas as gpd
    b = pd.read_pickle(os.path.join(STUDY_DIR, f'{key}.pkl'))
    if buffer_m is None:
        g = b
    else:
        roles = list(b['role'])
        uc = gpd.GeoSeries([b.geometry.values[roles.index('uc')]], crs=b.crs)
        utm = uc.estimate_utm_crs()
        ext = uc.to_crs(utm).buffer(buffer_m).to_crs(b.crs).values[0]
        geo = list(b.geometry.values)
        geo[roles.index('extent')] = ext
        g = gpd.GeoDataFrame({c: b[c].values for c in b.columns if c != b.geometry.name}, geometry=geo, crs=b.crs)
    if out_dir:
        pd.to_pickle(g, os.path.join(out_dir, f'{key}.pkl'))
    return g.geometry.values[list(g['role']).index('extent')]


def older_city(job):
    """From the cut-out map of one city and year to its measures."""
    t0 = time.time()
    key, tag, d = job['place'], job['tag'], job['dirs']
    tmp = os.path.join(EXTRAS, 'snapshots', 'tmp', f'{os.getpid()}')
    st, sp = os.path.join(d['streets'], f"{key.split(',')[0].strip()}.pkl"), os.path.join(d['spatial'], f'{key}.pkl')
    try:
        import osmnx as ox
        b = pd.read_pickle(os.path.join(d['areas'], f'{key}.pkl'))
        roles = list(b['role'])
        extent, uc = b.geometry.values[roles.index('extent')], b.geometry.values[roles.index('uc')]
        for f in (st, sp):
            if os.path.exists(f):
                os.remove(f)
        oo.city_from_cut(job['osmium'], ox, job['cut'], extent, job['tags'], st, sp, tmp)
        try:
            bl = oo.building_area(job['osmium'], job['cut'], uc, tmp)
        except Exception:
            bl = {}
        mn.process_city(key, d['streets'], d['spatial'], d['areas'], out_dir=d['processed'], pop_raster=job['pop'],
                        verbose=False, overwrite=True)
        city = mn.City(mn.npz_path(key, d['processed']))
        r = mn.evaluate(city, curve=True)
        r.pop('_curve', None)
        f_idx, cls = city.basket_features('main')
        first = city.feat_nodes[city.feat_ptr[f_idx]] if f_idx.size else np.zeros(0, int)
        act = city.inside['main']
        cnt = np.bincount(np.asarray(cls)[act[first]], minlength=7) if f_idx.size else np.zeros(7, int)
        row = dict(place=key, tag=tag, complete=r['complete'], nodes=r['nodes_active'], residents=r['weight_total'],
                   C15=r.get('coverage'), P15=r.get('largest_cluster'), median_min=r.get('median_min'),
                   t95=r.get('t_target_min'), tau_c=r.get('tau_c_min'), amenities=r.get('amenities_inside'),
                   osm_building_km2=bl.get('osm_building_km2'), seconds=round(time.time() - t0, 1),
                   **{f'n:{nm}': int(x) for nm, x in zip(mn.MAIN_CLASSES, cnt)})
        out = os.path.join(EXTRAS, 'snapshots', 'cities', f'{tag}__{safe_name(key)}.csv')
        os.makedirs(os.path.dirname(out), exist_ok=True)
        save_csv(pd.DataFrame([row]), out)
        return dict(place=key, tag=tag)
    except Exception as e:
        return dict(place=key, tag=tag, error=f'{type(e).__name__}: {str(e)[:300]}')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        for f in (st, sp, job['cut'], os.path.join(d['processed'], f'{key}.npz')):
            if os.path.exists(f):
                os.remove(f)


def sample_of_cities(m, max_mb, per_group, per_region, buffer_m):
    """per_group cities of every income group, at most per_region from one region file, and only from files up to
    max_mb."""
    index = oo.load_index()
    regions = {r['id']: r for r in index}
    d = m[m.main].copy()
    # cities with the same region file are taken together, so that few files are needed
    f = os.path.join(R, 'region_assignment_v2.csv')
    if os.path.exists(f):
        asg = pd.read_csv(f, keep_default_na=False)
        d['group'] = d.place.map(dict(zip(asg.key, asg.region)))
    else:
        d['group'] = d['region'] if 'region' in d else d.country
    d = d[d.group.notna()]
    rng, size, plan = np.random.default_rng(SEED), {}, {}
    for inc in INCOME_ORDER:
        q, n = d[d.income == inc], 0
        for grp in rng.permutation(sorted(q.group.unique())):
            if n >= per_group:
                break
            k = 0
            for place in rng.permutation(sorted(q[q.group == grp].place)):
                if k >= min(per_region, per_group - n):
                    break
                try:
                    r = oo.choose_region(index, oo._outline_points(outlines(str(place), buffer_m, None)))
                except Exception:
                    r = None
                if r is None:
                    continue
                if r['id'] not in size:
                    size[r['id']] = oo.remote_size(r['url']) / 1e6
                if not (0 < size[r['id']] <= max_mb):
                    break                                # the file is too large or does not exist
                plan.setdefault(r['id'], []).append(str(place))
                k += 1
            n += k
        print(f'  sample: {n} cities, {inc}', flush=True)
    return regions, plan, size


def older_maps(m, workers=4, dates=DATES, max_mb=500, per_group=25, per_region=3, buffer_m=5000.0, min_free_gb=20.0,
               plan=None, regions=None, pop=None, osmium=None):
    """Downloads the region files of every year, one at a time, and measures the cities in them."""
    osmium = oo.find_osmium(osmium)
    if pop is None:
        pop = rp._pop(rp.CONFIG)
    f = extras_path('plan.json', 'snapshots')
    size = {}
    if plan is None:
        if os.path.exists(f):
            s = json.load(open(f))
            plan, size = s['plan'], s['size']
            regions = {r['id']: r for r in oo.load_index()}
        else:
            regions, plan, size = sample_of_cities(m, max_mb, per_group, per_region, buffer_m)
            if not plan:
                raise RuntimeError('no cities could be matched to region files (is download.geofabrik.de reachable?)')
            json.dump(dict(plan=plan, size=size), open(f, 'w'))
    tags = [(dt, dt, None) for dt in dates] + [(f'{dates[-1]}_buffer{int(buffer_m / 1000)}km', dates[-1], buffer_m)]
    n_c = sum(len(v) for v in plan.values())
    print(
        f'snapshots: {n_c} cities in {len(plan)} region files x {len(dates)} dates (about '
        f'{sum(size.get(r, 0) for r in plan) * len(dates) / 1000:.0f} GB to download '
        f'in all; one file at a time is kept on disk)', flush=True)
    work = os.path.join(EXTRAS, 'snapshots', 'work')
    os.makedirs(work, exist_ok=True)
    log = extras_path('errors.csv', 'snapshots')
    done = {os.path.basename(x)[:-4] for x in glob.glob(os.path.join(EXTRAS, 'snapshots', 'cities', '*.csv'))}
    for ri, (rid, keys) in enumerate(plan.items(), 1):
        for dt in dates:
            jobs_t = [(t, b) for t, d, b in tags if d == dt]
            need = {t: [k for k in keys if f'{t}__{safe_name(k)}' not in done] for t, _ in jobs_t}
            if not any(need.values()):
                continue
            if shutil.disk_usage('.').free / 1e9 < min_free_gb:
                print(f'  STOPPED: less than {min_free_gb:.0f} GB free on this disk', flush=True)
                return older_maps_summary(m)
            pbf = os.path.join(work, f'{re.sub(r"[^A-Za-z0-9]+", "_", rid)}-{dt}.osm.pbf')
            t0 = time.time()
            try:
                if not os.path.exists(pbf):
                    fetch(dated_urls(regions[rid]['url'], dt), pbf)
            except Exception as e:
                print(f'  [{ri}/{len(plan)}] {rid} {dt}: {e}', flush=True)
                pd.DataFrame([dict(place=k, tag=dt, error=str(e)[:200]) for k in keys]).to_csv(
                    log, mode='a', header=not os.path.exists(log), index=False)
                continue
            for t, buf in jobs_t:
                if not need[t]:
                    continue
                dirs = folders(t)
                try:
                    ext = [(k, outlines(k, buf, dirs['areas'])) for k in need[t]]
                    cuts = oo.batch_extract(osmium, pbf, ext, os.path.join(work, 'cuts'))
                except Exception as e:
                    pd.DataFrame([dict(place=k, tag=t, error=f'cut: {str(e)[:200]}') for k in need[t]]).to_csv(
                        log, mode='a', header=not os.path.exists(log), index=False)
                    print(f'    cutting failed: {str(e)[:200]}', flush=True)
                    continue
                jobs = [
                    dict(place=k, tag=t, dirs=dirs, cut=cuts[k], osmium=osmium, tags=od.TAGS, pop=pop)
                    for k in need[t]
                ]
                ok = 0
                for r in run_parallel(older_city, jobs, workers, tasks_per_worker=1):
                    ok += 'error' not in r
                    if 'error' in r:
                        pd.DataFrame([r]).to_csv(log, mode='a', header=not os.path.exists(log), index=False)
                        print(f"    {r['place']} {t}: {r['error'][:160]}", flush=True)
                print(f'  [{ri}/{len(plan)}] {rid} {t}: {ok}/{len(jobs)} cities ({(time.time() - t0) / 60:.1f} min)',
                      flush=True)
            os.remove(pbf)
    older_maps_summary(m)


def older_maps_summary(m, n_boot=N_BOOT):
    """The first year against the last one, and the larger buffer against the usual one."""
    T = collect('snapshots', EXTRAS)
    if T.empty:
        return
    T['E'] = np.log(pd.to_numeric(T.median_min, errors='coerce').replace([np.inf, 0], np.nan) / MINUTES)
    T = T.merge(m[['place', 'income', 'country'] + [c for c in ('HDI', 'builtup_m2', 'GDP per capita') if c in m]],
                on='place', how='left')
    T.to_csv(extras_path('older_maps_per_city.csv'), index=False)
    say('', '## The same cities on the map of earlier years '
            f'({T.place.nunique()} cities; January of 2022, 2024 and 2026)')
    tags = [t for t in sorted(T.tag.astype(str).unique()) if 'buffer' not in t]
    T['tag'] = T.tag.astype(str)
    have = T[T.tag.isin(tags)].groupby('place').tag.nunique()
    q = T[T.tag.isin(tags) & T.place.isin(have[have == len(tags)].index)]
    now = m.set_index('place')
    for t in tags:
        z = q[q.tag == t].set_index('place')
        bi = pd.to_numeric(z.get('builtup_m2'), errors='coerce') if 'builtup_m2' in z else None
        say(f'  {t}: {len(z)} cities; with every need {int(to_bool(z.complete).sum())}; amenities (sum) '
            f'{int(z.amenities.sum()):,}; median walk {median(z.median_min.fillna(np.inf)):.1f} min; C(15) '
            f'{z.C15.median():.2f}; P_inf(15) {z.P15.median():.2f}; one half reached by {int((z.P15 >= 0.5).sum())}; '
            f't95 {fmt(median(z.t95.fillna(np.inf)))} min'
            + (f'; completeness {(z.osm_building_km2 * 1e6 / bi).median():.2f}' if bi is not None else '') +
            (f"; E and HDI {spearmanr(z.E, z.HDI, nan_policy='omit')[0]:+.2f}" if 'HDI' in z else ''))
    if len(tags) >= 2:
        a, b = (q[q.tag == t].set_index('place') for t in (tags[0], tags[-1]))
        i = a.index.intersection(b.index)
        f = np.isfinite(a.E[i]) & np.isfinite(b.E[i])
        say(f'  {tags[0]} against {tags[-1]}: rank correlation E {spearmanr(a.E[i][f], b.E[i][f])[0]:.2f}, P_inf(15) '
            f'{spearmanr(a.P15[i], b.P15[i])[0]:.2f}; one half: {int(((a.P15[i] < .5) & (b.P15[i] >= .5)).sum())} '
            f'cities gained, {int(((a.P15[i] >= .5) & (b.P15[i] < .5)).sum())} lost it; median change of P_inf '
            f'{100 * (b.P15[i] - a.P15[i]).median():+.1f} points; amenities '
            f'x{(b.amenities[i] / a.amenities[i].clip(lower=1)).median():.2f}')
        for inc in INCOME_ORDER:
            j = [p for p in i if a.income[p] == inc]
            if len(j) >= 3:
                say(f'    {INCOME_SHORT[inc]}: {len(j)} cities, P_inf(15) {a.P15[j].median():.2f} -> '
                    f'{b.P15[j].median():.2f}, median walk {median(a.median_min[j].fillna(np.inf)):.1f} -> '
                    f'{median(b.median_min[j].fillna(np.inf)):.1f} min')
        c = [p for p in i if p in now.index]
        say(f'  {tags[-1]} against the map of the paper (October 2026): rank correlation P_inf(15) '
            f'{spearmanr(b.P15[c], now.largest_cluster[c])[0]:.3f}, median difference '
            f'{100 * (now.largest_cluster[c] - b.P15[c]).median():+.1f} points')
    bt = [t for t in T.tag.unique() if 'buffer' in t]
    if bt:
        t5 = bt[0]
        a, b = T[T.tag == t5.split('_')[0]].set_index('place'), T[T.tag == t5].set_index('place')
        i = [p for p in a.index if p in b.index]
        ta, tb = a.t95[i].fillna(np.inf).replace(np.inf, np.nan), b.t95[i].fillna(np.inf).replace(np.inf, np.nan)
        f = ta.notna() & tb.notna()
        rel = 1 - tb[f] / ta[f]
        say(f'  Buffer of 5 km instead of 2 km ({len(i)} cities): largest change of C(15) '
            f'{100 * (b.C15[i] - a.C15[i]).abs().max():.2f} and of P_inf(15) '
            f'{100 * (b.P15[i] - a.P15[i]).abs().max():.2f} points; t95 falls by {pct(rel.median(), 1)} in the '
            f'median city (90th percentile {pct(rel.quantile(.9), 1)}, largest {pct(rel.max(), 1)}); median t95 '
            f'{ta[f].median():.1f} -> {tb[f].median():.1f} min; rank correlation {spearmanr(ta[f], tb[f])[0]:.3f}; '
            f'median walk {a.median_min[i].median():.2f} -> {b.median_min[i].median():.2f} min')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    older_maps(city_table(), workers=a.workers)
