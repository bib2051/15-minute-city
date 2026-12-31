"""
missing_centers.py - the urban centers with at least 100,000 inhabitants that have no measures.

why_missing     writes a table with the reason for every one of them (no region file, a failed download ...)
build_missing   tries to build them again, with a more careful choice of the region files at borders

    python extras/missing_centers.py                      # the table
    python extras/missing_centers.py build --workers 4    # downloads and computes the missing cities
"""
import argparse
import os
import shutil

import numpy as np
import pandas as pd

from extras_common import extras_path      # first, because it sets the path
from common import MIN_POP, city_table, ghsl_table, say
import minuteness as mn
import osm_offline as oo
import run_pipeline as rp
import urban_centres as uc


def missing_list(m):
    """Number, name, country and population of the urban centers without measures."""
    g = ghsl_table()
    big = g[pd.to_numeric(g.pop_2025, errors='coerce') >= MIN_POP]
    measured = set(pd.to_numeric(m.uc_id, errors='coerce').dropna().astype(int))
    t = big[~big.uc_id.isin(measured)][['uc_id', 'ucdb_name', 'ucdb_country', 'pop_2025']]
    return t.sort_values('pop_2025', ascending=False).reset_index(drop=True)


def cover_with_region_files(oo, regions, pts, max_parts=6):
    """The smallest region files that together hold the download area. Points that lie in no region file, such as
    open sea or small gaps between two outlines, are left out. Files of whole continents are not used."""
    pts = np.asarray(pts, float)
    small = [r for r in regions if r.get('parent') is not None]
    if not len(pts) or not small:
        return []
    lo, hi = pts.min(0), pts.max(0)
    near = [r for r in small if r['bbox'][0] <= hi[0] and r['bbox'][2] >= lo[0] and r['bbox'][1] <= hi[1]
            and r['bbox'][3] >= lo[1]]
    if not near:
        return []
    inside = np.array([oo._inside(r['rings'], pts) for r in near])
    order = np.argsort([r['area'] for r in near])
    left = np.flatnonzero(inside.any(0))
    cover = []
    while left.size and len(cover) < max_parts:
        i = next(i for i in order if inside[i, left[0]])
        cover.append(i)
        left = left[~inside[i, left]]
    return [] if left.size else [near[i] for i in cover]


def choose_region_files(oo, regions, pts):
    """The region files that the pipeline would use, or several smaller ones if it finds none or only a continent."""
    try:
        rs = oo.choose_region_set(regions, pts)
    except Exception:
        rs = []
    if rs and all(r.get('parent') is not None for r in rs):
        return rs, 'pipeline'
    alt = cover_with_region_files(oo, regions, pts)
    return (alt, 'regional cover') if alt else (rs, 'pipeline')


def why_missing(m, dry_run_regions=True):
    """One row per missing city: its outline, the region files that were used before and would be used now, the
    number of attempts, and the last error."""
    say('', '## Urban centers with at least 100,000 inhabitants and without measures')
    miss = missing_list(m)
    if miss.empty:
        say('  none')
        return miss
    cat = uc.load_catalogue()
    cat['uc_id'] = pd.to_numeric(cat.uc_id, errors='coerce').astype('Int64')
    key = dict(zip(cat.uc_id.dropna().astype(int), cat.key))
    miss['key'] = miss.uc_id.map(lambda i: key.get(int(i), ''))
    regions_cached = {}
    if os.path.exists(uc.REGIONS):
        t = pd.read_csv(uc.REGIONS, keep_default_na=False)
        regions_cached = dict(zip(t.key, t.region))
    log = pd.read_csv(uc.LOG) if os.path.exists(uc.LOG) else pd.DataFrame(columns=['place', 'status'])
    log = log[log.place.isin(set(miss.key))]
    index = None
    if dry_run_regions:
        try:
            ip = os.path.join(oo.WORK, 'geofabrik_index.json')
            if os.path.exists(ip):                   # only the stored index, without a download
                index = oo.load_index(ip, max_age_days=10 ** 6)
            else:
                say(f'  (region files not checked now: no {ip})')
        except Exception as e:
            say(f'  (region files not checked now: {type(e).__name__}: {e})')
    rows = []
    for _, r in miss.iterrows():
        k = r.key
        lg = log[log.place == k] if k else log.iloc[:0]
        fails = lg[lg.status != 'ok']
        last = str(fails.status.iloc[-1]) if len(fails) else ''
        study = bool(k) and os.path.exists(os.path.join(uc.STUDY_DIR, f'{k}.pkl'))
        row = dict(uc_id=int(r.uc_id), name=r.ucdb_name, country=r.ucdb_country, pop_2025=r.pop_2025, key=k,
                   study_area=study, region_before=regions_cached.get(k, '(never chosen)') if k else '',
                   attempts=int(len(lg)), failures=int(len(fails)), last_error=last[:300],
                   last_region=str(lg.region.iloc[-1]) if len(lg) and 'region' in lg else '',
                   processed=bool(k) and os.path.exists(mn.npz_path(k)),
                   measured_file=bool(k) and uc.is_built(k))
        if index and study:
            try:
                pts = oo._outline_points(uc._extent(k))
                rs, how = choose_region_files(oo, index, pts)
                row['region_now'] = '+'.join(sorted(x['id'] for x in rs)) or '(none)'
                row['region_now_rule'] = how
            except Exception as e:
                row['region_now'] = f'{type(e).__name__}: {str(e)[:80]}'
        if not k:
            reason = 'not in the catalogue'
        elif row['measured_file']:
            reason = 'measured, but not in the tables (run the summaries and sample.py again)'
        elif row['processed']:
            reason = 'processed, not measured'
        elif not study:
            reason = 'no study-area file'
        elif last.startswith('region file'):
            reason = 'region file failed'
        elif last.startswith('cut'):
            reason = 'cutting the city out failed'
        elif last:
            reason = 'building the city failed'
        elif row['region_before'] == '':
            reason = 'no region file found (skipped)'
        elif row['region_before'] == '(never chosen)':
            reason = 'never attempted'
        else:
            reason = 'attempt not logged (run stopped?)'
        row['reason'] = reason
        rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(extras_path('missing_centers.csv'), index=False)
    say(f'  {len(d)} urban centers with {d.pop_2025.sum() / 1e6:.1f} million inhabitants')
    for reason, n in d.reason.value_counts().items():
        say(f'    {n:4d}  {reason}')
    merged = d.region_before.astype(str).str.contains('+', regex=False).sum()      # 'a+b': several files
    say(f'  {merged} of them need several region files, because they lie at a border')
    if 'region_now' in d:
        say(f"  Region files chosen now: {d.region_now.str.contains('+', regex=False).sum()} need a merge; "
            f"{(d.region_now == '(none)').sum()} still find none.")
    errs = d[d.last_error != ''].last_error.str.replace(r'\d+', '#', regex=True).str[:110].value_counts().head(6)
    if len(errs):
        say('  Most frequent last errors:')
        for e, n in errs.items():
            say(f'    {n:4d}  {e}')
    say('  Largest: ' + ', '.join(f'{a} ({c}, {p / 1e6:.1f}M: {s})' for a, c, p, s in
                                  zip(d.name[:8], d.country[:8], d.pop_2025[:8], d.reason[:8])))
    return d


def use_safer_region_files(oo):
    """Replaces two functions of osm_offline while this script runs. The choice of the region files falls back to
    cover_with_region_files(). The files of two regions can hold the same object in two versions, because they are
    made on different days, so the newest version is kept when they are joined."""
    if getattr(oo, 'safer', False):
        return
    pipeline_choice, plain_merge = oo.choose_region_set, oo.merge_files

    def choose(regions, pts, *a, **k):
        try:
            rs = pipeline_choice(regions, pts, *a, **k)
        except Exception:
            rs = []
        if rs and all(r.get('parent') is not None for r in rs):
            return rs
        return cover_with_region_files(oo, regions, pts) or rs

    def merge(osmium, paths, out):
        hist = (out[:-len('.osm.pbf')] if out.endswith('.osm.pbf') else out) + '.osh.pbf'
        try:
            oo._run([osmium, 'merge', '--with-history'] + list(paths) + ['-o', hist, '-O'])
            oo._run([osmium, 'time-filter', hist, '-o', out, '-O'])
            return out
        except Exception as e:
            print(f'    (merge with time-filter failed: {str(e)[:150]}; plain merge instead)', flush=True)
            return plain_merge(osmium, paths, out)
        finally:
            if os.path.exists(hist):
                os.remove(hist)

    oo.choose_region_set, oo.merge_files = choose, merge
    oo.safer = True


def build_missing(m, keys=None, workers=None, max_attempts=99, downstream=True):
    """Downloads and measures the missing cities, then runs their null models, the test with deleted amenities, the
    placement rules and the summaries. The other cities are not changed. After a stop, the same command goes on."""
    d = why_missing(m, dry_run_regions=False)
    keys = list(keys) if keys else [k for k in d.get('key', pd.Series(dtype=str)).tolist() if k]
    if not keys:
        print('nothing to build')
        return []
    cfg = dict(rp.CONFIG)
    cfg['MAX_ATTEMPTS'] = max_attempts
    if workers:
        cfg['WORKERS'] = workers
    if os.path.exists(uc.REGIONS):                       # choose the region files of these cities again
        shutil.copy(uc.REGIONS, uc.REGIONS + '.old')
        t = pd.read_csv(uc.REGIONS, keep_default_na=False)
        t[~t.key.isin(keys)].to_csv(uc.REGIONS, index=False)
    use_safer_region_files(oo)
    print(f'\n===== {len(keys)} cities =====', flush=True)
    rp.stage_build(cfg, keys)
    built = [k for k in keys if uc.is_built(k)]
    print(f'\nBuilt {len(built)} of {len(keys)}.', flush=True)
    if downstream and built:
        for name, fn in (('null models', rp.stage_null), ('deleted amenities', rp.stage_thinning),
                         ('interventions', rp.stage_interventions)):
            print(f'\n===== {name} =====', flush=True)
            try:
                fn(cfg, built)
            except Exception as e:
                print(f'  {name} failed: {type(e).__name__}: {e}', flush=True)
        print('\n===== summaries =====', flush=True)
        rp.stage_summaries(cfg)
    left = [k for k in keys if not uc.is_built(k)]
    if left:
        pd.DataFrame({'key': left}).to_csv(extras_path('still_missing.csv'), index=False)
        print(f'{len(left)} are still missing: see {uc.LOG} and Results/extras/still_missing.csv', flush=True)
    print('\nThe sample has changed, so run analysis/run_all.py again.', flush=True)
    return built


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('part', nargs='?', choices=['build'], help='build the missing cities')
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    if a.part:
        build_missing(city_table(), workers=a.workers)
    else:
        why_missing(city_table())
