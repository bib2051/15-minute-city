"""
run_pipeline.py - all steps from the raw data to the measures of every city.

    python run_pipeline.py pilot "Dallas" "Paris"      # try two cities first (some minutes)
    nohup python run_pipeline.py all > pipeline.out 2>&1 &
    python run_pipeline.py status                      # how many cities are finished

Start the script in the folder with the input files (see README.md). After an interruption, the same command goes
on where it was. 'all' runs these steps, first for the cities with at least one million inhabitants and then for
those with at least 100,000:

    boundaries      city limits of the named cities, for one robustness check (only if there is a folder Spatial/)
    catalogue       the list of all urban centers and their outlines
    build           downloads the maps, computes the walking distances and the measures
    null            the null models
    thinning        the test with deleted amenities (cities with at least one million inhabitants)
    interventions   the placement of new amenities (cities with at least one million inhabitants)
    summaries       joins the results of the cities, and computes the correlations

Every step can also be started alone, for example: python run_pipeline.py null

Output in Results/
    urban_centres.csv                      number, name, country, population, income group and region of every
                                           urban center
    city_metrics.csv                       one row per city and setting (the main setting and 39 others)
    curves/<city>.csv                      percolation curve with the main setting
    null_metrics*.csv, null_vs_real.csv    null models
    thinning_metrics.csv                   deleted amenities
    Interventions/<city>/                  every step of the placement rules
    strategy_measures.csv                  one row per city and rule
    correlations*.csv                      correlations with the indicators
    pipeline_log.csv, build_log.csv        time and errors of every city and step
"""
import argparse
import os
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone

import pandas as pd

CONFIG = dict(
    # ---- input files and programs
    UCDB='GHS_UCDB_THEME_GHSL_GLOBE_R2024A.gpkg',               # outlines of the urban centers
    SOCIO='GHS_UCDB_THEME_SOCIOECONOMIC_GLOBE_R2024A.gpkg',     # their socioeconomic indicators
    UCDB_LAYER=None,                                            # None: found automatically
    POP='GHS_POP_E2020_GLOBE_R2023A_54009_100_V1_0.tif',        # residents, one file or a list of tiles
    OSMIUM=None,                                                # path of osmium. None: found automatically

    # ---- which cities
    # 'urban_centres' takes all urban centers, as in the paper. 'named' takes only the cities in PLACES, inside their
    # city limits (see the last part of the settings).
    STUDY='urban_centres',

    # ---- maps and measures of the cities
    POP_TIERS=(1_000_000, 100_000),     # first the large and then the smaller cities (add 0 for all)
    WORKERS=4,                          # cities that are computed at the same time (some GB of memory each)
    BIG_CITY_KM2=1500,                  # larger cities are computed one at a time
    EXTRACT_BATCH=50,                   # cities that osmium cuts out of a region file in one pass
    MIN_FREE_GB=40,                     # stop when the disk has less free space
    MAX_ATTEMPTS=2,                     # a city that has failed this often is left out
    KEEP_DOWNLOADS=False,               # keep the streets and amenities of every city
    KEEP_REGION_FILES=False,            # keep the region files (several GB each)

    # ---- null models
    NULL_ITER=100,                      # random versions of a city with at least NULL_FULL_MIN_POP inhabitants
    NULL_ITER_OTHER=20,                 # random versions of a smaller city
    NULL_FULL_MIN_POP=1_000_000,
    NULL_MIN_POP=0,                     # smallest city with null models
    NULL_KINDS=('labels', 'relocate'),  # also possible: 'relocate_pop'

    # ---- test with deleted amenities
    THIN_FRACS=(0.1, 0.2, 0.3),         # shares of the amenities that are deleted
    THIN_REPS=10,                       # random repetitions of every share
    THIN_MIN_POP=1_000_000,             # smallest city for this test

    # ---- new amenities
    STRATEGIES=('connector', 'coverage', 'worst', 'random', 'cascade'),     # rules in the cities of the comparison
    MAIN_STRATEGY='connector',                  # rule in all other large cities
    COMPARISON_N=100,                           # cities with all five rules, drawn by income group
    COMPARISON_ALWAYS=('Dallas', 'Paris'),      # cities that are always part of the comparison
    INTERVENTION_MIN_POP=1_000_000,             # smallest city with new amenities
    INTERVENTION_HOURS=1.0,                     # time limit for every rule and city (None: no limit)

    # ---- correlations
    # The completeness cutoff of the main sample was set before any correlation was computed. A cutoff of 0.35 would
    # leave only 15 low-income cities.
    MIN_COMPLETENESS=0.2,
    COMPLETENESS_LEVELS=(0.0, 0.2, 0.35, 0.5),  # the correlations are repeated for these cutoffs

    # ---- cities with city limits from OpenStreetMap (for the setting 'boundary=admin' only)
    NAMED_CITY_LIMITS=True,             # search the city limits (needs a folder Spatial/)
    PLACES=None,                        # None: the names of the files in Spatial/ ('City, Country')
    EXCLUDE=[],
    # Cities for which the search by name found the wrong area. The value is another search name, a list of areas that
    # together form the city, or 'urban centre' if the city limits are not usable.
    BOUNDARY_FIXES={
        'Birmingham-US, USA': 'Birmingham, Alabama, USA',                   # nothing found
        'San Jose, Costa Rica, Costa Rica': 'San José, Costa Rica',         # the file name has the country twice
        'Xian, China': "Xi'an, Shaanxi, China",                             # another place with this name
        'Muscat, Oman': 'Muscat Governorate, Oman',                         # only the old town
        'Delhi, India': 'National Capital Territory of Delhi, India',       # only New Delhi
        'Dhaka, Bangladesh': ['Dhaka North City Corporation, Bangladesh',   # the whole division, with 20,437 km²
                              'Dhaka South City Corporation, Bangladesh'],
        'Brussels, Belgium': 'Brussels-Capital Region, Belgium',            # only the municipality, with 33 km²
        'Athens, Greece': 'Municipality of Athens, Greece',                 # the short name gives no area
        'Perth, Australia': 'urban centre',                                 # the City of Perth has only 6 km²
        'Newcastle, Australia': 'urban centre: Newcastle, New South Wales, Australia',      # a suburb of 5 km²
        'Penang-Georgetown, Malaysia': 'urban centre: George Town, Penang, Malaysia',       # an area of 0.003 km²
    },
    # number of the urban center where the automatic match is wrong
    URBAN_CENTRE_IDS={'Dhaka, Bangladesh': 6090},                           # Dhaka and not Savar

    # ---- only for STUDY='named'
    SOURCE='geofabrik',                 # 'geofabrik' (region files) or 'overpass' (the API)
    INTERVENTION_MAX_NODES=None,        # None: no limit
    DOWNLOAD_PAUSE_S=30,
)

LOG = os.path.join('Results', 'pipeline_log.csv')
VERSION = '1.0'


def _log(place, stage, status, t0):
    """One line in Results/pipeline_log.csv."""
    os.makedirs('Results', exist_ok=True)
    pd.DataFrame([dict(place=place, stage=stage, status=status, seconds=round(time.time() - t0, 1),
                       utc=datetime.now(timezone.utc).isoformat(timespec='seconds'))]).to_csv(
        LOG, mode='a', header=not os.path.exists(LOG), index=False)


def _each(places, stage, fn):
    """Runs fn for every city. An error is written to the log, and the next city follows."""
    for i, p in enumerate(places, 1):
        t0 = time.time()
        print(f"[{stage} {i}/{len(places)}] {p}", flush=True)
        try:
            fn(p)
            _log(p, stage, 'ok', t0)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            msg = f'{type(e).__name__}: {str(e)[:300]}'
            print(f"    ERROR {msg}", flush=True)
            traceback.print_exc(limit=2)
            _log(p, stage, msg, t0)


def _pop(cfg):
    """Path of the population raster, or None with a warning."""
    p = cfg['POP']
    if p and (isinstance(p, (list, tuple)) or os.path.exists(p)):
        return p
    print("WARNING: population raster not found -> street nodes are weighted instead of residents. "
          "Set CONFIG['POP'].")
    return None


def _fixes(cfg):
    return {**(cfg.get('PLACE_QUERIES') or {}), **(cfg.get('BOUNDARY_FIXES') or {})}


def _all_places(cfg, places=None):
    """Names of the named cities."""
    places = places or cfg['PLACES']
    if places is None:
        if not os.path.isdir('Spatial'):
            return []
        skip = ('.csv', '.txt', '.json', '.png', '.jpg', '.pdf', '.ipynb', '.py', '.xlsx')
        places = sorted(f[:-4] if f.lower().endswith('.pkl') else f for f in os.listdir('Spatial')
                        if not f.startswith('.') and not f.lower().endswith(skip) and ',' in f)
    return [p for p in places if p not in cfg['EXCLUDE']]


def _global(cfg):
    """True if the cities are the urban centers, as in the paper."""
    return cfg.get('STUDY', 'urban_centres') == 'urban_centres'


# ---------------------------------------------------------------------------
# Named cities
# ---------------------------------------------------------------------------
def stage_boundaries(cfg, places=None):
    """City limits of the named cities, and a table to check them."""
    import osm_offline as oo
    names = _all_places(cfg, None if _global(cfg) else places)
    if not names:
        print("no named cities (no Spatial/ folder): skipped")
        return
    missing = oo.download_all(names, ucdb_path=cfg['UCDB'], ucdb_layer=cfg['UCDB_LAYER'], boundaries_only=True,
                              queries=_fixes(cfg), uc_ids=cfg.get('URBAN_CENTRE_IDS'))
    if missing:
        print(f"\nNo city limits for {len(missing)} named cities (first rows of Results/boundary_check.csv): "
              f"{missing}")


def stage_download(cfg, places=None):
    """Streets and amenities of the named cities."""
    import osm_download as od
    places = _all_places(cfg, places)
    if cfg.get('SOURCE', 'geofabrik') == 'geofabrik':
        import osm_offline as oo
        oo.download_all(places, ucdb_path=cfg['UCDB'], ucdb_layer=cfg['UCDB_LAYER'], osmium=cfg.get('OSMIUM'),
                        keep_regions=cfg.get('KEEP_REGION_FILES', False), queries=_fixes(cfg),
                        uc_ids=cfg.get('URBAN_CENTRE_IDS'))
    else:
        od.download_all(places, ucdb_path=cfg['UCDB'], ucdb_layer=cfg['UCDB_LAYER'], pause_s=cfg['DOWNLOAD_PAUSE_S'],
                        queries=_fixes(cfg), uc_ids=cfg.get('URBAN_CENTRE_IDS'))


def _named_downloaded(cfg):
    """Named cities with stored boundaries."""
    if not os.path.isdir('Boundaries'):
        return []
    return [p for p in sorted(f[:-4] for f in os.listdir('Boundaries') if f.endswith('.pkl'))
            if p not in cfg['EXCLUDE'] and (cfg['PLACES'] is None or p in cfg['PLACES'])]


def stage_process(cfg, places=None):
    """Walking distances and measures of the named cities."""
    import minuteness as mn
    pop = _pop(cfg)
    _each(places or _named_downloaded(cfg), 'process',
          lambda p: (mn.process_city(p, pop_raster=pop), mn.city_metrics(p)))


# ---------------------------------------------------------------------------
# All urban centers
# ---------------------------------------------------------------------------
def stage_catalogue(cfg, places=None):
    """The list of all urban centers."""
    import urban_centres as uc
    uc.build_catalogue(cfg['UCDB'], cfg['UCDB_LAYER'])


def _keys(cfg, places):
    """Keys of the cities in the list of urban centers."""
    import urban_centres as uc
    if not places:
        return None
    return uc.resolve(places, uc.load_catalogue())


def stage_build(cfg, places=None, tiers=None):
    """Maps, walking distances and measures of the urban centers."""
    import urban_centres as uc
    if not os.path.exists(uc.CATALOGUE):
        stage_catalogue(cfg)
    only = _keys(cfg, places)
    uc.build(only=only, tiers=None if only else (tiers or cfg['POP_TIERS']), workers=cfg['WORKERS'],
             extract_batch=cfg['EXTRACT_BATCH'], big_km2=cfg['BIG_CITY_KM2'], osmium=cfg.get('OSMIUM'),
             pop_raster=_pop(cfg), keep_downloads=cfg['KEEP_DOWNLOADS'], keep_regions=cfg['KEEP_REGION_FILES'],
             min_free_gb=cfg['MIN_FREE_GB'], max_attempts=cfg['MAX_ATTEMPTS'])


def _processed(cfg, places=None, min_pop=0):
    """Cities with a processed file."""
    import minuteness as mn
    if _global(cfg):
        import urban_centres as uc
        return uc.built_keys(min_pop, _keys(cfg, places))
    return [p for p in (places or _named_downloaded(cfg)) if os.path.exists(mn.npz_path(p))]


def _parallel(cfg, stage, keys, kw_for, label):
    import urban_centres as uc
    uc.run_stage(stage, keys, kw_for, workers=cfg['WORKERS'], big_km2=cfg['BIG_CITY_KM2'], label=label)


def stage_null(cfg, places=None, min_pop=None):
    """Null models of every city."""
    import minuteness as mn
    keys = _processed(cfg, places, max(cfg.get('NULL_MIN_POP', 0), min_pop or 0))
    if _global(cfg):
        import urban_centres as uc
        cat = uc.load_catalogue()
        pop = dict(zip(cat.key, cat['pop']))
        for kind in cfg['NULL_KINDS']:
            _parallel(cfg, 'null', keys, lambda k, kind=kind: dict(
                kind=kind, n_iter=(cfg['NULL_ITER'] if pop.get(k, 0) >= cfg['NULL_FULL_MIN_POP']
                                   else cfg['NULL_ITER_OTHER'])), f'null-{kind}')
    else:
        for kind in cfg['NULL_KINDS']:
            _each(keys, f'null-{kind}', lambda p, k=kind: mn.null_model(p, cfg['NULL_ITER'], k))


def stage_thinning(cfg, places=None, min_pop=None):
    """The measures after deleting a part of the amenities."""
    import minuteness as mn
    keys = _processed(cfg, places, max(cfg.get('THIN_MIN_POP', 0), min_pop or 0))
    kw = dict(fracs=cfg['THIN_FRACS'], reps=cfg['THIN_REPS'])
    if _global(cfg):
        _parallel(cfg, 'thinning', keys, lambda k: kw, 'thinning')
    else:
        _each(keys, 'thinning', lambda p: mn.thinning(p, **kw))


def stage_interventions(cfg, places=None, min_pop=None):
    """New amenities: all five rules in the cities of the comparison, and the connector in the other large cities."""
    import json
    import numpy as np
    import minuteness as mn
    keys = _processed(cfg, places, max(cfg.get('INTERVENTION_MIN_POP', 0), min_pop or 0) if _global(cfg) else 0)
    tl = cfg['INTERVENTION_HOURS'] * 3600 if cfg['INTERVENTION_HOURS'] else None
    kw = dict(strategies=cfg['STRATEGIES'], time_limit_s=tl, verbose=False)
    if _global(cfg):
        import urban_centres as uc
        cat = uc.load_catalogue()
        sample = set(uc.comparison_sample(cat, cfg['COMPARISON_N'], cfg['INTERVENTION_MIN_POP'],
                                          uc.resolve(cfg['COMPARISON_ALWAYS'], cat)))
        # first the cities with all five rules, then the others with the connector
        first = [k for k in keys if k in sample]
        rest = [k for k in keys if k not in sample]
        if first:
            _parallel(cfg, 'interventions', first, lambda k: kw, 'interventions (all strategies)')
        if rest:
            _parallel(cfg, 'interventions', rest, lambda k: {**kw, 'strategies': (cfg['MAIN_STRATEGY'],)},
                      f"interventions ({cfg['MAIN_STRATEGY']})")
        return
    size = {}
    for p in keys:
        with np.load(mn.npz_path(p), allow_pickle=False) as f:
            size[p] = json.loads(str(f['meta'])).get('nodes_main', 0)
    keys = sorted(keys, key=size.get)
    if cfg['INTERVENTION_MAX_NODES']:
        keys = [p for p in keys if size[p] <= cfg['INTERVENTION_MAX_NODES']]
    _each(keys, 'interventions', lambda p: mn.run_interventions(p, **{**kw, 'verbose': True}))


def stage_summaries(cfg, places=None):
    """Joins the results of the cities and computes the correlations."""
    import minuteness as mn
    import correlations as cr
    cr.GHSL_SOCIO, cr.GHSL_UCDB = cfg['SOCIO'], cfg['UCDB']
    cr.MIN_COMPLETENESS = cfg.get('MIN_COMPLETENESS')
    cr.COMPLETENESS_LEVELS = tuple(cfg.get('COMPLETENESS_LEVELS', cr.COMPLETENESS_LEVELS))
    t0 = time.time()
    steps = [('combine per-city results', mn.combine_results), ('strategies', mn.compare_strategies),
             ('sensitivity', mn.sensitivity_summary), ('OSM completeness by group', cr.completeness_summary)]
    for kind in cfg['NULL_KINDS']:
        steps.append((f'correlations-{kind}', lambda k=kind: cr.correlate(null_kind=k)))
    steps += [('correlations by OSM completeness', cr.completeness_sensitivity),
              ('specification curve', cr.specification_curve)]
    for name, fn in steps:
        try:
            print(f"[summaries] {name}", flush=True)
            fn()
            _log('ALL', f'summary {name}', 'ok', t0)
        except Exception as e:
            print(f"    ERROR {type(e).__name__}: {e}", flush=True)
            _log('ALL', f'summary {name}', f'{type(e).__name__}: {str(e)[:300]}', t0)


def stage_refresh(cfg, places=None):
    """After a change of the outlines: marks again which intersections are in the study area, without a new
    download, and computes the measures of the changed cities again."""
    import minuteness as mn
    import urban_centres as uc
    keys = _processed(cfg, places)
    changed = [k for k in keys if mn.refresh_study_area(k, uc.STUDY_DIR)]
    for k in changed:
        mn.city_metrics(k)
        print(f"  {k}: study area updated, measured again", flush=True)
    print(f"refresh: {len(changed)} of {len(keys)} processed cities changed")


def stage_all_global(cfg):
    """All steps. The large cities are finished completely before the smaller ones start."""
    if cfg.get('NAMED_CITY_LIMITS', True):
        print("\n===== boundaries (named cities) =====", flush=True)
        stage_boundaries(cfg)
    print("\n===== catalogue =====", flush=True)
    stage_catalogue(cfg)
    for t in sorted(cfg['POP_TIERS'], reverse=True):
        print(f"\n########## urban centers with at least {t:,.0f} people ##########", flush=True)
        steps = (('build', lambda: stage_build(cfg, tiers=(t,))),
                 ('null', lambda: stage_null(cfg, min_pop=t)),
                 ('thinning', lambda: stage_thinning(cfg, min_pop=t)),
                 ('interventions', lambda: stage_interventions(cfg, min_pop=t)),
                 ('summaries', lambda: stage_summaries(cfg)))
        for name, fn in steps:
            print(f"\n===== {name} (tier >= {t:,.0f}) =====", flush=True)
            fn()


def stage_status(cfg, places=None):
    """How many cities are finished, how many failed, and the free disk space."""
    import urban_centres as uc
    if not os.path.exists(uc.CATALOGUE):
        print("no catalogue yet: run  python run_pipeline.py catalogue")
        return
    cat = uc.load_catalogue()
    cat['built'] = [uc.is_built(k) for k in cat.key]
    edges = sorted(set(cfg['POP_TIERS']) | {0}, reverse=True)
    print(f"{'tier':>22} {'built':>8} {'of':>7}")
    for hi, lo in zip([float('inf')] + edges[:-1], edges):
        d = cat[(cat['pop'] >= lo) & (cat['pop'] < hi)]
        print(f"{f'{lo:,.0f} - {hi:,.0f}' if hi != float('inf') else f'>= {lo:,.0f}':>22} {d.built.sum():>8,} "
              f"{len(d):>7,}")
    print(f"{'all':>22} {cat.built.sum():>8,} {len(cat):>7,}")
    if os.path.exists(uc.LOG):
        log = pd.read_csv(uc.LOG)
        bad = log[log.status != 'ok'].drop_duplicates('place', keep='last')
        bad = bad[~bad.place.map(uc.is_built)]
        print(f"failed (not built): {len(bad)}" + (f"; latest: {bad.place.iloc[-1]}: {bad.status.iloc[-1][:150]}"
                                                    if len(bad) else ''))
        ok = log[log.status == 'ok']
        if len(ok):
            print(f"median time per city {ok.seconds.median():.0f} s; last finished {ok.place.iloc[-1]} at "
                  f"{ok.utc.iloc[-1]}")
    du = shutil.disk_usage('.')
    print(f"disk: {du.free / 1e9:,.0f} GB free; Processed/ {_size('Processed'):,.1f} GB; "
          f"osm_work/ {_size('osm_work'):,.1f} GB")


def _size(d):
    """Size of a folder in GB."""
    tot = 0
    for root, _, files in os.walk(d):
        for f in files:
            try:
                tot += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return tot / 1e9


def stage_pilot(cfg, places):
    """All steps for a few cities, with maps to check them."""
    import minuteness as mn
    if _global(cfg):
        import urban_centres as uc
        if not os.path.exists(uc.CATALOGUE):
            stage_catalogue(cfg)
        keys = uc.resolve(places, uc.load_catalogue())
        stage_build(cfg, keys)
    else:
        stage_download(cfg, places)
        stage_process(cfg, places)
        keys = places
    mn.combine_results()
    m = pd.read_csv(os.path.join('Results',
                                 'city_metrics.csv')) if os.path.exists('Results/city_metrics.csv') else None
    for p in keys:
        if not os.path.exists(mn.npz_path(p)):
            continue
        print(f"  study-area check map: {mn.plot_study_area(p, show=False)}")
        r = m[(m.place == p) & (m.variant == 'main')] if m is not None else []
        if len(r):
            r = r.iloc[0]
            extra = ''
            if 'osm_building_km2' in r and pd.notna(r.osm_building_km2):
                extra = f"; OSM buildings {r.osm_building_km2:,.1f} km²"
            print(f"  {p}: residents {r.weight_total:,.0f}; within 15 min {r.coverage:.1%}; largest 15-min area "
                  f"{r.largest_cluster:.1%}; median minuteness {r.median_min:.1f} min; t95 {r.t_target_min:.1f} min"
                  f"{extra}")


STAGES = {'named': ['download', 'process', 'null', 'thinning', 'summaries', 'interventions', 'summaries']}


def main(argv=None):
    ap = argparse.ArgumentParser(description='Run the 15-minute-city analysis.')
    ap.add_argument(
        'stage', choices=[
            'all', 'pilot', 'status', 'refresh', 'boundaries', 'catalogue', 'build', 'download', 'process', 'null',
            'thinning', 'interventions', 'summaries'
        ])
    ap.add_argument('places', nargs='*', help='cities (names, "Name, Country" or GHSL ids); required for pilot')
    a = ap.parse_args(argv)
    cfg = dict(CONFIG)
    print(f"run_pipeline version {VERSION}; study: {cfg.get('STUDY')}; folder: {os.getcwd()}", flush=True)
    places = a.places or None
    if a.stage == 'pilot':
        if not places:
            ap.error('pilot needs at least one city')
        return stage_pilot(cfg, places)
    if a.stage == 'status':
        return stage_status(cfg)
    if a.stage == 'all' and _global(cfg):
        stage_all_global(cfg)
        print("\nDone. See Results/ and Results/pipeline_log.csv", flush=True)
        return
    order = STAGES[cfg.get('STUDY', 'urban_centres')] if a.stage == 'all' else [a.stage]
    fns = dict(refresh=stage_refresh, boundaries=stage_boundaries, catalogue=stage_catalogue, build=stage_build,
               download=stage_download, process=stage_process, null=stage_null, thinning=stage_thinning,
               interventions=stage_interventions, summaries=stage_summaries)
    for st in order:
        print(f"\n===== {st} =====", flush=True)
        fns[st](cfg, places)
    print("\nDone. See Results/ and Results/pipeline_log.csv", flush=True)


if __name__ == '__main__':
    if 'ipykernel' in sys.modules:
        print("run_pipeline loaded. In a notebook: import run_pipeline as rp; rp.main(['pilot', 'Dallas'])")
    else:
        main()
