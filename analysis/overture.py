"""
overture.py - an independent map of amenities (Section II B, Appendix D, Table VIII).

The places of Overture Maps come mainly from the data of companies and contain no OpenStreetMap data. We take them in
place of the OpenStreetMap amenities in 434 cities and compute the measures again. The streets and the
residents stay the same. Overture has few stops of public transport and gives a park as one point, so four maps are
compared:

    osm     the amenities of the paper
    ov      Overture for six needs, public transport from OpenStreetMap
    five    Overture for five needs, public transport and parks from OpenStreetMap (the one in the text)
    both    the two maps joined

    python analysis/overture.py cities --workers 10     # 5 minutes on our server, reads the places from the internet
    python analysis/overture.py                         # the tables and the numbers in the text

Needs pyarrow 19.0.1 or newer (version 19.0.0 crashes on these files).
"""
import io
import json
import os
import re
import time
import urllib.request

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from common import (
    CONTROLS, INCOME_ORDER, INCOME_SHORT, MINUTES, N_BOOT, PROCESSED, SEED, SNAP_M, TARGET,
    add_gap_and_islands, amenities_of, bootstrap, city_job, collect, command_line, coverage_and_largest,
    distance_from, load_city, minutes_per_meter, out_path, partial_corr, pct, run_cities, save_csv, say
)
from supply import logistic_fit
import connector_sites as cs

RELEASE = '2026-12-16.0'                       # the release used in the paper
STAC = 'https://stac.overturemaps.org'
CONFIDENCE = (0.5, 0.8)  # a place counts when its confidence is at least this (main result: 0.5)

# Categories of Overture that match our OpenStreetMap tags (old and new spellings). A place counts when its
# category or a parent of it is in the list. Public transport is not in the list.
LABELS = {need: set(names.split()) for need, names in {
    'Food supply': '''
        supermarket grocery_store grocery organic_grocery_store specialty_grocery_store convenience_store bakery
        butcher_shop butcher fruits_and_vegetables fruit_and_vegetable_store fruit_and_vegetable_shop
        greengrocer produce_store produce_market farmers_market public_market food_market marketplace''',
    'Healthcare': '''
        pharmacy drugstore doctor doctors_office physician family_practice general_practitioner
        internal_medicine pediatrician clinic medical_clinic walk_in_clinic urgent_care_clinic urgent_care
        community_health_center public_health_clinic medical_center health_center primary_care
        primary_care_clinic outpatient_care_facility dentist dental_clinic dentist_office general_dentistry
        hospital''',
    'Education & childcare': '''
        school elementary_school primary_school middle_school high_school secondary_school public_school
        private_school charter_school religious_school montessori_school waldorf_school preschool kindergarten
        nursery_school day_care_preschool day_care daycare child_care childcare child_care_and_day_care
        day_care_center child_care_center''',
    'Green space': '''
        park city_park public_park neighborhood_park playground''',
    'Culture & community': '''
        library public_library community_center community_centre social_center arts_center art_center
        cultural_center performing_arts_center theatre theater performing_arts_theater performing_arts_theatre
        cinema movie_theater drive_in_theater outdoor_movies''',
    'Everyday services': '''
        bank banks bank_credit_union bank_or_credit_union credit_union atm atms money_transfer
        money_transfer_service money_transfer_services currency_exchange post_office town_hall townhall
        city_hall''',
}.items()}
# places with one of these categories are not counted, whatever their parents are
NOT_COUNTED = set('''
    dog_park national_park state_park memorial_park skate_park water_park amusement_park theme_park rv_park
    trailer_park mobile_home_park business_park office_park industrial_park parking animal_hospital veterinarian
    veterinary_clinic blood_bank food_bank medical_school driving_school dance_school music_school
    language_school cooking_school flight_school art_school beauty_school cosmetology_school vocational_school
    vocational_and_technical_school specialty_school traffic_school school_district_office
    school_district_offices bank_equipment_service medical_supply_store health_insurance_office'''.split())
# to look through the categories that we did not count but that sound related
RELATED = re.compile(r'market|grocer|food_store|baker|butcher|pharm|drug|doctor|physician|clinic|medical|health|dent|'
                     r'hospital|school|preschool|kinder|nursery|day_?care|child|park|playground|garden|librar|'
                     r'communit|cultur|arts|theat|cinema|movie|bank|atm|credit|money|currency|post|hall|civic')


# ---------------------------------------------------------------------------------------------------------------
# Reading the places
# ---------------------------------------------------------------------------------------------------------------
def latest_release():
    """Name of the latest release of Overture Maps."""
    with urllib.request.urlopen(f'{STAC}/catalog.json', timeout=60) as r:
        return json.load(r)['latest']


def s3():
    """Public storage of the Overture files."""
    from pyarrow import fs as pafs
    return pafs.S3FileSystem(anonymous=True, region='us-west-2', connect_timeout=60, request_timeout=300)


def place_files(release):
    """The files of the release with the box that each one covers, from the index of Overture (kept on disk). If
    the index cannot be read, all files are listed and searched, which is slower."""
    f = out_path(f'files_{release}.csv', 'overture')
    if os.path.exists(f):
        return pd.read_csv(f)
    try:
        import urllib.request
        import pyarrow.parquet as pq
        with urllib.request.urlopen(f'{STAC}/{release}/collections.parquet', timeout=120) as r:
            t = pq.read_table(io.BytesIO(r.read())).to_pylist()
        rows = [dict(path=x['assets']['aws']['alternate']['s3']['href'][len('s3://'):],
                     **{k: float(x['bbox'][k]) for k in ('xmin', 'ymin', 'xmax', 'ymax')})
                for x in t if x.get('collection') == 'place' and x.get('type') == 'Feature']
    except Exception as e:
        print(f'  the Overture index could not be read ({type(e).__name__}: {e}); listing the files on S3',
              flush=True)
        rows = []
    if not rows:
        from pyarrow import fs as pafs
        sel = pafs.FileSelector(f'overturemaps-us-west-2/release/{release}/theme=places/type=place/', recursive=True)
        rows = [
            dict(path=x.path, xmin=-180.0, ymin=-90.0, xmax=180.0, ymax=90.0) for x in s3().get_file_info(sel)
            if x.is_file and x.path.endswith('.parquet')
        ]
    if not rows:
        raise RuntimeError(f'no Overture place files found for release {release}')
    d = pd.DataFrame(rows)
    save_csv(d, f)
    return d


def transformers(city):
    """From longitude and latitude to the coordinates of the city, and back."""
    from pyproj import CRS, Transformer
    return Transformer.from_crs('EPSG:4326', CRS.from_user_input(city.crs), always_xy=True), \
        Transformer.from_crs(CRS.from_user_input(city.crs), 'EPSG:4326', always_xy=True)


_DATASETS = {}


def read_places(files, box, local=None):
    """Overture places in a box of longitude and latitude, without the closed ones."""
    import pyarrow
    if pyarrow.__version__ == '19.0.0':            # a bug of this version kills the process on these files
        raise RuntimeError('pyarrow 19.0.0 cannot read these files (mismatch); install 19.0.1 or newer')
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    q = files[(files.xmin < box[2]) & (files.xmax > box[0]) & (files.ymin < box[3]) & (files.ymax > box[1])]
    if not len(q):
        return pd.DataFrame(columns=['lon', 'lat', 'labels', 'confidence'])
    key = tuple(sorted(q.path))
    if key not in _DATASETS:                       # every process opens the files only once
        _DATASETS.clear()
        _DATASETS[key] = ds.dataset(list(key), filesystem=None if local else s3(), format='parquet')
    d = _DATASETS[key]
    have = set(d.schema.names)
    cols = [
        c for c in ('bbox', 'basic_category', 'taxonomy', 'categories', 'confidence', 'operating_status') if c in have
    ]
    flt = ((pc.field('bbox', 'xmin') < box[2]) & (pc.field('bbox', 'xmax') > box[0]) &
           (pc.field('bbox', 'ymin') < box[3]) & (pc.field('bbox', 'ymax') > box[1]))
    out = []
    for x in d.to_table(columns=cols, filter=flt).to_pylist():
        if str(x.get('operating_status') or 'open').lower() in ('permanently_closed', 'closed'):
            continue
        lab = set()
        if x.get('basic_category'):
            lab.add(x['basic_category'])
        tx = x.get('taxonomy') or {}
        lab |= set(tx.get('hierarchy') or []) | ({tx['primary']} if tx.get('primary') else set())
        ct = x.get('categories') or {}
        if ct.get('primary'):
            lab.add(ct['primary'])
        b = x['bbox']
        out.append(((b['xmin'] + b['xmax']) / 2, (b['ymin'] + b['ymax']) / 2, lab, x.get('confidence'),
                    tx.get('primary') or x.get('basic_category') or ct.get('primary') or ''))
    return pd.DataFrame(out, columns=['lon', 'lat', 'labels', 'confidence', 'primary'])


# ---------------------------------------------------------------------------------------------------------------
# One city on the four maps
# ---------------------------------------------------------------------------------------------------------------
@city_job
def overture_city(job):
    """The measures of one city on the four maps, and how many amenities the two maps have and share."""
    city, cfg, names, cd, w, active = load_city(job['place'])
    k, W, xy = minutes_per_meter(cfg), float(w.sum()), city.coords
    to_xy, to_ll = transformers(city)
    lo, hi = xy.min(0) - SNAP_M, xy.max(0) + SNAP_M
    mid = (lo + hi) / 2
    cx, cy = to_ll.transform([lo[0], lo[0], hi[0], hi[0], mid[0], mid[0], lo[0], hi[0]],
                             [lo[1], hi[1], lo[1], hi[1], lo[1], hi[1], mid[1], mid[1]])
    files = pd.read_csv(job['files'])
    for attempt in range(4):
        try:
            allp = read_places(files, (min(cx), min(cy), max(cx), max(cy)), local=job.get('local'))
            break
        except Exception as e:
            if attempt == 3 or 'mismatch' in str(e):               # not a problem of the connection
                raise
            time.sleep(20 * (attempt + 1))                         # try again after a pause
    conf = pd.to_numeric(allp.confidence, errors='coerce').fillna(1.0).to_numpy(float) if len(allp) else np.zeros(0)
    if len(allp):
        px, py = to_xy.transform(allp.lon.to_numpy(float), allp.lat.to_numpy(float))
        P = np.column_stack([px, py])
        near, node = cKDTree(xy).query(P, distance_upper_bound=SNAP_M)       # nearest intersection, at most 200 m
    else:
        P, near, node = np.zeros((0, 2)), np.zeros(0), np.zeros(0, int)
    own = allp.primary.to_numpy(object) if len(allp) else np.zeros(0, object)
    hits = {
        nm: np.array([bool(s & LABELS[nm]) and o not in NOT_COUNTED
                      for s, o in zip(allp.labels, own)], bool) if len(allp) else np.zeros(0, bool)
        for nm in LABELS
    }
    f_idx, lab, first, inside = amenities_of(city, active, cfg['basket'])
    rows = []
    for thr in job['confidence']:
        good = conf >= thr
        row = dict(place=city.place, confidence=thr, places=int(good.sum()))
        d_ov, d_five = cd.copy(), cd.copy()                      # distances to the needs on two of the maps
        for c, nm in enumerate(names):
            ofirst = first[lab == c]                             # OpenStreetMap amenities, one point each
            o_in = ofirst[active[ofirst]] if len(ofirst) else ofirst
            row[f'osm:{nm}'] = int(len(o_in))
            if nm not in LABELS:
                continue
            ok = hits[nm] & good & np.isfinite(near)
            src = node[ok]
            inn = active[src] if len(src) else np.zeros(0, bool)
            row[f'ov:{nm}'] = int(inn.sum())
            d_ov[c] = distance_from(city.A, src)
            if nm != 'Green space':
                d_five[c] = d_ov[c]
            # share of the amenities that have an amenity of the same need on the other map within 150 m
            if len(o_in) and ok.any():
                row[f'osm_found:{nm}'] = float((cKDTree(P[ok]).query(xy[o_in])[0] <= 150).mean())
            if len(ofirst) and inn.any():
                row[f'ov_found:{nm}'] = float((cKDTree(xy[ofirst]).query(P[ok][inn])[0] <= 150).mean())
        for tag, d in (('osm', cd), ('ov', d_ov), ('five', d_five), ('both', np.minimum(cd, d_ov))):
            a = np.where(active, d.max(0) * k, np.inf)
            row[f'{tag}_C15'], row[f'{tag}_P15'] = coverage_and_largest(city.A, a <= MINUTES, w, W)
            row[f'{tag}_median'] = float(cs.weighted_quantile(a, w, 0.5))
        used = np.any([hits[nm] for nm in LABELS], axis=0) & good if len(allp) else np.zeros(0, bool)
        for col, mask in (('used_labels', used), ('unused_labels', ~used & good)):
            v = allp.primary[mask].value_counts() if len(allp) else pd.Series(dtype=int)
            row[col] = json.dumps(
                {str(x): int(n)
                 for x, n in v.items() if col == 'used_labels' or RELATED.search(str(x))}, ensure_ascii=False)
        rows.append(row)
    return pd.DataFrame(rows)


def overture(m, workers=4, places=None, per_group=110, confidence=CONFIDENCE, release=None, files=None, local=None):
    """At most 110 random cities per income group and the four example cities. files and local are for the tests,
    which read a small file on disk in place of the Overture files on the internet."""
    if files is None:
        release = release or RELEASE
        try:
            place_files(release)
        except Exception as e:                     # Overture deletes old releases after some time
            print(f'  release {release} cannot be read ({type(e).__name__}); taking the latest one', flush=True)
            release = latest_release()
            place_files(release)
        files = os.path.abspath(out_path(f'files_{release}.csv', 'overture'))
        print(f'  Overture release {release}', flush=True)
        with open(out_path('release.txt', 'overture'), 'w') as h:
            h.write(release)
    read_places(pd.read_csv(files), (0.0, 0.0, 0.0, 0.0), local=local)         # stops here if pyarrow is too old
    if places is None:
        rng, places = np.random.default_rng(SEED), []
        for inc in INCOME_ORDER:
            q = sorted(m[m.main & (m.income == inc)].place)
            places += [str(x) for x in rng.permutation(q)[:per_group]]
        always = [p for p in m.place[m.main] for n in ('Dallas', 'Paris, France', 'Amsterdam', 'Rotterdam') if n in p]
        places = [p for p in dict.fromkeys(always + places) if os.path.exists(os.path.join(PROCESSED, f'{p}.npz'))]
    run_cities('overture', overture_city, places, workers, m,
               extra=dict(files=files, confidence=list(confidence), local=local), big_first=False, tasks=5)
    overture_summary(m)


# ---------------------------------------------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------------------------------------------
def main_results_on_both_maps(d, thr, n_boot=500):
    """The main results of the paper on every map, for the same cities: the supply that goes with the first target,
    and the islands of more developed cities at the same coverage. thr is the confidence cutoff."""
    needs = [c[4:] for c in d.columns if c.startswith('osm:')]
    area = pd.to_numeric(d.area_km2, errors='coerce')
    osm = {n: d[f'osm:{n}'].fillna(0) for n in needs}
    ov = {n: d[f'ov:{n}'].fillna(0) if f'ov:{n}' in d else osm[n] for n in needs}
    count = dict(osm=osm, ov=ov, five={n: osm[n] if n == 'Green space' else ov[n] for n in needs})
    label = dict(osm='OpenStreetMap', ov='Overture (stops from OSM)', five='Overture (stops and parks from OSM)',
                 both='both maps joined')
    draws, rows = None, []
    say(f'    Main results of the paper in the same {len(d)} cities:')
    for t, name in label.items():
        P, C = d[f'{t}_P15'], d[f'{t}_C15']
        r = dict(confidence=thr, map=name, cities=len(d), one_half=int((P >= 0.5).sum()),
                 share95=int((P >= TARGET).sum()), C15=C.median(), P15=P.median(),
                 islands_pooled=float(((C - P) * d.weight_total).sum() / (C * d.weight_total).sum()))
        txt = (f'      {name:<36} one half reached by {r["one_half"]}, 95% by {r["share95"]}; islands hold '
               f'{pct(r["islands_pooled"])} of all covered residents')
        if t in count:
            lam = pd.concat(count[t], axis=1).min(axis=1) / area
            q = pd.DataFrame(
                dict(country=d.country, x=np.log(lam.where(lam > 0)), y=(P >= 0.5).astype(float),
                     E=np.log(d[f'{t}_median'].where(d[f'{t}_median'] > 0) / MINUTES)))
            q = q[q.x.notna()].reset_index(drop=True)
            g = [i.to_numpy() for i in q.groupby('country').groups.values()]
            rng = np.random.default_rng(SEED)
            draws = [np.concatenate([g[k] for k in rng.integers(0, len(g), len(g))]) for _ in range(n_boot)]
            x, y = q.x.to_numpy(), q.y.to_numpy()

            def half(i=slice(None)):
                b = logistic_fit(x[i], y[i])
                return np.exp(-b[0] / b[1])
            if y.sum() >= 5:
                B = [half(i) for i in draws if y[i].sum() >= 3]
                r['supply_half'], r['lo'], r['hi'] = half(), *np.percentile(B, [2.5, 97.5])
            f = np.isfinite(q.E)
            slope, icpt = np.polyfit(q.x[f], q.E[f], 1)
            up = lam >= 1
            r.update(slope=slope, R2=float(np.corrcoef(q.x[f], q.E[f])[0, 1]**2),
                     supply_15min=float(np.exp(-icpt / slope)), above=int(up.sum()),
                     above_reach=int((P[up] >= 0.5).sum()), below=int((~up).sum()),
                     below_reach=int((P[~up] >= 0.5).sum()))
            txt += (
                f'; supply of the scarcest need at which half of the cities reach one half: '
                f'{r.get("supply_half", np.nan):.2f} per km2 [{r.get("lo", np.nan):.2f}, {r.get("hi", np.nan):.2f}]; '
                f'with at least 1 per km2 {r["above_reach"]} of {r["above"]}, the others {r["below_reach"]} of '
                f'{r["below"]}; E against ln(supply): slope {slope:.2f}, R2 {r["R2"]:.2f}, 15 min at '
                f'{r["supply_15min"]:.2f} per km2'
            )
        say(txt)
        if 'HDI' in d:
            # a city without some need on this map has no median walk; it counts as the farthest
            z = d.assign(_i=C - P, _c=C, _e=d[f'{t}_median'].replace([np.inf, np.nan], 1e6))
            for lab, a, c in (('islands at the same coverage', '_i', ['_c']),
                              ('the same with the three controls', '_i', ['_c'] + CONTROLS),
                              ('median walk', '_e', []),
                              ('median walk with the three controls', '_e', CONTROLS)):
                v = partial_corr(z, a, 'HDI', c)
                lo, hi = bootstrap(lambda w: partial_corr(w, a, 'HDI', c), z, n_boot)
                r[f'HDI, {lab}'], r[f'HDI, {lab} lo'], r[f'HDI, {lab} hi'] = v, lo, hi
            say('        rank correlation with HDI: ' +
                '; '.join(f'{k[5:]} {r[k]:+.2f} [{r[k + " lo"]:+.2f}, {r[k + " hi"]:+.2f}]'
                          for k in list(r) if k.startswith('HDI,') and not k.endswith((' lo', ' hi'))))
        rows.append(r)
    pd.DataFrame(rows).to_csv(out_path(f'overture_main_results_{thr:g}.csv'), index=False)
    # these counts and examples use the Overture map with the stops and parks from OpenStreetMap, as in the paper
    a, b = d.osm_P15 >= 0.5, d.five_P15 >= 0.5
    say(f'      One half reached on both maps {int((a & b).sum())}, only on OpenStreetMap {int((a & ~b).sum())}, '
        f'only on Overture (stops and parks from OSM) {int((~a & b).sum())}')
    for n in ('Amsterdam', 'Rotterdam', 'Paris, France', 'Dallas'):
        for x in d[d.place.str.contains(n)].itertuples():
            say(f'      {x.place}: C and P_inf OpenStreetMap {x.osm_C15:.2f}, {x.osm_P15:.2f}; Overture '
                f'{x.five_C15:.2f}, {x.five_P15:.2f}; joined {x.both_C15:.2f}, {x.both_P15:.2f}')
    five = [n for n in needs if n not in ('Healthcare', 'Transit')]
    k = sum(osm[n] for n in five) / sum(ov[n] for n in five).replace(0, np.nan)
    say('      Amenities of the five needs other than health care and transport, OpenStreetMap divided by Overture, '
        'median city: '
        + ', '.join(f'{INCOME_SHORT[i]} {k[d.income == i].median():.2f}' for i in INCOME_ORDER))


def overture_summary(m, n_boot=N_BOOT):
    """For every confidence cutoff: the amenities on both maps, the measures on the four maps, their correlation with
    development, and the main results of the paper."""
    T = collect('overture')
    if T.empty:
        return
    say('', f'## Overture Maps against OpenStreetMap: {T.place.nunique()} cities')
    out = []
    for q, thr in enumerate(sorted(T.confidence.unique())):
        d = add_gap_and_islands(m[m.main]).merge(T[T.confidence == thr], on='place')
        if d.empty:
            continue
        d.to_csv(out_path(f'overture_per_city_{thr:g}.csv'), index=False)
        say(f'  Confidence of at least {thr:g}: {len(d)} cities in {d.country.nunique()} countries '
            f'({", ".join(f"{INCOME_SHORT[i]} {int((d.income == i).sum())}" for i in INCOME_ORDER)})')
        rows = []
        for nm in LABELS:
            if f'ov:{nm}' not in d:
                continue
            a, b = d[f'osm:{nm}'].fillna(0), d[f'ov:{nm}'].fillna(0)
            ratio = a / b.where(b > 0)
            r = dict(need=nm, osm=int(a.sum()), overture=int(b.sum()), ratio_median=float(ratio.median()),
                     rho=spearmanr(a / d.weight_total, b / d.weight_total)[0],
                     osm_found=d.get(f'osm_found:{nm}', pd.Series(dtype=float)).median(),
                     overture_found=d.get(f'ov_found:{nm}', pd.Series(dtype=float)).median(),
                     **{f'ratio_{INCOME_SHORT[i]}': float(ratio[d.income == i].median()) for i in INCOME_ORDER})
            rows.append(r)
            if q == 0:
                say(f'    {nm:<22} OSM {r["osm"]:>8,}  Overture {r["overture"]:>8,}  OSM/Overture in the median city '
                    f'{r["ratio_median"]:.2f} ('
                    + ', '.join(f'{INCOME_SHORT[i]} {r["ratio_" + INCOME_SHORT[i]]:.2f}' for i in INCOME_ORDER)
                    + f'); rank correlation per resident {r["rho"]:.2f}; found in '
                    f'the other map within 150 m: OSM {pct(r["osm_found"])}, Overture {pct(r["overture_found"])}')
        pd.DataFrame(rows).to_csv(out_path(f'overture_needs_{thr:g}.csv'), index=False)
        tags = (('osm', 'OpenStreetMap'), ('ov', 'Overture (stops from OSM)'),
                ('five', 'Overture (stops and parks from OSM)'), ('both', 'both maps joined'))
        for t, _ in tags:
            d[f'E_{t}'] = np.log(d[f'{t}_median'].replace([0, np.inf], np.nan) / MINUTES)
        fin = np.all([np.isfinite(d[f'E_{t}']) for t, _ in tags], axis=0)
        z = d[fin]
        say(f'    The median gap E exists on every map in {len(z)} cities; results on these cities:')
        for t, name in tags:
            r = dict(confidence=thr, map=name, cities=len(z), median_walk=z[f'{t}_median'].median(),
                     C15=z[f'{t}_C15'].median(), P15=z[f'{t}_P15'].median(),
                     one_half=float((z[f'{t}_P15'] >= 0.5).mean()), rho_E=spearmanr(z.E_osm, z[f'E_{t}'])[0],
                     rho_C=spearmanr(z.osm_C15, z[f'{t}_C15'])[0], rho_P=spearmanr(z.osm_P15, z[f'{t}_P15'])[0],
                     **{f'median_{INCOME_SHORT[i]}': z[z.income == i][f'{t}_median'].median() for i in INCOME_ORDER})
            txt = []
            for ind in ('HDI', 'GDP per capita'):
                if ind in z and z[ind].notna().sum() > 30:
                    for lab_, c in (('', ()), (' with controls', CONTROLS)):
                        v = partial_corr(z, f'E_{t}', ind, c)
                        l, h = bootstrap(lambda x: partial_corr(x, f'E_{t}', ind, c), z, n_boot)
                        r[f'{ind}{lab_}'], r[f'{ind}{lab_} lo'], r[f'{ind}{lab_} hi'] = v, l, h
                        txt.append(f'{ind}{lab_} {v:+.2f} [{l:+.2f}, {h:+.2f}]')
            out.append(r)
            say(f'      {name:<36} walk {r["median_walk"]:.1f} min, C {r["C15"]:.2f}, P {r["P15"]:.2f}, one half '
                f'reached by {pct(r["one_half"])}; rank correlation with the OSM map: E {r["rho_E"]:.2f}, C '
                f'{r["rho_C"]:.2f}, P {r["rho_P"]:.2f}; walk by income: ' +
                ', '.join(f'{INCOME_SHORT[i]} {r["median_" + INCOME_SHORT[i]]:.1f}' for i in INCOME_ORDER)
                + ('; E and ' + ', '.join(txt) if txt else ''))
        for name, none in (('at least one of the maps', d[~fin]),
                           ('the Overture map (stops and parks from OSM)', d[~np.isfinite(d.E_five)])):
            say(f'    No median gap on {name}: {len(none)} of the {len(d)} cities, '
                f'{int((none.income == "Low income").sum())} of them of low income')
        few = pd.concat(
            {
                n: d[f'osm:{n}' if n in ('Transit', 'Green space') else f'ov:{n}'].fillna(0)
                for n in LABELS if f'ov:{n}' in d
            }, axis=1).join(d['osm:Transit'].fillna(0).rename('Transit'))
        say('    Scarcest need on this map, cities with all needs: ' + ', '.join(
            f'{n} in {k} cities' for n, k in few[few.min(axis=1) > 0].idxmin(axis=1).value_counts().items()))
        main_results_on_both_maps(d, thr)
    pd.DataFrame(out).to_csv(out_path('overture_summary.csv'), index=False)
    first = T[T.confidence == T.confidence.min()]
    for col, t in (('used_labels', 'counted'), ('unused_labels', 'NOT counted although the name looks related')):
        tot = {}
        for x in first[col].dropna():
            for a, b in json.loads(x).items():
                tot[a] = tot.get(a, 0) + b
        v = pd.Series(tot, dtype=float).sort_values(ascending=False)
        v.rename('places').to_csv(out_path(f'overture_{col}.csv'))
        say(f'    Labels {t}: ' + ', '.join(f'{a} {int(b):,}' for a, b in v.head(30).items()))


if __name__ == '__main__':
    command_line('overture', __doc__, [overture_summary], {'cities': overture})
