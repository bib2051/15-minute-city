"""
make_synthetic_data.py - a small artificial data set, to try the analysis without downloading anything.

It makes 40 cities in ten invented countries: square street grids with some streets missing, and residents and
amenities that are denser in the center. The files have the format of the pipeline, and the measures, null models
and placement rules are computed with the real pipeline functions. The numbers have no meaning.

    python tests/make_synthetic_data.py try_folder      # 1 minute
    cd try_folder
    python ../analysis/run_all.py --quick
"""
import json
import os
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from shapely.geometry import Point, box

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'pipeline'))
import minuteness as mn         # noqa: E402  (needs the path above)
import run_pipeline as rp       # noqa: E402

CRS = 'EPSG:32614'
BLOCK, BORDER = 110.0, 19       # length of a block (m), and blocks of the buffer around the city (about 2 km)
COUNTRIES = [('Country A', 'High income', 'Europe'), ('Country B', 'High income', 'Northern America'),
             ('Country C', 'High income', 'Europe'), ('Country D', 'Upper Middle', 'Latin America and the Caribbean'),
             ('Country E', 'Upper Middle', 'Eastern and South-Eastern Asia'), ('Country F', 'Upper Middle', 'Europe'),
             ('Country G', 'Lower Middle', 'Central and Southern Asia'),
             ('Country H', 'Lower Middle', 'Sub-Saharan Africa'),
             ('Country I', 'Lower Middle', 'Eastern and South-Eastern Asia'),
             ('Country J', 'Low income', 'Sub-Saharan Africa')]
CITIES_PER_COUNTRY = 4
AMENITIES = {'High income': (25, 45), 'Upper Middle': (12, 26), 'Lower Middle': (7, 16), 'Low income': (4, 10)}


def write_city(place, uc_id, n, amenities, concentration, residents, completeness, seed, split=False):
    """One processed city with n x n intersections in the urban center, and its outline.

    amenities       smallest and largest number of amenities of every group of tags
    concentration   how strongly residents and amenities gather in the center
    split           a river cuts the streets inside the urban center, and only the buffer has a bridge"""
    rng = np.random.default_rng(seed)
    m = n + 2 * BORDER
    row, col = np.divmod(np.arange(m * m), m)
    xy = np.c_[col, row] * BLOCK + rng.normal(0, 12, (m * m, 2)) + [500000, 3600000]
    number = np.arange(m * m).reshape(m, m)
    a = np.r_[number[:, :-1].ravel(), number[:-1, :].ravel()]
    b = np.r_[number[:, 1:].ravel(), number[1:, :].ravel()]
    keep = rng.random(len(a)) > 0.08
    if split:
        river = (col[a] == m // 2) & (col[b] == m // 2 + 1)
        keep &= ~(river & (row[a] >= BORDER) & (row[a] < m - BORDER))
    a, b = a[keep], b[keep]
    # only the largest connected part, as in the pipeline
    _, part = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(m * m, m * m)), directed=False)
    nodes = np.flatnonzero(part == np.argmax(np.bincount(part)))
    new = np.full(m * m, -1)
    new[nodes] = np.arange(len(nodes))
    ok = new[a] >= 0
    a, b, xy, row, col = new[a[ok]], new[b[ok]], xy[nodes], row[nodes], col[nodes]
    N, length = len(nodes), np.hypot(*(xy[a] - xy[b]).T)
    A = coo_matrix((np.r_[length, length], (np.r_[a, b], np.r_[b, a])), shape=(N, N)).tocsr()
    inside = np.minimum.reduce([row, col, m - 1 - row, m - 1 - col]) >= BORDER
    far = np.hypot(row - m / 2, col - m / 2) / m                        # 0 in the center
    pop = rng.lognormal(3, 0.6, N) * np.exp(-2 * far) * (rng.random(N) > 0.15)
    pop *= residents / pop[inside].sum()
    chance = np.exp(-3 * concentration * far)
    groups, group_of, first, entries = list(mn.GROUPS), [], [0], []
    distance = np.empty((len(groups), N), np.float32)
    for g in range(len(groups)):
        count = max(1, int(rng.integers(*amenities) * (m / 64) ** 2))
        at = rng.choice(N, count, p=chance / chance.sum())
        distance[g] = dijkstra(A, directed=False, indices=np.unique(at), min_only=True)
        group_of += [g] * count
        entries += list(at)
        first += list(range(first[-1] + 1, first[-1] + 1 + count))
    area = (n * BLOCK) ** 2 / 1e6
    meta = dict(place=place, city=place.split(',')[0], country=place.split(', ')[1], uc_id=str(uc_id), has_uc=True,
                has_admin=True, extent_kind='', area_km2=dict(main=area, uc=area, admin=area),
                osm_building_km2=0.4 * area * completeness, osm_buildings=1000,
                osm_snapshot='2026-10-22T00:00:00Z', region='synthetic')
    np.savez_compressed(mn.npz_path(place), coords=xy, a_row=a.astype(np.int32), a_col=b.astype(np.int32),
                        a_len=length.astype(np.float32), inside_admin=inside, inside_uc=inside, inside_main=inside,
                        pop=pop, groups=np.array(groups), dist=distance, feat_group=np.array(group_of),
                        feat_ptr=np.array(first), feat_nodes=np.array(entries), crs=np.array(CRS),
                        meta=np.array(json.dumps(meta)))
    x0, y0 = 500000 + (BORDER - .5) * BLOCK, 3600000 + (BORDER - .5) * BLOCK
    center = box(x0, y0, x0 + n * BLOCK, y0 + n * BLOCK)
    outline = gpd.GeoDataFrame(dict(role=['uc', 'main', 'admin', 'extent']),
                               geometry=[center] * 3 + [center.buffer(2000)], crs=CRS)
    outline.to_crs('EPSG:4326').to_pickle(os.path.join('Study_areas', f'{place}.pkl'))
    return area


def main(folder):
    """Makes the whole data set in a folder."""
    os.makedirs(folder, exist_ok=True)
    os.chdir(folder)
    for d in ('Processed', 'Study_areas', 'Results'):
        os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(42)
    rows, places = [], []
    for c, (country, income, region) in enumerate(COUNTRIES):
        for j in range(CITIES_PER_COUNTRY):
            k = len(rows) + 1
            place = f'UC{9000 + k} City {k}, {country}'
            population = float(np.exp(rng.uniform(np.log(1.2e5), np.log(5e6))))
            completeness = rng.uniform(0.25, 0.9)
            area = write_city(place, 9000 + k, int(rng.choice([16, 24, 32, 40, 48])), AMENITIES[income],
                              rng.uniform(0.3, 1.5), population, completeness, seed=k, split=k in (7, 23))
            places.append(place)
            level = 0.92 - 0.12 * ['High income', 'Upper Middle', 'Lower Middle', 'Low income'].index(income)
            rows.append(dict(uc_id=9000 + k, key=place, name=f'City {k}', country=country, pop=population,
                             area_km2=area, income=income, sdg_region=region, builtup_m2=0.4 * area * 1e6,
                             named_city='', lon=-99 + 0.1 * k, lat=30 + c, hdi=level + rng.uniform(-0.05, 0.05)))
    # one urban center without any data, as in the real sample
    rows.append(dict(uc_id=9900, key='UC9900 City without data, Country A', name='City without data',
                     country='Country A', pop=4.5e5, area_km2=40.0, income='High income', sdg_region='Europe',
                     builtup_m2=1.6e7, named_city='', lon=0.0, lat=0.0, hdi=0.9))
    cat = pd.DataFrame(rows)
    cat.drop(columns='hdi').to_csv(os.path.join('Results', 'urban_centres.csv'), index=False)
    # the two GHSL files with the columns that the scripts read
    points = [Point(x, y) for x, y in zip(cat.lon, cat.lat)]
    gpd.GeoDataFrame(
        dict(ID_UC_G0=cat.uc_id, SC_GDP_SUM_2020=cat['pop'] * np.exp(6 * cat.hdi + rng.normal(5, 0.3, len(cat))),
             SC_SEC_HDI_2020=cat.hdi, SC_SEC_LET_2020=40 + 45 * cat.hdi, SC_SEC_SYT_2020=14 * cat.hdi,
             SC_SEC_PCO_2020=20 * cat.hdi, SC_SEC_PCY_2020=50 - 35 * cat.hdi, SC_CON_DSF_2023=200 * cat.hdi),
        geometry=points, crs='EPSG:4326').to_file(rp.CONFIG['SOCIO'], driver='GPKG')
    gpd.GeoDataFrame(
        dict(ID_UC_G0=cat.uc_id, GC_UCN_MAI_2025=cat.name, GC_CNT_GAD_2025=cat.country, GC_POP_TOT_2025=cat['pop'],
             GH_POP_TOT_2020=0.95 * cat['pop']), geometry=points,
        crs='EPSG:4326').to_file(rp.CONFIG['UCDB'], driver='GPKG')
    # a list of health facilities, for sample.py --health-list
    lon, lat = Transformer.from_crs(CRS, 'EPSG:4326', always_xy=True).transform(503500, 3603500)
    pd.DataFrame(dict(Long=lon + rng.normal(0, 0.01, 60), Lat=lat + rng.normal(0, 0.01, 60))).to_csv(
        'health_list.csv', index=False)
    # the measures, null models and placement rules of the pipeline
    for i, place in enumerate(places, 1):
        print(f'{i}/{len(places)} {place}', flush=True)
        mn.city_metrics(place)
        for kind in ('labels', 'relocate'):
            mn.null_model(place, n_iter=5, kind=kind)
        mn.thinning(place, fracs=(0.2,), reps=2)
    m = pd.concat([pd.read_csv(mn.per_city_csv('city_metrics', p)) for p in places])
    start = m[m.variant == 'main'].set_index('place').largest_cluster
    large = [r['key'] for r in rows[:-1] if r['pop'] >= 1e6 and start[r['key']] < 0.9]
    for i, place in enumerate(large):
        rules = rp.CONFIG['STRATEGIES'] if i < 8 else ('connector',)
        print(f'new amenities: {place}', flush=True)
        mn.run_interventions(place, strategies=rules, verbose=False)
    rp.stage_summaries(rp.CONFIG)


def write_overture():
    """The amenities of the cities once more, in the format of Overture Maps, so that overture.py can be tested
    without the internet. A fifth of them is missing, and some places are closed."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    labels = dict(supermarket='grocery_store', convenience='convenience_store', pharmacy='pharmacy',
                  primary_care='doctors_office', school='school', childcare='preschool', park='park',
                  playground='playground', library='library', community='community_center', bank_atm='bank',
                  post_office='post_office')
    to_lonlat = Transformer.from_crs(CRS, 'EPSG:4326', always_xy=True)
    rng, rows = np.random.default_rng(5), []
    for f in sorted(os.listdir('Processed')):
        city = mn.City(os.path.join('Processed', f))
        for i, g in enumerate(city.feat_group):
            if city.groups[g] in labels and rng.random() < 0.8:
                xy = city.coords[city.feat_nodes[city.feat_ptr[i]]] + rng.normal(0, 15, 2)
                rows.append((*to_lonlat.transform(*xy), labels[city.groups[g]], rng.uniform(0.3, 1)))
    d = pd.DataFrame(rows, columns=['lon', 'lat', 'label', 'confidence']).sort_values('lon')
    boxes = [dict(xmin=x - 1e-7, xmax=x + 1e-7, ymin=y - 1e-7, ymax=y + 1e-7) for x, y in zip(d.lon, d.lat)]
    table = pa.table(dict(
        bbox=pa.array(boxes), basic_category=list(d.label),
        taxonomy=pa.array([dict(primary=x, hierarchy=[x]) for x in d.label]), confidence=list(d.confidence),
        operating_status=['permanently_closed' if i % 50 == 0 else 'open' for i in range(len(d))]))
    os.makedirs('Overture', exist_ok=True)
    f = os.path.abspath(os.path.join('Overture', 'places.parquet'))
    pq.write_table(table, f)
    pd.DataFrame([dict(path=f, xmin=d.lon.min(), xmax=d.lon.max(), ymin=d.lat.min(), ymax=d.lat.max())]).to_csv(
        os.path.join('Overture', 'files.csv'), index=False)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
