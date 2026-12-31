"""
other_indicators.py - comparisons with other data by city name or urban center.

describe_files         what the CSV files of other indicators contain (United Nations, UN-Habitat ...)
transport_emissions    the measures against CO2 per resident from road transport (GHSL emissions table, EDGAR
                       data). These emissions are partly spread by population and roads, so the result says little
                       about travel.
open_space             share of public open space (UN-Habitat) against the green space and the streets in
                       OpenStreetMap

    python extras/other_indicators.py
"""
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from extras_common import extras_path      # first, because it sets the path
from common import (
    N_BOOT, PROCESSED, R, city_table, country_draws, interval, rank_partial, read_ghsl, say
)
import correlations as cr
import minuteness as mn

DATA = 'Data'
INDICATOR_FILES = ('UN.csv', 'EGOV_DATA_2022.csv', 'Habitat.csv', 'Share.csv', 'Public Transport.csv')
METADATA = re.compile(r'year|date|time|period|source|unit|indicator|series|database|survey|note|footnote|type|'
                      r'measure|definition|code|area|country|region', re.I)


def describe_files(data_dir=DATA):
    """Columns, years and sources of every indicator file, and the number of cities with each indicator."""
    say('', '## The files of other indicators')
    try:
        used = set(cr.INDICATORS)
    except Exception:
        used = set()
    rows, md = [], ['# Files of other indicators', '']
    for fname in INDICATOR_FILES:
        p = os.path.join(data_dir, fname)
        if not os.path.exists(p):
            say(f'  {fname}: not found in {data_dir}/')
            continue
        df = pd.read_csv(p, low_memory=False)
        md += [f'## {fname}', f'{len(df):,} rows, {df.shape[1]} columns', '']
        say(f'  {fname}: {len(df):,} rows, {df.shape[1]} columns')
        for c in df.columns:
            s = df[c]
            role = 'indicator' if c in used or c in ('Value of the indicator',) else (
                'metadata' if METADATA.search(str(c)) else 'other')
            uniq = s.dropna().astype(str).unique()
            ex = '; '.join(uniq[:6])
            rows.append(dict(file=fname, column=c, role=role, non_missing=int(s.notna().sum()), distinct=len(uniq),
                             examples=ex[:300]))
            if role != 'other' or len(uniq) <= 12:
                md.append(f'- **{c}** ({role}, {s.notna().sum():,} values, {len(uniq):,} distinct): {ex[:300]}')
            if role == 'metadata' and len(uniq) <= 12:
                say(f'    {c}: {ex[:160]}')
        if used and not any(c in used or c == 'Value of the indicator' for c in df.columns):
            say(f'    none of its columns is an indicator used in the correlations '
                f'({", ".join(map(str, df.columns))})')
            md.append(f'- **No column of {fname} is used in the correlations.**')
        md.append('')
    t = pd.DataFrame(rows)
    t.to_csv(extras_path('indicator_columns.csv'), index=False)
    cp = os.path.join(R, 'correlations.csv')
    if os.path.exists(cp):
        c = pd.read_csv(cp)
        c = c[c.measure == 'median_min'] if 'measure' in c else c
        n = c[~c.indicator.astype(str).str.startswith('GHSL')][['indicator', 'n', 'rho']]
        md += ['## Cities with each indicator', '',
               n.to_string(index=False), '']
        say('  Cities with each indicator: ' +
            ', '.join(f'{a} {int(b)}' for a, b in zip(n.indicator, n.n)))
    with open(extras_path('indicator_files.md'), 'w') as f:
        f.write('\n'.join(md))
    say('  Details: Results/extras/indicator_files.md')
    return t


EMISSIONS_FILES = ('*EMISSION*R2024A*.gpkg', '*EMISSION*R2024A*.csv', '*EMISSION*R2024A*.xlsx', '*EMISSION*.gpkg',
                   '*Emission*.gpkg', '*emission*.csv')


def find_file(patterns, roots=('.', 'Data', 'GHSL', 'ghsl', '..')):
    """The first file that fits one of the patterns."""
    for root in roots:
        for pat in patterns:
            for depth in ('', '*', os.path.join('*', '*')):
                hits = sorted(glob.glob(os.path.join(root, depth, pat)))
                if hits:
                    return hits[0]
    return None


def transport_emissions(m, path=None, year=2020, extra=None, n_boot=N_BOOT):
    """Rank correlations of the measures with CO2 per resident from road transport, over all cities and within
    countries. Density, size, GDP per capita and completeness are held fixed, and for the largest area also the
    coverage. The CO2 of homes is a comparison that should not depend on the measures. extra = (csv file, column)
    adds another outcome. EDGAR spreads the emissions of a country over a grid with the help of roads and
    population, so the value of a city partly shows these data and not how its residents travel."""
    say('', '## CO2 from road transport per resident')
    d = m[m.main].copy()
    outs = {}
    path = path or find_file(EMISSIONS_FILES)
    if path:
        cols = ['ID_UC_G0'] + [f'EM_CO2_{s}_{year}' for s in ('TRA', 'RES', 'ENE', 'IND')]
        e = read_ghsl(path, cols)
        for c in e.columns:
            e[c] = pd.to_numeric(e[c], errors='coerce')
        e = e.rename(columns={'ID_UC_G0': 'uc_id'})
        e['uc_id'] = e.uc_id.astype('Int64')
        d = d.merge(e, on='uc_id', how='left')
        popc = 'pop_2020' if 'pop_2020' in d else 'pop'
        for s, lab in (('TRA', 'transport CO2 per resident'), ('RES', 'CO2 of homes per resident')):
            c = f'EM_CO2_{s}_{year}'
            if c in d:
                d[lab] = np.log((d[c] / pd.to_numeric(d[popc], errors='coerce')).where(lambda v: v > 0))
                outs[lab] = lab
        say(f'  Emissions: {path} ({d[f"EM_CO2_TRA_{year}"].notna().sum() if f"EM_CO2_TRA_{year}" in d else 0} '
            f'main-sample cities matched)')
    else:
        say('  The GHSL emissions theme was not found. Download the GHS-UCDB R2024A package from the JRC data '
            'catalogue (it holds GHS_UCDB_THEME_EMISSIONS_GLOBE_R2024A) and put the file in the project folder, or '
            'pass path=...')
    if extra:
        f, col = extra
        x = pd.read_csv(f)
        key = 'uc_id' if 'uc_id' in x else 'place'
        if key == 'uc_id':
            x['uc_id'] = pd.to_numeric(x.uc_id, errors='coerce').astype('Int64')
        d = d.merge(x[[key, col]], on=key, how='left')
        outs[col] = col
    if not outs:
        return None
    gdp = pd.to_numeric(d['GDP per capita'], errors='coerce') if 'GDP per capita' in d else pd.Series(
        np.nan, index=d.index)
    d['log_gdp'] = np.log(gdp.where(gdp > 0))
    popg = pd.to_numeric(d['pop_2020'] if 'pop_2020' in d else d['pop'], errors='coerce')
    d['log_pop_ghsl'] = np.log(popg.where(popg > 0))      # population that the outcomes are divided by
    controls = ['log_density', 'log_residents', 'log_pop_ghsl', 'log_gdp', 'osm_completeness']
    meas = {'P_inf(15)': 'largest_cluster', 'fragmentation F(15)': 'fragmentation', 'coverage C(15)': 'coverage',
            'median minuteness': 'median_min', 'tau_c': 'tau_c_min'}
    rows = []
    for oname, oc in outs.items():
        for mname, mc in meas.items():
            specs = [('controls', controls)]
            if mc in ('largest_cluster', 'fragmentation'):
                specs.append(('controls + coverage', controls + ['coverage']))
            for sname, Zc in specs:
                cols = list(dict.fromkeys([oc, mc] + Zc + ['country']))
                e = d[cols].replace([np.inf, -np.inf], np.nan).dropna()
                if len(e) < 30:
                    continue
                x, y, Z, g = e[mc].to_numpy(), e[oc].to_numpy(), e[Zc].to_numpy(), e.country.to_numpy()
                st = {'pooled': lambda i, gg: rank_partial(x[i], y[i], Z[i]),
                      'within countries': lambda i, gg: rank_partial(x[i], y[i], Z[i], gg)}
                boots = {k: [] for k in st}
                for idx, grp in country_draws(g, n_boot):
                    for k, fn in st.items():
                        boots[k].append(fn(idx, grp))
                for k, fn in st.items():
                    lo, hi = interval(boots[k])
                    rows.append(dict(outcome=oname, measure=mname, controls=sname, spec=k, cities=len(e),
                                     countries=len(set(g)), rho=fn(np.arange(len(e)), g), lo=lo, hi=hi))
    O = pd.DataFrame(rows)
    O.to_csv(extras_path('transport_emissions.csv'), index=False)
    for oname in outs:
        say(f'  {oname} (rank partial correlation [country-block 95% interval]):')
        for _, r in O[O.outcome == oname].iterrows():
            say(f'    {r.measure:<20} {r.controls:<20} {r.spec:<17} {r.rho:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}] '
                f'(n={r.cities})')
    return O


def open_space(m, data_dir=DATA, radius_m=400.0):
    """Data/Share.csv holds the share of land in open public space (PS) and in streets (ST), and the share of
    residents near an open space (Walk_PS). They are compared with the share of residents within radius_m of a park
    or playground and with the length of the streets per km2 in OpenStreetMap, for the cities whose name
    matches."""
    say('', '## Public open space against OpenStreetMap')
    f = os.path.join(data_dir, 'Share.csv')
    if not os.path.exists(f):
        say(f'  {f} not found')
        return None
    sh = pd.read_csv(f)
    if 'City' not in sh:
        say('  Share.csv has no City column')
        return None
    sh['City'] = cr._clean(sh['City'])
    sh = sh.groupby('City', as_index=False).mean(numeric_only=True)
    d = m[m.main].copy()
    named = d['named_city'].fillna('').astype(str) if 'named_city' in d else pd.Series('', index=d.index)
    d['City'] = cr._clean(named.str.split(',').str[0])
    d = d[named != '']
    d = d[~d.City.duplicated(keep=False)]
    x = d.merge(sh, on='City')
    rows = []
    for _, r in x.iterrows():
        p = os.path.join(PROCESSED, f'{r.place}.npz')
        if not os.path.exists(p):
            continue
        city = mn.City(p)
        names, cd = city.class_dist('main')
        w, active, _ = city.weights('pop', 'main')
        W = w.sum()
        A = city.A.tocoo()
        both = active[A.row] & active[A.col]
        area = (city.meta.get('area_km2') or {}).get('main')
        rows.append(dict(place=r.place, green_within=float(w[cd[names.index('Green space')] <= radius_m].sum() / W)
                         if W > 0 else np.nan,
                         street_km_per_km2=float(A.data[both].sum() / 2 / 1000 / area) if area else np.nan))
    if not rows:
        say(f'  no matching city has a file in {PROCESSED}/')
        return None
    X = x.merge(pd.DataFrame(rows), on='place')
    keep = ['place', 'City', 'country', 'income'] + [c for c in ('PS', 'ST', 'PS_ST', 'Walk_PS') if c in X] + \
        ['green_within', 'street_km_per_km2', 'median_min', 'coverage', 'largest_cluster']
    X[keep].to_csv(extras_path('open_space_per_city.csv'), index=False)
    pairs = [('Walk_PS', 'green_within'), ('PS', 'green_within'), ('ST', 'street_km_per_km2'),
             ('Walk_PS', 'median_min'), ('ST', 'largest_cluster'), ('ST', 'coverage')]
    res = []
    for a, b in pairs:
        if a in X and b in X:
            e = X[[a, b]].replace([np.inf, -np.inf], np.nan).dropna()
            if len(e) >= 10:
                res.append(dict(share_column=a, osm_measure=b, cities=len(e), rho=float(spearmanr(e[a], e[b])[0])))
    R = pd.DataFrame(res)
    R.to_csv(extras_path('open_space.csv'), index=False)
    say(f'  {len(X)} main-sample cities matched by name. Spearman rho:')
    for _, r in R.iterrows():
        say(f'    {r.share_column:<8} vs {r.osm_measure:<20} {r.rho:+.2f} (n={r.cities})')
    return R


if __name__ == '__main__':
    describe_files()
    m = city_table()
    transport_emissions(m)
    open_space(m)
