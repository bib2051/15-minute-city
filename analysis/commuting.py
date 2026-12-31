"""
commuting.py - do the measures go together with how people travel? (Section II B, Appendix C, Table VII)

The shares of commuters who walk, cycle, take the bus or drive are from Prieto-Curiel and Ospina (2024). The table is
downloaded from their GitHub page into Results/analysis/commuting/.

    python analysis/commuting.py
"""
import os
import urllib.request

import numpy as np
import pandas as pd

from common import (
    CONTROLS, N_BOOT, R, add_gap_and_islands, bootstrap, command_line, out_path, partial_corr, say
)

MODAL_URL = 'https://raw.githubusercontent.com/rafaelprietocuriel/ModalShare/main/ModalShare.csv'
# country names of the commuting table -> names of the GHSL database
COUNTRY_NAMES = {
    'Mexico': 'México', 'Türkiye': 'Turkey', 'Hong Kong': 'China', 'Macao': 'China', 'Czech Republic': 'Czechia'
}


def modal_share_table():
    """The latest survey of every city."""
    f = out_path('ModalShare.csv', 'commuting')
    if not os.path.exists(f):
        with urllib.request.urlopen(MODAL_URL, timeout=120) as r:
            data = r.read()
        with open(f, 'wb') as h:
            h.write(data)
    d = pd.read_csv(f, low_memory=False)
    return d[d.LastObservation.astype(str).str.upper().isin(['YES', '1', 'TRUE'])].copy()


def commuting(m, n_boot=N_BOOT):
    """Commuting shares against the coverage and the islands, within countries. The island share is also compared
    at fixed coverage, because that is the part that the coverage does not contain."""
    say('', '## Commuting (car, walking, walking or cycling) against the coverage C(15) and the islands I(15)')
    try:
        d = modal_share_table()
    except Exception as e:
        say(f'  the modal-share table could not be downloaded ({type(e).__name__}: {e}); put it in '
            f'Results/analysis/commuting/')
        return
    cat = pd.read_csv(os.path.join(R, 'urban_centres.csv'), keep_default_na=False, na_values=[''])
    if not {'lon', 'lat', 'key'} <= set(cat.columns):
        say('  Results/urban_centres.csv has no lon/lat columns')
        return
    cat = cat[cat.key.isin(set(m.place[m.main]))].copy()
    cat['r_km'] = np.sqrt(pd.to_numeric(cat.area_km2, errors='coerce') / np.pi)
    d['c'] = d.Country.replace(COUNTRY_NAMES)
    # match every survey to the nearest urban center of the same country
    rows = []
    for r in d.itertuples():
        q = cat[cat.country == r.c]
        if not len(q) or not np.isfinite(r.longitude) or not np.isfinite(r.latitude):
            continue
        k = np.cos(np.radians(r.latitude))
        km = 111.2 * np.hypot((pd.to_numeric(q.lon) - r.longitude) * k, pd.to_numeric(q.lat) - r.latitude)
        # at most 5 km apart, or 1.5 times the radius of a circle with the area of the urban center
        ok = km <= np.maximum(5.0, 1.5 * q.r_km)
        if ok.any():
            i = km[ok].idxmin()
            rows.append(dict(place=q.key[i], CityID=r.CityID, City=r.City, km=float(km[i]), year=r.year,
                             survey_pop=r.population, Walking=r.Walking, Cycling=r.Cycling, Active=r.Active,
                             Bus=r.Bus, Car=r.Car, source=r.DataSource))
    z = pd.DataFrame(rows)
    if z.empty:
        say('  no matches')
        return
    z = z.sort_values('survey_pop', ascending=False).drop_duplicates('place')
    z = add_gap_and_islands(m[m.main]).merge(z, on='place')
    z['pop_ratio'] = pd.to_numeric(z.survey_pop, errors='coerce') / pd.to_numeric(z['pop'], errors='coerce')
    z.to_csv(out_path('commuting_per_city.csv'), index=False)
    say(f'  {len(z)} main-sample cities matched by position, in {z.country.nunique()} countries; survey years '
        f'{int(z.year.quantile(.1))}-{int(z.year.quantile(.9))} (10th-90th percentile).')
    ctrl = CONTROLS + (['GDP per capita'] if 'GDP per capita' in z else [])
    out = []
    samples = (('all', z), ('population ratio 0.33-3', z[z.pop_ratio.between(1 / 3, 3)]),
               ('without the United States', z[z.country != 'United States']),
               ('Europe', z[z.sdg_region == 'Europe']))
    for y in ('Car', 'Walking', 'Active'):
        for nm, q in samples:
            q = q[q[y].notna()]
            q = q[q.groupby('country')[y].transform('size') >= 3]
            if len(q) < 40 or q.country.nunique() < 5:
                continue
            for lab, a, c in (('C', 'coverage', ctrl), ('P_inf', 'largest_cluster', ctrl), ('E', 'E', ctrl),
                              ('I, C fixed', 'I', ctrl + ['coverage']),
                              ('P_inf, C fixed', 'largest_cluster', ctrl + ['coverage'])):
                v = partial_corr(q, a, y, c, within=True)
                lo, hi = bootstrap(lambda s: partial_corr(s, a, y, c, within=True), q, n_boot)
                out.append(dict(outcome=y, sample=nm, cities=len(q), countries=q.country.nunique(), measure=lab,
                                rho=v, lo=lo, hi=hi))
    T = pd.DataFrame(out)
    if T.empty:
        say('  too few cities for correlations within countries')
        return
    T.to_csv(out_path('commuting_within_countries.csv'), index=False)
    say('  Rank correlations within countries, holding size, density, completeness and GDP per capita fixed [95% '
        'over countries]:')
    for (y, nm), e in T.groupby(['outcome', 'sample'], sort=False):
        say(f'    {y:<8} {nm:<26} ({int(e.cities.iloc[0])} cities, {int(e.countries.iloc[0])} countries): ' +
            '; '.join(f'{r.measure} {r.rho:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]' for r in e.itertuples()))
    # leave out one country at a time and predict its cities: do the islands add anything to the coverage?
    say('  Prediction for a country that is left out, relative to its mean: share of variance explained')
    for y in ('Car', 'Walking', 'Active'):
        q = z[z[y].notna()].replace([np.inf, -np.inf], np.nan).dropna(subset=ctrl + ['coverage', 'I'])
        q = q[q.groupby('country')[y].transform('size') >= 5]
        if len(q) < 40 or q.country.nunique() < 5:
            continue
        cols = ctrl + ['coverage', 'I']
        X = q[cols + [y]].rank()
        X = X - X.groupby(q.country).transform('mean')
        res = {}
        for lab, use in (('controls', ctrl), ('+C', ctrl + ['coverage']), ('+C+I', ctrl + ['coverage', 'I'])):
            pred = pd.Series(0.0, index=X.index)
            for c in q.country.unique():
                te = q.country == c
                b = np.linalg.lstsq(X.loc[~te, use].to_numpy(), X.loc[~te, y].to_numpy(), rcond=None)[0]
                pred[te] = X.loc[te, use].to_numpy() @ b
            res[lab] = 1 - float(((X[y] - pred) ** 2).sum() / (X[y] ** 2).sum())
        say(f'    {y:<8} ({len(q)} cities, {q.country.nunique()} countries): '
            + ', '.join(f'{k} {v:+.3f}' for k, v in res.items()))


if __name__ == '__main__':
    command_line('commuting', __doc__, [commuting])
