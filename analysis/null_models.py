"""
null_models.py - is a city well arranged, or only well supplied? (Section II B, Appendix D)

The pipeline has computed two null models for every city (run_pipeline.py null). Both keep the number of amenities of
every need. The label null shuffles the needs among the amenity sites, and the relocation null moves every amenity to
a random intersection of the urban center. Here the real city is compared with the median of its random versions.

    python analysis/null_models.py
"""
import glob
import os

import numpy as np
import pandas as pd

from common import (
    CONTROLS, HEADLINE, INCOME_ORDER, INCOME_SHORT, INDICATORS, R, command_line, country_draws,
    drop_missing, interval, out_path, rank_partial, say
)
import minuteness as mn

def arrangement_by_income(m):
    """How much shorter the median walk (and how much larger the largest area) is than in the null models, by
    income group, and whether this advantage goes together with development."""
    say('', '## Real cities against the null models')
    path = os.path.join(R, 'null_vs_real.csv')
    if not os.path.exists(path):
        say(f'  ({path} not found; skipped)')
        return None
    nv = pd.read_csv(path)
    inds = [i for i in INDICATORS if i in m]
    keep = ['place', 'country', 'income', 'amen_per_10k', 'log_amenity_density'] + inds + CONTROLS
    d = nv.merge(m[m.main][keep], on='place')
    # positive: the real city is better than the median of its random versions
    d['advantage'] = np.where(d.measure == 'median_min', d.null_median - d.real, d.real - d.null_median)
    d['advantage_rel'] = np.where(d.measure == 'median_min', (d.null_median - d.real) / d.null_median, np.nan)
    rows = []
    for (null, meas), e in d.groupby(['null', 'measure']):
        for inc, f in [('all', e)] + [(i, e[e.income == i]) for i in INCOME_ORDER]:
            rows.append(dict(null=null, measure=meas, income=inc, cities=len(f),
                             median_advantage=f.advantage.median(), q25=f.advantage.quantile(0.25),
                             q75=f.advantage.quantile(0.75), median_relative=f.advantage_rel.median(),
                             share_real_better=float((f.advantage > 0).mean()),
                             median_share_of_nulls_worse=f.share_of_nulls_worse_than_real.median()))
    by_inc = pd.DataFrame(rows)
    by_inc.to_csv(out_path('arrangement_by_income.csv'), index=False)
    rows = []
    for (null, meas), e in d.groupby(['null', 'measure']):
        for ind in inds:
            f = drop_missing(e, ['country', ind, 'advantage', 'log_amenity_density'] + CONTROLS)
            x, y, g = f[ind].to_numpy(), f.advantage.to_numpy(), f.country.to_numpy()
            Z, Z2 = f[CONTROLS].to_numpy(), f[CONTROLS + ['log_amenity_density']].to_numpy()
            raw = rank_partial(x, y)
            boots = [rank_partial(x[i], y[i]) for i, _ in country_draws(g, 500)]
            lo, hi = interval(boots)
            rows.append(dict(null=null, measure=meas, indicator=ind, cities=len(f), rho=raw, rho_lo=lo, rho_hi=hi,
                             rho_partial=rank_partial(x, y, Z), rho_partial_amenity=rank_partial(x, y, Z2),
                             rho_within_country=rank_partial(x, y, Z, g)))
    cor = pd.DataFrame(rows)
    cor.to_csv(out_path('arrangement_and_development.csv'), index=False)
    for null in ('relocate', 'labels'):
        e = by_inc[(by_inc.null == null) & (by_inc.measure == 'median_min')]
        if e.empty:
            continue
        a = e[e.income == 'all'].iloc[0]
        say(f'{null} null: the median walk is shorter in the real city than in the null model in '
            f'{a.share_real_better:.0%} of {a.cities:,} cities; median advantage {a.median_advantage:+.2f} min '
            f'({a.median_relative:+.0%})')
        say('  by income: ' + ', '.join(f'{r.income} {r.median_advantage:+.2f} min ({r.share_real_better:.0%} better)'
                                       for _, r in e[e.income != 'all'].iterrows()))
        c = cor[(cor.null == null) & (cor.measure == 'median_min') & cor.indicator.isin(HEADLINE)]
        say('  advantage vs development: ' + '; '.join(
            f'{r.indicator} rho {r.rho:+.2f} [{r.rho_lo:+.2f}, {r.rho_hi:+.2f}], partial {r.rho_partial:+.2f}, '
            f'+amenity density {r.rho_partial_amenity:+.2f}, within country {r.rho_within_country:+.2f}'
            for _, r in c.iterrows()))
    return dict(by_income=by_inc, correlations=cor)


LABELS = {
    'relocate': 'random intersections', 'relocate_pop': 'random residents', 'local1000': 'random moves within 1 km'
}


def nulls_per_city(m):
    """One row per city with its measures in the relocation null (used by supply.py), and a table by income group.
    The null models of extras/more_null_models.py are added if they were run."""
    say('', '## Relocation of the amenities: how many cities are better than random?')
    real = m[m.main].set_index('place')
    meas = {'median_min': False, 'coverage': True, 'largest_cluster': True}
    kinds = {}
    for kind in LABELS:
        files = glob.glob(os.path.join(R, 'extras', 'nulls', kind, '*.csv')) or (
            glob.glob(os.path.join(mn.PER_CITY, f'null_{kind}', '*.csv')) if kind == 'relocate' else [])
        if files:
            kinds[kind] = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    nv = os.path.join(R, 'null_vs_real.csv')
    if 'relocate' not in kinds and os.path.exists(nv):
        t = pd.read_csv(nv)
        t = t[t.null == 'relocate'].pivot_table(index='place', columns='measure', values='null_median').reset_index()
        kinds['relocate'] = t.assign(iter=0)
    if not kinds:
        say('  no null models found (python pipeline/run_pipeline.py null)')
        return None
    rows, per = [], []
    for kind, t in kinds.items():
        med = t.groupby('place')[[c for c in meas if c in t]].median()
        med = med[med.index.isin(real.index)]
        for c, hb in meas.items():
            if c not in med:
                continue
            r = real.loc[med.index, c].astype(float)
            adv = (r - med[c]) if hb else (med[c] - r)
            ok = np.isfinite(adv)
            per.append(
                pd.DataFrame(
                    dict(place=med.index[ok], null=kind, measure=c, real=r[ok], null_median=med[c][ok],
                         advantage=adv[ok])))
            inc = real.loc[med.index[ok], 'income']
            for g in ['all'] + INCOME_ORDER:
                k = np.ones(ok.sum(), bool) if g == 'all' else (inc == g).to_numpy()
                if k.sum() == 0:
                    continue
                a = adv[ok][k]
                rows.append(dict(
                    null=kind, measure=c, group=g, cities=int(k.sum()), share_real_better=float((a > 0).mean()),
                    median_advantage=float(a.median()),
                    median_relative=float((a / med[c][ok][k]).median()) if c == 'median_min' else np.nan))
    S = pd.DataFrame(rows)
    S.to_csv(out_path('nulls_by_income.csv'), index=False)
    if per:
        pd.concat(per, ignore_index=True).to_csv(out_path('nulls_per_city.csv'), index=False)
    for kind in kinds:
        e = S[(S.null == kind) & (S.measure == 'median_min')]
        if e.empty:
            continue
        a = e[e.group == 'all'].iloc[0]
        say(f'  {LABELS[kind]}: the real city has a shorter median walk in {a.share_real_better:.0%} of {a.cities} '
            f'cities (median advantage {a.median_advantage:+.2f} min, {100 * a.median_relative:+.0f}%). By income: ' +
            ', '.join(f'{INCOME_SHORT[r.group]} {r.median_advantage:+.2f} min ({r.share_real_better:.0%})'
                      for _, r in e[e.group != 'all'].iterrows()))
    return S


if __name__ == '__main__':
    command_line('null_models', __doc__, [arrangement_by_income, nulls_per_city])
