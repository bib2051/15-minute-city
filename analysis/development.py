"""
development.py - do the measures follow human development? (Section II B, Appendix C, Tables III, V, VI, IX and XV)

    between_and_within_countries    correlations over all cities, at fixed controls and within countries
    income_groups                   the median city of every income group, with intervals
    within_countries                correlations within countries with and without the controls, for the five measures
    measures_and_targets            the five measures against HDI and GDP, the completeness cutoffs, and how many
                                    cities reach a target today
    average_over_needs              what changes when the farthest need is replaced by the average over the needs

Cities of one country are not independent, so all intervals are from a bootstrap that draws whole countries.

    python analysis/development.py
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata, spearmanr

from common import (
    CONTROLS, HEADLINE, INCOME_ORDER, INCOME_SHORT, INDICATORS, MAIN_COMPLETENESS, MINUTES, N_BOOT, NEEDS,
    R, SEED, command_line, country_draws, demean, drop_missing, group_codes, interval, out_path,
    rank_partial, say
)

TWO_MEASURES = ('median_min', 'largest_cluster')
FIVE_MEASURES = ('median_min', 'coverage', 'largest_cluster', 'tau_c_min', 't_target_min')
MIN_CITIES = 20             # a country with at least this many cities gets its own correlation


def share_between(v, groups):
    """Share of the rank variance of v that lies between groups (eta squared of the country means)."""
    r = rankdata(v)
    tot = ((r - r.mean()) ** 2).sum()
    return float(1 - (demean(r, group_codes(groups)) ** 2).sum() / tot) if tot > 0 else np.nan


def inside_large_countries(d0, inds, pooled):
    """The correlations inside every country with at least MIN_CITIES cities. In how many of them is the sign the
    same as over all cities?"""
    rows = []
    for ctry, e in d0.groupby('country'):
        if len(e) < MIN_CITIES:
            continue
        for ind in inds:
            for meas in TWO_MEASURES:
                f = drop_missing(e, [ind, meas])
                r, p = (spearmanr(f[ind], f[meas]) if len(f) >= MIN_CITIES and f[ind].nunique() >= 3
                        else (np.nan, np.nan))
                rows.append(dict(country=ctry, indicator=ind, measure=meas, cities=len(f),
                                 distinct_indicator_values=int(f[ind].nunique()), rho=float(r), p=float(p)))
    if not rows:
        say(f'No country has {MIN_CITIES} cities.')
        return
    per = pd.DataFrame(rows)
    per.to_csv(out_path('correlation_per_country.csv'), index=False)
    rows = []
    for (ind, meas), e in per.groupby(['indicator', 'measure'], sort=False):
        e = e[np.isfinite(e.rho)]
        sign = np.sign(pooled[(pooled.indicator == ind) & (pooled.measure == meas)].raw.iloc[0])
        same = int((np.sign(e.rho) == sign).sum())
        z = np.arctanh(e.rho.clip(-0.999, 0.999))
        w = e.cities - 3
        rows.append(dict(indicator=ind, measure=meas, countries=len(e), same_sign_as_pooled=same,
                         sign_test_p=binomtest(same, len(e), 0.5).pvalue if len(e) else np.nan,
                         same_sign_and_p05=int(((np.sign(e.rho) == sign) & (e.p < 0.05)).sum()),
                         opposite_sign_and_p05=int(((np.sign(e.rho) == -sign) & (e.p < 0.05)).sum()),
                         median_rho=float(e.rho.median()),
                         pooled_within_rho=float(np.tanh((w * z).sum() / w.sum())) if len(e) else np.nan))
    per_s = pd.DataFrame(rows)
    per_s.to_csv(out_path('correlation_per_country_summary.csv'), index=False)
    say(f'Inside each country with >= {MIN_CITIES} cities (sign as in the pooled data / significant with the '
        'same sign / significant with the opposite sign):')
    for _, r in per_s[per_s.indicator.isin(HEADLINE)].iterrows():
        say(f'  {r.indicator:<15} {r.measure:<16} {r.same_sign_as_pooled}/{r.countries} same sign '
            f'(sign test p={r.sign_test_p:.3f}), {r.same_sign_and_p05} significant, {r.opposite_sign_and_p05} '
            f'opposite; median rho {r.median_rho:+.2f}, pooled {r.pooled_within_rho:+.2f}')
    hd = per[(per.indicator == 'HDI') & (per.measure == 'median_min')].sort_values('rho')
    say('  HDI vs median minuteness by country: ' + ', '.join(
        f'{c} {r:+.2f} ({n})' for c, r, n in zip(hd.country, hd.rho, hd.cities)))


def between_and_within_countries(m, n_boot=N_BOOT):
    """All seven indicators against the median walk and the largest area."""
    say('', '## Between and within countries')
    d0 = m[m.main].copy()
    inds = [i for i in INDICATORS if i in d0]
    say(f'Main sample: {len(d0):,} cities in {d0.country.nunique()} countries; '
        f'{int((d0.country.value_counts() >= MIN_CITIES).sum())} countries have >= {MIN_CITIES} cities '
        f'({int(d0.country.value_counts()[lambda s: s >= MIN_CITIES].sum()):,} cities).')

    # how much of each variable varies between rather than within countries
    rows = []
    for v in list(TWO_MEASURES) + inds:
        e = drop_missing(d0, ['country', v])
        rows.append(dict(variable=v, cities=len(e), countries=e.country.nunique(),
                         share_between_countries=share_between(e[v].to_numpy(), e.country.to_numpy()),
                         countries_with_2plus_distinct_values=int((e.groupby('country')[v].nunique() > 1).sum())))
    var = pd.DataFrame(rows)
    var.to_csv(out_path('variance_between_countries.csv'), index=False)
    say('Share of the (rank) variation that lies between countries:')
    for _, r in var.iterrows():
        say(f'  {r.variable:<20} {r.share_between_countries:5.0%}   (countries where it varies between cities: '
            f'{r.countries_with_2plus_distinct_values})')

    # pooled, partial and within-country correlations with country-block bootstrap intervals
    rows = []
    for ind in inds:
        for meas in TWO_MEASURES:
            d = drop_missing(d0, ['country', ind, meas] + CONTROLS)
            x, y, Z, g = d[ind].to_numpy(), d[meas].to_numpy(), d[CONTROLS].to_numpy(), d.country.to_numpy()
            stats = {'raw': lambda i, gg: rank_partial(x[i], y[i]),
                     'partial': lambda i, gg: rank_partial(x[i], y[i], Z[i]),
                     'within_country': lambda i, gg: rank_partial(x[i], y[i], None, gg),
                     'within_country_partial': lambda i, gg: rank_partial(x[i], y[i], Z[i], gg)}
            allidx = np.arange(len(d))
            row = dict(indicator=ind, measure=meas, cities=len(d), countries=len(set(g)))
            boots = {k: [] for k in stats}
            for idx, grp in country_draws(g, n_boot):
                for k, f in stats.items():
                    boots[k].append(f(idx, grp))
            for k, f in stats.items():
                row[k] = f(allidx, g)
                row[k + '_lo'], row[k + '_hi'] = interval(boots[k])
            rows.append(row)
    pooled = pd.DataFrame(rows)
    pooled.to_csv(out_path('pooled_and_within_countries.csv'), index=False)
    say('Spearman rho [95% interval]; partial: size, density and completeness fixed; within: country fixed effects:')
    for _, r in pooled[pooled.indicator.isin(HEADLINE)].iterrows():
        say(f'  {r.indicator:<15} {r.measure:<16} raw {r.raw:+.2f} [{r.raw_lo:+.2f}, {r.raw_hi:+.2f}]  partial '
            f'{r.partial:+.2f} [{r.partial_lo:+.2f}, {r.partial_hi:+.2f}]  within {r.within_country:+.2f} '
            f'[{r.within_country_lo:+.2f}, {r.within_country_hi:+.2f}]  within+controls '
            f'{r.within_country_partial:+.2f} [{r.within_country_partial_lo:+.2f}, '
            f'{r.within_country_partial_hi:+.2f}]')

    rest = pooled[(pooled.measure == 'median_min') & ~pooled.indicator.isin(HEADLINE)]
    say('  Other indicators and the median walk: ' + ', '.join(
        f'{r.indicator} {r.raw:+.2f} [{r.raw_lo:+.2f}, {r.raw_hi:+.2f}]' for _, r in rest.iterrows()))
    if 'HDI' in d0:
        q = drop_missing(d0, ['HDI', 'median_min', 'log_amenity_density'] + CONTROLS)
        few, many = ['log_amenity_density'], ['log_amenity_density'] + CONTROLS
        say('  HDI and the median walk at the same density of amenities: '
            f'{rank_partial(q.HDI, q.median_min, q[few]):+.2f}, and with the three controls as well: '
            f'{rank_partial(q.HDI, q.median_min, q[many]):+.2f}')

    inside_large_countries(d0, inds, pooled)

    # between countries: one value per country
    rows = []
    agg = d0.groupby('country').agg(cities=('place', 'size'), **{c: (c, 'median') for c in inds + list(TWO_MEASURES)})
    for min_c in (1, 3, 5):
        e = agg[agg.cities >= min_c]
        for ind in inds:
            for meas in TWO_MEASURES:
                f = drop_missing(e, [ind, meas])
                r, p = spearmanr(f[ind], f[meas])
                rows.append(dict(min_cities=min_c, indicator=ind, measure=meas, countries=len(f), rho=r, p=p))
    cl = pd.DataFrame(rows)
    cl.to_csv(out_path('country_medians.csv'), index=False)
    say('Between countries (country medians, countries with >= 3 cities):')
    for _, r in cl[(cl.min_cities == 3) & cl.indicator.isin(HEADLINE)].iterrows():
        say(f'  {r.indicator:<15} {r.measure:<16} rho {r.rho:+.2f} (p={r.p:.1g}, {r.countries} countries)')


def income_groups(m, n_boot=2000):
    """Table III: the countries are drawn within each income group."""
    say('', '## Median city of every income group')
    cols = {'coverage': 100, 'largest_cluster': 100, 'median_min': 1, 't_target_min': 1, 'osm_completeness': 1}
    rows = []
    for inc in INCOME_ORDER:
        e = m[m.main & (m.income == inc)]
        if e.empty:
            continue
        vals = {c: e[c].to_numpy(float) * k for c, k in cols.items()}
        boots = {c: [] for c in cols}
        for idx, _ in country_draws(e.country.to_numpy(), n_boot):
            for c in cols:
                boots[c].append(np.nanmedian(vals[c][idx]))
        row = dict(income=inc, cities=len(e), countries=e.country.nunique())
        for c in cols:
            row[c] = float(np.nanmedian(vals[c]))
            row[c + '_lo'], row[c + '_hi'] = interval(boots[c])
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(out_path('income_groups.csv'), index=False)
    for _, r in t.iterrows():
        say(f'  {r.income:<13} {r.cities:>4} cities, {r.countries:>3} countries | within 15 min {r.coverage:4.0f}% '
            f'[{r.coverage_lo:.0f}, {r.coverage_hi:.0f}] | largest area {r.largest_cluster:4.0f}% '
            f'[{r.largest_cluster_lo:.0f}, {r.largest_cluster_hi:.0f}] | median {r.median_min:5.1f} min '
            f'[{r.median_min_lo:.1f}, {r.median_min_hi:.1f}] | t95 {r.t_target_min:5.1f} '
            f'[{r.t_target_min_lo:.1f}, {r.t_target_min_hi:.1f}]')
    return t


def within_countries(m, n_boot=N_BOOT):
    """HDI is a value of the province, so it is first counted in how many countries it differs between cities at
    all."""
    say('', '## Correlations within countries, with and without the controls')
    d0 = m[m.main]
    for ind in HEADLINE:
        if ind not in d0:
            continue
        e = d0[['country', ind]].dropna()
        cnt = e.groupby('country')[ind].agg(['size', 'nunique'])
        multi = cnt[cnt['size'] >= 2]
        vary = multi[multi['nunique'] >= 2]
        say(f'  {ind}: varies between cities in {len(vary)} of the {len(multi)} countries with two or more cities '
            f'({int(vary["size"].sum())} of {len(e)} cities); {int((multi["nunique"] == 1).sum())} countries have '
            f'one value for all their cities.')
    rows = []
    for ind in HEADLINE:
        for meas in FIVE_MEASURES:
            if ind not in d0 or meas not in d0:
                continue
            d = drop_missing(d0, ['country', ind, meas] + CONTROLS)
            x, y, Z, g = d[ind].to_numpy(), d[meas].to_numpy(), d[CONTROLS].to_numpy(), d.country.to_numpy()
            stats = {'pooled': lambda i, gg: rank_partial(x[i], y[i]),
                     'partial': lambda i, gg: rank_partial(x[i], y[i], Z[i]),
                     'within': lambda i, gg: rank_partial(x[i], y[i], None, gg),
                     'within_controls': lambda i, gg: rank_partial(x[i], y[i], Z[i], gg)}
            row = dict(indicator=ind, measure=meas, cities=len(d), countries=d.country.nunique())
            draws = {k: [] for k in stats}
            for idx, grp in country_draws(g, n_boot, SEED):
                for k, f in stats.items():
                    draws[k].append(f(idx, grp))
            for k, f in stats.items():
                row[k] = f(np.arange(len(d)), g)
                row[k + '_lo'], row[k + '_hi'] = interval(draws[k])
            rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv(out_path('within_countries.csv'), index=False)
    say('  measure x indicator: within countries without controls | with the controls (log residents, log density,'
        ' completeness); 95% country-block intervals')
    for _, r in T.iterrows():
        say(f'    {r.measure:<16} {r.indicator:<15} {r.within:+.2f} [{r.within_lo:+.2f}, {r.within_hi:+.2f}] | '
            f'{r.within_controls:+.2f} [{r.within_controls_lo:+.2f}, {r.within_controls_hi:+.2f}]   '
            f'(pooled {r.pooled:+.2f}, partial {r.partial:+.2f}; {r.cities} cities)')
    return T


def measures_and_targets(m, n_boot=N_BOOT):
    """Table V (measures against development), Table IX (completeness cutoffs), Table XV (targets by income group),
    and some numbers of the text.

    A city whose largest area never holds 95% of the residents has t95 = inf. It counts as the farthest city in
    medians and shares, and it is left out of the correlations of t95."""
    say('', '## The five measures and development; targets')
    d0 = m[m.main].copy()
    N = {}

    # the measures against development
    rows = []
    for ind in HEADLINE:
        for meas in FIVE_MEASURES:
            d = drop_missing(d0, ['country', ind, meas] + CONTROLS)
            x, y, Z, g = d[ind].to_numpy(), d[meas].to_numpy(), d[CONTROLS].to_numpy(), d.country.to_numpy()
            stats = {'raw': lambda i, gg: rank_partial(x[i], y[i]),
                     'partial': lambda i, gg: rank_partial(x[i], y[i], Z[i]),
                     'within': lambda i, gg: rank_partial(x[i], y[i], Z[i], gg)}
            row = dict(indicator=ind, measure=meas, cities=len(d), countries=len(set(g)))
            draws = {k: [] for k in stats}
            for idx, grp in country_draws(g, n_boot):
                for k, f in stats.items():
                    draws[k].append(f(idx, grp))
            for k, f in stats.items():
                row[k] = f(np.arange(len(d)), g)
                row[k + '_lo'], row[k + '_hi'] = interval(draws[k])
            rows.append(row)
            say(f'  {ind:<15} {meas:<16} raw {row["raw"]:+.2f} [{row["raw_lo"]:+.2f}, {row["raw_hi"]:+.2f}]  '
                f'partial {row["partial"]:+.2f}  within {row["within"]:+.2f} '
                f'[{row["within_lo"]:+.2f}, {row["within_hi"]:+.2f}]')
    pd.DataFrame(rows).to_csv(out_path('measures_and_development.csv'), index=False)
    rc = drop_missing(d0, list(FIVE_MEASURES)).corr(method='spearman')['median_min']
    N['rank_corr_with_median_gap'] = rc.round(3).to_dict()

    rows = []
    for thr in (0.0, MAIN_COMPLETENESS, 0.35, 0.5):
        d = m[m.in_scope & m.complete & (m.osm_completeness >= thr)]
        f = drop_missing(d, ['HDI', 'median_min'] + CONTROLS)
        a = drop_missing(d, ['share aged 65+', 'median_min'] + CONTROLS)
        rows.append(dict(min_completeness=thr, cities=len(d), cities_with_hdi=len(f),
                         rho_hdi=rank_partial(f.HDI, f.median_min),
                         rho_hdi_partial=rank_partial(f.HDI, f.median_min, f[CONTROLS].to_numpy()),
                         rho_aged65=rank_partial(a['share aged 65+'], a.median_min)))
    pd.DataFrame(rows).to_csv(out_path('completeness_cutoffs.csv'), index=False)

    # what cities reach today
    def block(x):
        t = x.t_target_min
        return dict(cities=len(x), median_largest_15=x.largest_cluster.median(),
                    share_largest_ge_050=(x.largest_cluster >= 0.5).mean(),
                    share_largest_ge_080=(x.largest_cluster >= 0.8).mean(),
                    share_largest_ge_090=(x.largest_cluster >= 0.9).mean(),
                    share_largest_ge_095=(x.largest_cluster >= 0.95).mean(),
                    median_tau_c=x.tau_c_min.median(), share_tau_c_le_15=(x.tau_c_min <= 15).mean(),
                    share_tau_c_le_20=(x.tau_c_min <= 20).mean(), median_t95=t.median(),
                    median_E95=float(np.log(t.median() / 15)),
                    **{f'share_t95_le_{k}': (t <= k).mean() for k in (15, 20, 30, 45, 60)},
                    never_reached=int(np.isinf(t).sum()))
    tab = pd.DataFrame([dict(income=g, **block(d0[d0.income == g])) for g in INCOME_ORDER]
                       + [dict(income='all', **block(d0))])
    tab.to_csv(out_path('targets_by_income.csv'), index=False)
    ok = d0[np.isfinite(d0.t_target_min) & np.isfinite(d0.q_target_min)]
    near = d0[(d0.tau_c_min - 15).abs() <= 1.0]
    w = d0.weight_total
    N.update(largest_15_quantiles=d0.largest_cluster.quantile([.1, .25, .5, .75, .9]).round(3).to_dict(),
             median_gap_t95_q95_min=float((ok.t_target_min - ok.q_target_min).median()),
             near_transition_cities=len(near),
             near_transition_median_largest=float(near.largest_cluster.median()),
             near_transition_median_coverage=float(near.coverage.median()),
             near_transition_median_largest_over_coverage=float((near.largest_cluster / near.coverage).median()),
             residents_at_15_minute_places=float((d0.coverage * w).sum() / w.sum()),
             residents_in_largest_area=float((d0.largest_cluster * w).sum() / w.sum()),
             median_fragmentation_by_income=d0.groupby('income').fragmentation.median().round(3).to_dict())
    with open(out_path('measures_and_targets.json'), 'w') as f:
        json.dump(N, f, indent=1, default=str)
    a = tab.set_index('income')
    say(f'  share of cities with half of their residents in the largest area at 15 min: '
        f'{a.loc["all", "share_largest_ge_050"]:.1%}; median E95 {a.loc["all", "median_E95"]:.2f}; '
        f'tau_c <= 15 min in {a.loc["all", "share_tau_c_le_15"]:.0%} of cities; '
        f'median t95 - q95 = {N["median_gap_t95_q95_min"]:.1f} min')
    return tab, N


def average_over_needs(m):
    """Table VI: the median walk with the maximum over the needs (the paper), with the average over the needs, and
    with any six of the seven. Also the need that is the farthest one for the residents who are not at a 15-minute
    place."""
    say('', '## Maximum over the needs against the average over the needs')
    main = m[m.main]
    f = os.path.join(R, 'city_metrics.csv')
    if os.path.exists(f):
        cm = pd.read_csv(f, usecols=lambda c: c in ('place', 'variant', 'median_min', 'coverage', 'largest_cluster'))
        cm = cm[cm.place.isin(set(main.place)) & cm.variant.isin(['main', 'agg=mean', 'agg=6of7'])]
        P = cm.pivot_table(index='place', columns='variant', values='median_min')
        if {'main', 'agg=mean'} <= set(P.columns):
            P = P.join(main.set_index('place')[['income', 'country']])
            P['diff_mean'] = P['agg=mean'] - P['main']
            if 'agg=6of7' in P:
                P['diff_6of7'] = P['agg=6of7'] - P['main']
            P.to_csv(out_path('averaging_per_city.csv'))
            rows = []
            for g, e in [('all', P)] + [(i, P[P.income == i]) for i in INCOME_ORDER]:
                e = e.replace([np.inf, -np.inf], np.nan).dropna(subset=['main', 'agg=mean'])
                if not len(e):
                    continue
                rows.append(dict(group=g, cities=len(e), median_max=e['main'].median(),
                                 median_mean=e['agg=mean'].median(), median_diff=e.diff_mean.median(),
                                 median_rel=(e.diff_mean / e['main']).median(),
                                 share_15min_max=float((e['main'] <= MINUTES).mean()),
                                 share_15min_mean=float((e['agg=mean'] <= MINUTES).mean()),
                                 median_6of7=e['agg=6of7'].median() if 'agg=6of7' in e else np.nan))
            A = pd.DataFrame(rows)
            A.to_csv(out_path('averaging_by_income.csv'), index=False)
            say('  Median minuteness, all needs (max) vs average over needs, and the share of cities with a median '
                'of at most 15 min under each:')
            for _, r in A.iterrows():
                say(f'    {INCOME_SHORT.get(r.group, r.group):<4} n={r.cities:4d}: {r.median_max:5.1f} vs '
                    f'{r.median_mean:5.1f} min (difference {r.median_diff:+.1f} min, {100 * r.median_rel:+.0f}%); '
                    f'15-minute medians {r.share_15min_max:.0%} vs {r.share_15min_mean:.0%}')
        else:
            say('  city_metrics.csv has no agg=mean rows')
    else:
        say(f'  ({f} not found: the per-city comparison of max and mean is skipped)')
    bcols = [c for c in m if c.startswith('binding:') and c[len('binding:'):] in NEEDS]
    if bcols:
        d = main.copy()
        W = pd.to_numeric(d.weight_total, errors='coerce') * (1 - pd.to_numeric(d.coverage, errors='coerce'))
        rows = []
        for g, e in [('all', d)] + [(i, d[d.income == i]) for i in INCOME_ORDER]:
            we = W[e.index].fillna(0)
            if we.sum() <= 0:
                continue
            rows.append(dict(group=g, cities=len(e), **{c[len('binding:'):]: float(
                (pd.to_numeric(e[c], errors='coerce').fillna(0) * we).sum() / we.sum()) for c in bcols}))
        Bn = pd.DataFrame(rows)
        Bn.to_csv(out_path('farthest_need_by_income.csv'), index=False)
        say('  Farthest need of the residents who are not at a 15-minute place (share of these residents):')
        for _, r in Bn.iterrows():
            top = sorted(((c[len('binding:'):], r[c[len('binding:'):]]) for c in bcols), key=lambda t: -t[1])[:3]
            say(f'    {INCOME_SHORT.get(r.group, r.group):<4} ' + ', '.join(f'{n} {v:.0%}' for n, v in top))
    return True


if __name__ == '__main__':
    command_line('development', __doc__, [between_and_within_countries, income_groups, within_countries,
                                          measures_and_targets, average_over_needs])
