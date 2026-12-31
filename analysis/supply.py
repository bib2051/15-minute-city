"""
supply.py - population density, the supply of amenities, and the median gap (Section II D, Appendix E, Fig. 8).

    density_supply              why the population density alone says little about access, the fit of E, and the
                                split of the cities by density and supply
    scaling_in_null_models      the same fit when the amenities are at random intersections
    supply_and_first_target     the supply at which half of the cities have half of their residents in one area

    python analysis/supply.py
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from common import (
    INCOME_ORDER, INCOME_SHORT, MINUTES, N_BOOT, SEED, command_line, country_draws, interval, out_path,
    pct, rank_partial, say
)
from null_models import nulls_per_city

# ---------------------------------------------------------------------------------------------------------------
# Density, supply and the median gap
# ---------------------------------------------------------------------------------------------------------------
def ols(y, X):
    """OLS with an intercept: coefficients (intercept first) and R^2."""
    Xc = np.column_stack([np.ones(len(y)), X])
    b = np.linalg.lstsq(Xc, y, rcond=None)[0]
    r = y - Xc @ b
    return b, float(1 - r.var() / y.var()) if y.var() > 0 else np.nan


def density_supply(m, n_boot=N_BOOT):
    """Dense cities are not closer to the 15-minute city, because they have fewer amenities per resident.

    1. correlation of the population density with the median walk: all cities, at the same supply, within countries
    2. the fit E = a + b ln(density) + c ln(supply of the scarcest need). Amenities at random points give b = c =
    -1/2,
       because the distance to the nearest of lambda points per km2 scales as lambda^(-1/2)
    3. four groups of cities, split at the median density and at the median supply"""
    say('', '## Population density, supply of amenities and the median gap')
    needs = [c for c in m if c.startswith('need:')]
    d = m[m.main].copy()
    if not needs or 'residents' not in d:
        say('  the city table has no counts of amenities (run analysis/sample.py first)')
        return None
    for c in ['pop_density_km2', 'median_min', 'amen_per_10k', 'residents', 'area_km2'] + needs:
        d[c] = pd.to_numeric(d[c], errors='coerce')
    d['E'] = np.log(d.median_min / MINUTES)
    d['scarce_n'] = d[needs].min(axis=1)
    d['scarcest_need'] = d[needs].idxmin(axis=1).str[len('need:'):]
    d['supply_10k'] = d.amen_per_10k
    d['scarce_10k'] = d.scarce_n / d.residents * 1e4
    d['lam_min_km2'] = d.scarce_n / d.area_km2
    d['ln_density'] = np.log(d.pop_density_km2)
    d['ln_supply'] = np.log(d.supply_10k.where(d.supply_10k > 0))
    d['ln_scarce'] = np.log(d.scarce_10k.where(d.scarce_10k > 0))
    d['ln_lam_min'] = np.log(d.lam_min_km2.where(d.lam_min_km2 > 0))
    d = d.replace([np.inf, -np.inf], np.nan)
    rows = []
    e = d.dropna(subset=['ln_density', 'median_min', 'ln_supply', 'country'])
    x, y, Z, g = e.ln_density.to_numpy(), e.median_min.to_numpy(), e[['ln_supply']].to_numpy(), e.country.to_numpy()
    specs = {'pooled': lambda i, gg: rank_partial(x[i], y[i]),
             'holding supply per resident fixed': lambda i, gg: rank_partial(x[i], y[i], Z[i]),
             'within countries': lambda i, gg: rank_partial(x[i], y[i], None, gg),
             'within countries, supply fixed': lambda i, gg: rank_partial(x[i], y[i], Z[i], gg)}
    boots = {s: [] for s in specs}
    for idx, grp in country_draws(g, n_boot):
        for s, f in specs.items():
            boots[s].append(f(idx, grp))
    for s, f in specs.items():
        lo, hi = interval(boots[s])
        rows.append(dict(sample='main sample', spec=s, cities=len(e), rho=f(np.arange(len(e)), g), lo=lo, hi=hi))
    for inc in INCOME_ORDER:
        f = e[e.income == inc]
        if len(f) >= 10:
            rows.append(dict(sample=inc, spec='pooled', cities=len(f),
                             rho=rank_partial(f.ln_density.to_numpy(), f.median_min.to_numpy())))
            rows.append(dict(sample=inc, spec='holding supply per resident fixed', cities=len(f),
                             rho=rank_partial(f.ln_density.to_numpy(), f.median_min.to_numpy(),
                                                 f[['ln_supply']].to_numpy())))
    rows.append(dict(sample='main sample', spec='density vs supply per resident', cities=len(e),
                     rho=rank_partial(e.ln_density.to_numpy(), e.ln_supply.to_numpy())))
    if 'HDI' in e:
        f = e.dropna(subset=['HDI'])
        rows.append(dict(sample='main sample', spec='density vs HDI', cities=len(f),
                         rho=rank_partial(f.ln_density.to_numpy(), f.HDI.to_numpy())))
    Cr = pd.DataFrame(rows)
    Cr.to_csv(out_path('density_correlations.csv'), index=False)
    say('  Spearman rho between population density and median minuteness [country-block 95% interval]:')
    for _, r in Cr[Cr['sample'] == 'main sample'].iterrows():
        ci = '' if not np.isfinite(r.get('lo', np.nan)) else f' [{r.lo:+.2f}, {r.hi:+.2f}]'
        say(f'    {r.spec:<34} {r.rho:+.2f}{ci} (n={r.cities})')
    say('    by income group (pooled / supply fixed): ' + '; '.join(
        f'{INCOME_SHORT[i]} {Cr[(Cr["sample"] == i) & (Cr.spec == "pooled")].rho.iloc[0]:+.2f} / '
        f'{Cr[(Cr["sample"] == i) & (Cr.spec != "pooled")].rho.iloc[0]:+.2f}'
        for i in INCOME_ORDER if (Cr['sample'] == i).any()))
    # the fit of E
    rows = []
    f = d.dropna(subset=['E', 'ln_density', 'ln_scarce', 'ln_lam_min', 'ln_supply', 'country'])
    gs = f.country.to_numpy()
    models = {'E ~ ln density + ln supply of the scarcest need': ['ln_density', 'ln_scarce'],
              'E ~ ln amenity density of the scarcest need': ['ln_lam_min'],
              'E ~ ln density + ln supply of all needs': ['ln_density', 'ln_supply']}
    for name, cols in models.items():
        b, r2 = ols(f.E.to_numpy(), f[cols].to_numpy())
        bs = np.array([ols(f.E.to_numpy()[i], f[cols].to_numpy()[i])[0] for i, _ in country_draws(gs, n_boot)])
        for j, c in enumerate(['intercept'] + cols):
            lo, hi = (np.percentile(bs[:, j], [2.5, 97.5]) if len(bs) >= 20 else (np.nan, np.nan))
            rows.append(dict(model=name, term=c, coef=b[j], lo=lo, hi=hi, r2=r2, cities=len(f),
                             uniform_points=-0.5 if c != 'intercept' else np.nan, income=np.nan))
        for inc in INCOME_ORDER:
            h = f[f.income == inc]
            if len(h) >= 20:
                bi, r2i = ols(h.E.to_numpy(), h[cols].to_numpy())
                for j, c in enumerate(['intercept'] + cols):
                    rows.append(dict(model=name, term=c, coef=bi[j], r2=r2i, cities=len(h), income=inc))
    F = pd.DataFrame(rows)
    F.to_csv(out_path('scaling_fit.csv'), index=False)
    say('  Fit of the median gap E = ln(median walk / 15 min) (amenities at random points: slopes -1/2):')
    for name in models:
        e2 = F[(F.model == name) & F.income.isna()]
        say(f'    {name}: ' + ', '.join(f'{r.term} {r.coef:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]'
                                         for _, r in e2.iterrows() if r.term != 'intercept') +
            f'; R2 {e2.r2.iloc[0]:.2f} ({int(e2.cities.iloc[0])} cities)')
    # the scarcest need, and the four groups of cities
    sc = pd.crosstab(d.income, d.scarcest_need, normalize='index').reindex(INCOME_ORDER)
    sc.to_csv(out_path('scarcest_need_by_income.csv'))
    say('  Scarcest need (fewest amenities in the urban center), share of cities: ' + ', '.join(
        f'{c} {v:.0%}' for c, v in d.scarcest_need.value_counts(normalize=True).items()))
    q = d.dropna(subset=['ln_density', 'ln_scarce']).copy()
    md, ms = q.ln_density.median(), q.ln_scarce.median()
    q['quadrant'] = np.select([(q.ln_density >= md) & (q.ln_scarce >= ms), (q.ln_density < md) & (q.ln_scarce >= ms),
                               (q.ln_density >= md) & (q.ln_scarce < ms)],
                              ['dense, well supplied', 'sparse, well supplied',
                               'dense, under-supplied'], 'sparse, under-supplied')
    Q = pd.crosstab(q.income, q.quadrant, normalize='index').reindex(INCOME_ORDER)
    Q.to_csv(out_path('quadrants_by_income.csv'))
    Qm = q.groupby('quadrant').agg(cities=('place', 'size'), E=('E', 'median'), median_min=('median_min', 'median'),
                                   coverage=('coverage', 'median'), largest=('largest_cluster', 'median'),
                                   density=('pop_density_km2', 'median'), supply_10k=('supply_10k', 'median'),
                                   scarce_10k=('scarce_10k', 'median'))
    Qm.to_csv(out_path('quadrants.csv'))
    say(f'  Four groups (split at the median density {np.exp(md):,.0f}/km2 and the median supply of the '
        f'scarcest need {np.exp(ms):.2f} per 10,000 residents):')
    for qn, r in Qm.iterrows():
        say(f'    {qn:<40} {int(r.cities):4d} cities, median E {r.E:+.2f}, coverage {r.coverage:.2f}, '
            f'P_inf {r.largest:.2f}')
    say('    share of each income group: ' + '; '.join(
        f'{INCOME_SHORT[i]}: ' + ', '.join(f'{c} {v:.0%}' for c, v in Q.loc[i].items())
        for i in INCOME_ORDER if i in Q.index and Q.loc[i].notna().any()))
    d[['place', 'country', 'income', 'E', 'median_min', 'pop_density_km2', 'supply_10k', 'scarce_10k', 'lam_min_km2',
       'scarcest_need', 'coverage', 'largest_cluster']].to_csv(out_path('density_supply_per_city.csv'), index=False)
    try:
        density_figure(q, F, out_path('density_supply.png'))
    except Exception as e2:
        say(f'  (figure skipped: {type(e2).__name__}: {e2})')
    return Cr, F, Q


def density_figure(q, F, path):
    """Quick look at the density, the supply and the gap (Fig. 8 of the paper is drawn by paper_figures.py)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    F = F[F.income.isna()]                                      # the fits to all cities
    fig, axs = plt.subplots(1, 2, figsize=(9, 4))
    ax = axs[0]
    sc = ax.scatter(q.pop_density_km2, q.scarce_10k, c=q.E, cmap='RdBu_r', norm=TwoSlopeNorm(0, -1.5, 1.5), s=5,
                    lw=0, rasterized=True)
    e = F[F.model == 'E ~ ln density + ln supply of the scarcest need'].set_index('term').coef
    xs = np.exp(np.linspace(np.log(q.pop_density_km2.min()), np.log(q.pop_density_km2.max()), 50))
    for E0, ls in ((0.0, '-'), (0.5, '--'), (1.0, ':')):
        ys = np.exp((E0 - e['intercept'] - e['ln_density'] * np.log(xs)) / e['ln_scarce'])
        ax.plot(xs, ys, color='k', lw=0.8, ls=ls, label=f'fit: E = {E0:g}')
    ax.axvline(q.pop_density_km2.median(), color='#999999', lw=0.5)
    ax.axhline(q.scarce_10k.median(), color='#999999', lw=0.5)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_ylim(q.scarce_10k.quantile(0.001) / 1.3, q.scarce_10k.max() * 1.3)
    ax.set_xlabel('Residents per km$^2$')
    ax.set_ylabel('Scarcest need: amenities per 10,000 residents')
    ax.legend(frameon=False, fontsize=7, loc='lower left')
    fig.colorbar(sc, ax=ax, label='Median gap $E$', shrink=0.8)
    ax = axs[1]
    ax.scatter(q.lam_min_km2, q.E, s=4, lw=0, c='#4d4d4d', alpha=0.5, rasterized=True)
    xs = np.exp(np.linspace(np.log(q.lam_min_km2[q.lam_min_km2 > 0].min()), np.log(q.lam_min_km2.max()), 50))
    e = F[F.model == 'E ~ ln amenity density of the scarcest need'].set_index('term').coef
    ax.plot(xs, e['intercept'] + e['ln_lam_min'] * np.log(xs), color='#b2182b', lw=1.2,
            label=f'fit, slope {e["ln_lam_min"]:.2f}')
    ax.plot(xs, e['intercept'] - 0.5 * (np.log(xs) - np.log(np.median(q.lam_min_km2))) + e['ln_lam_min'] *
            np.log(np.median(q.lam_min_km2)), color='#2166ac', lw=1, ls='--', label='slope $-1/2$')
    ax.axhline(0, color='#999999', lw=0.5)
    ax.set_xscale('log')
    ax.set_xlabel('Amenities of the scarcest need per km$^2$')
    ax.set_ylabel('Median gap $E$')
    ax.legend(frameon=False, fontsize=7)
    for a, t in zip(axs, 'ab'):
        a.text(-0.2, 1.04, t, transform=a.transAxes, fontweight='bold')
        for s in ('top', 'right'):
            a.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def fit_line(x, y, countries, n_boot=N_BOOT):
    """Straight line with 95% intervals from the bootstrap over countries."""
    b = np.polyfit(x, y, 1)
    r2 = 1 - np.var(y - np.polyval(b, x)) / np.var(y)
    bs = np.array([np.polyfit(x[i], y[i], 1) for i, _ in country_draws(countries, n_boot, SEED)])
    return dict(slope=b[0], slope_lo=np.percentile(bs[:, 0], 2.5), slope_hi=np.percentile(bs[:, 0], 97.5),
                intercept=b[1], intercept_lo=np.percentile(bs[:, 1], 2.5), intercept_hi=np.percentile(bs[:, 1], 97.5),
                r2=r2, cities=len(x))


def scaling_in_null_models(m, n_boot=N_BOOT):
    """E against ln(amenities of the scarcest need per km2): slope and intercept in the data and in the null
    models."""
    say('', '## The fit in the data and in the null models')
    dpath, npath = out_path('density_supply_per_city.csv'), out_path('nulls_per_city.csv')
    if not os.path.exists(dpath):
        density_supply(m)
    if not os.path.exists(npath):
        nulls_per_city(m)
    if not (os.path.exists(dpath) and os.path.exists(npath)):
        say(f'  {dpath} or {npath} is missing')
        return None
    d = pd.read_csv(dpath)
    n = pd.read_csv(npath)
    x0 = d[np.isfinite(d.lam_min_km2) & (d.lam_min_km2 > 0)][['place', 'country', 'lam_min_km2']]
    rows = []
    real = n[(n.measure == 'median_min')].drop_duplicates('place')[['place', 'real']]
    e = x0.merge(real, on='place')
    e = e[e.real > 0]
    rows.append(dict(model='data', **fit_line(
        np.log(e.lam_min_km2.to_numpy()), np.log(e.real.to_numpy() / MINUTES), e.country.to_numpy(), n_boot)))
    for kind in sorted(n.null.unique()):
        f = n[(n.null == kind) & (n.measure == 'median_min')][['place', 'null_median']]
        e = x0.merge(f, on='place')
        e = e[e.null_median > 0]
        if len(e) >= 20:
            rows.append(dict(model=f'null: {kind}', **fit_line(
                np.log(e.lam_min_km2.to_numpy()), np.log(e.null_median.to_numpy() / MINUTES), e.country.to_numpy(),
                n_boot)))
    T = pd.DataFrame(rows)
    T.to_csv(out_path('scaling_in_null_models.csv'), index=False)
    for _, r in T.iterrows():
        say(f'  {r.model:<22} slope {r.slope:+.3f} [{r.slope_lo:+.3f}, {r.slope_hi:+.3f}]  intercept '
            f'{r.intercept:+.2f} [{r.intercept_lo:+.2f}, {r.intercept_hi:+.2f}]  R2 {r.r2:.2f}  ({r.cities} cities)')
    # Seven needs with lambda points per km2 each: the median straight-line distance to the farthest need is
    # 0.867 lambda^(-1/2) km, and 15 minutes are 1.25 km. For one need the factor is 0.470.
    say(f'  Amenities at random points: slope -0.5, intercept {np.log(0.867 / 1.25):+.2f} (one need: '
        f'{np.log(0.470 / 1.25):+.2f})')
    f = out_path('scaling_fit.csv')
    if os.path.exists(f):
        s = pd.read_csv(f)
        s = s[s.income.isna() & (s.model == 'E ~ ln density + ln supply of the scarcest need')]
        if len(s):
            c = s.set_index('term')
            say(f'  Two-variable fit: E0 = {c.loc["intercept", "coef"]:.2f} [{c.loc["intercept", "lo"]:.2f}, '
                f'{c.loc["intercept", "hi"]:.2f}] with density in residents per km2 and the scarcest need in '
                f'amenities per 10,000 residents (b = {c.loc["ln_density", "coef"]:.2f}, '
                f'c = {c.loc["ln_scarce", "coef"]:.2f}).')
    return T


# ---------------------------------------------------------------------------------------------------------------
# The supply of the scarcest need and the first target
# ---------------------------------------------------------------------------------------------------------------
def logistic_fit(x, y):
    """Two-parameter logistic regression by Newton steps."""
    X, b = np.column_stack([np.ones(len(x)), x]), np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -35, 35)))
        step = np.linalg.lstsq(X.T @ (X * (p * (1 - p))[:, None]) + 1e-9 * np.eye(2), X.T @ (y - p), rcond=None)[0]
        b = b + np.clip(step, -5, 5)
        if np.abs(step).max() < 1e-9:
            break
    return b


def supply_and_first_target(m, n_boot=N_BOOT):
    """The supply of a city is the number of amenities per km2 of the need with the fewest amenities. Which supply
    goes with the first target, P_inf(15) >= 0.5? A logistic regression gives the supply at which half of the
    cities reach it."""
    say('', '## The supply of the scarcest need and the first target P_inf(15) >= 0.5')
    needs = [c for c in m if c.startswith('need:')]
    if len(needs) < 7 or 'area_km2' not in m:
        say('  the city table has no need:* columns')
        return
    d = m[m.main].copy()
    n = d[needs].apply(pd.to_numeric, errors='coerce')
    d['scarcest_need'] = n.idxmin(axis=1).str[5:]
    d['lam'] = n.min(axis=1) / pd.to_numeric(d.area_km2, errors='coerce')
    d['half'] = (d.largest_cluster >= 0.5).astype(int)
    f = out_path('islands_per_city.csv')                       # the relocation null of islands.py, if it was run
    if os.path.exists(f):
        e = pd.read_csv(f)
        e = e[e.model == 'relocate'].set_index('place')
        d['C15_relocated'], d['P15_relocated'] = d.place.map(e.C15), d.place.map(e.P15)
    keep = [
        'place', 'country', 'income', 'scarcest_need', 'lam', 'coverage', 'largest_cluster', 'median_min', 'tau_c_min'
    ] + [c for c in ('C15_relocated', 'P15_relocated') if c in d]
    d[keep].to_csv(out_path('supply_per_city.csv'), index=False)
    q = d[d.lam > 0].reset_index(drop=True)
    x, y = np.log(q.lam.to_numpy()), q.half.to_numpy()
    g = [i.to_numpy() for i in q.groupby('country').groups.values()]
    rng = np.random.default_rng(SEED)
    draws = [np.concatenate([g[k] for k in rng.integers(0, len(g), len(g))]) for _ in range(n_boot)]

    def at(share, i=slice(None)):                # supply at which this share of the cities reaches the target
        b = logistic_fit(x[i], y[i])
        return np.exp((np.log(share / (1 - share)) - b[0]) / b[1])
    B = np.percentile([[at(.5, i), at(.9, i)] for i in draws], [2.5, 97.5], axis=0)
    say(f'  {len(d)} cities, {len(d) - len(q)} of them without an amenity of some need inside the center (none of '
        f'these: {int(d.half[~(d.lam > 0)].sum())} reach one half)',
        f'  Half of the cities reach one half at {at(.5):.2f} amenities of the scarcest need per km2 [{B[0, 0]:.2f}, '
        f'{B[1, 0]:.2f}], nine tenths at {at(.9):.2f} [{B[0, 1]:.2f}, {B[1, 1]:.2f}]')
    r = rankdata(x)
    n1 = y.sum()
    say(f'  Probability that a city that reaches one half has a higher supply than a city that does not: '
        f'{(r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)):.3f}')
    for t in (0.5, 0.7, 1.0):
        a, b = d[d.lam >= t], d[~(d.lam >= t)]
        say(f'    at least {t:g} per km2: {len(a)} cities, {pct(a.half.mean())} reach one half; fewer: {len(b)} '
            f'cities, {pct(b.half.mean())}')
    a = d[(d.lam >= 1) & (d.osm_completeness < 0.5)]
    say(f'  Of the {len(a)} cities with at least 1 per km2 and a completeness below 0.5, {int(a.half.sum())} reach '
        f'one half')
    if 'P15_relocated' in q:                     # the same regression for the relocation null
        ok = q.P15_relocated.notna().to_numpy()
        b = logistic_fit(x[ok], (q.P15_relocated[ok] >= 0.5).to_numpy(float))
        say(f'  With the amenities at random intersections, half of the cities reach one half at '
            f'{np.exp(-b[0] / b[1]):.2f} per km2')
    a = d[(d.lam >= 1) & (d.half == 0)]
    say(f'  The {len(a)} cities with at least 1 per km2 that do not reach one half: {int((a.coverage > 0.5).sum())} '
        f'of them cover more than half of their residents: '
        + '; '.join(f'{r.place} (C {r.coverage:.2f}, P {r.largest_cluster:.2f})' for r in a.itertuples()))
    E = np.log(pd.to_numeric(q.median_min) / MINUTES).to_numpy()

    def zero(i=slice(None)):                     # supply at which the fitted median walk is 15 min
        s, c = np.polyfit(x[i], E[i], 1)
        return np.exp(-c / s)
    lo, hi = np.percentile([zero(i) for i in draws], [2.5, 97.5])
    say(f'  The fit E = a + b ln(supply) gives a median walk of 15 min at {zero():.2f} per km2 [{lo:.2f}, {hi:.2f}]; '
        f'{pct((~(d.lam >= zero())).mean())} of the cities have less')
    q['bin'] = pd.cut(q.lam, [0, .03, .06, .12, .25, .35, .5, .7, 1, 1.4, 2, np.inf])
    G = q.groupby('bin', observed=True)
    T = pd.DataFrame(
        dict(cities=G.size(), supply=G.lam.median(), C15=G.coverage.median(), P15=G.largest_cluster.median(),
             P15_q25=G.largest_cluster.quantile(.25), P15_q75=G.largest_cluster.quantile(.75),
             reach_half=G.half.mean()))
    if 'P15_relocated' in q:
        T['P15_relocated'] = G.P15_relocated.median()
    T.to_csv(out_path('supply_bins.csv'))
    for r in T.itertuples():
        say(f'    {str(r.Index):<14} {r.cities:>4} cities: C {r.C15:.2f}, P_inf {r.P15:.2f} (quartiles '
            f'{r.P15_q25:.2f}, {r.P15_q75:.2f}); {pct(r.reach_half)} reach one half'
            + (f'; relocated amenities P_inf {r.P15_relocated:.2f}' if 'P15_relocated' in T else ''))


if __name__ == '__main__':
    command_line('supply', __doc__, [density_supply, scaling_in_null_models, supply_and_first_target])
