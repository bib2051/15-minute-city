"""
islands.py - islands of 15-minute places (Section II B, Appendix F, and Fig. 9 of the paper).

    residents_on_islands        how many residents live on islands, over all residents and in the median city
    extra_walk                  how much longer the walk must be to connect a share of the residents than to cover it
    islands_at_similar_coverage the islands of rich and poor cities with a similar coverage
    islands_in_null_models      islands when the amenities are moved, with every city read at the same coverage
    islands_and_development     why more developed cities are more fragmented at the same coverage
    centers                     are the amenities of a city concentrated in one center?

    python analysis/islands.py null-models --workers 10     # 8 minutes for all cities on our server
    python analysis/islands.py centers --workers 10         # 3 minutes
    python analysis/islands.py                              # everything else, and all numbers in the text
"""
import numpy as np
import pandas as pd
from scipy.ndimage import label
from scipy.spatial import cKDTree

from common import (
    CONTROLS, INCOME_ORDER, INCOME_SHORT, MINUTES, add_gap_and_islands, amenities_of, bootstrap,
    bootstrap_many, city_job, city_seed, collect, command_line, distance_from, load_city, load_curve,
    main_cities, median, minutes_per_meter, out_path, partial_corr, pct, quantile, run_cities, say
)
from fast_routines import routines, Sweep
from simulated_city import island_curves
import minuteness as mn

COVERAGES = tuple(float(x) for x in np.round(np.arange(0.1, 0.91, 0.1), 2))      # every city is read at these
TAUS = np.arange(0, 120.01, 0.25)                                                  # walking times (min)


# ---------------------------------------------------------------------------------------------------------------
# Shares of residents
# ---------------------------------------------------------------------------------------------------------------
def residents_on_islands(m):
    """Coverage, largest area and islands at 15 minutes. 'pooled' counts all residents together, so large cities weigh
    more; 'median' is the median city."""
    say('', '## Residents at 15-minute places, in the largest area and on islands')
    rows = []
    for g in ['all'] + INCOME_ORDER:
        d = m[m.main] if g == 'all' else m[m.main & (m.income == g)]
        d = d[np.isfinite(d.coverage) & np.isfinite(d.largest_cluster)]
        w = d.weight_total.to_numpy(float)
        C, P = d.coverage.to_numpy(float), d.largest_cluster.to_numpy(float)
        I = np.clip(C - P, 0, None)                  # C >= P up to rounding
        rows.append(dict(group=g, cities=len(d), residents=float(w.sum()),
                         pooled_C=float((C * w).sum() / w.sum()), pooled_P=float((P * w).sum() / w.sum()),
                         pooled_I=float((I * w).sum() / w.sum()),
                         pooled_I_over_C=float((I * w).sum() / (C * w).sum()) if (C * w).sum() > 0 else np.nan,
                         median_C=float(np.median(C)), median_P=float(np.median(P)), median_I=float(np.median(I)),
                         median_I_over_C=float(np.nanmedian(np.where(C > 0, I / np.where(C > 0, C, 1), np.nan)))))
    T = pd.DataFrame(rows)
    T.to_csv(out_path('residents_on_islands.csv'), index=False)
    for _, r in T.iterrows():
        say(f'  {("all" if r.group == "all" else INCOME_SHORT[r.group]):<4} residents (pooled): covered '
            f'{pct(r.pooled_C, 1)}, largest area {pct(r.pooled_P, 1)}, islands {pct(r.pooled_I, 1)} = '
            f'{pct(r.pooled_I_over_C, 1)} of the covered | median city: islands {pct(r.median_I, 1)} of residents, '
            f'{pct(r.median_I_over_C, 1)} of the covered ({r.cities} cities)')
    return T


SHARES = tuple(float(a) for a in np.round(np.arange(0.10, 0.951, 0.05), 2))


def extra_walk(m, alphas=SHARES):
    """t_alpha - q_alpha: t_alpha is the first walking time at which a share alpha of the residents lives in one
    area, and q_alpha the first one at which the same share is covered. Both are read from the stored curve (steps
    of 0.25 min)."""
    say('', '## Extra walk to connect a share of the residents, compared with covering it')
    d = m[m.main]
    rows = []
    for _, r in d.iterrows():
        c = load_curve(r.place)
        if c is None or 'coverage' not in c:
            continue
        tau, P, C = (c[k].to_numpy(float) for k in ('tau_min', 'P_inf', 'coverage'))
        for a in alphas:
            hp, hc = np.flatnonzero(P >= a - 1e-12), np.flatnonzero(C >= a - 1e-12)
            t = float(tau[hp[0]]) if hp.size else np.inf
            q = float(tau[hc[0]]) if hc.size else np.inf
            rows.append(dict(place=r.place, country=r.country, income=r.income, alpha=a, t=t, q=q,
                             gap=(t - q) if np.isfinite(q) else np.nan))
    if not rows:
        say('  no curves found in Results/curves')
        return None
    G = pd.DataFrame(rows)
    G.to_csv(out_path('extra_walk_per_city.csv'), index=False)
    out = []
    for g in ['all'] + INCOME_ORDER:
        e = G if g == 'all' else G[G.income == g]
        for a, f in e.groupby('alpha'):
            v = f.gap.dropna()
            out.append(dict(group=g, alpha=a, cities=len(v), median_gap=median(v), q25_gap=quantile(v, .25),
                            q75_gap=quantile(v, .75), share_ge_1min=float((v >= 1).mean()) if len(v) else np.nan,
                            share_ge_5min=float((v >= 5).mean()) if len(v) else np.nan,
                            share_ge_10min=float((v >= 10).mean()) if len(v) else np.nan,
                            never=int(np.isinf(v).sum()), median_t=median(f.t), median_q=median(f.q)))
    S = pd.DataFrame(out)
    S.to_csv(out_path('extra_walk.csv'), index=False)
    say(f'  {G.place.nunique()} main-sample cities with a curve. Median extra walk (min) and share of cities with '
        f'at least 1 / 5 min:')
    show = (0.10, 0.25, 0.50, 0.70, 0.80, 0.90, 0.95)
    for g in ['all'] + INCOME_ORDER:
        e = S[(S.group == g) & S.alpha.round(2).isin(show)]
        say(f'    {("all" if g == "all" else INCOME_SHORT[g]):<4}' + '  '.join(
            f'a={r.alpha:.2f}: {r.median_gap:.2f} ({pct(r.share_ge_1min)}/{pct(r.share_ge_5min)})'
            for _, r in e.iterrows()))
    a = S[S.group == 'all']
    k = a.median_gap.replace(np.inf, np.nan).idxmax()
    say(f'  The median extra walk is largest at alpha = {a.loc[k, "alpha"]:.2f} ({a.loc[k, "median_gap"]:.2f} min).')
    ex = d[np.isfinite(d.t_target_min) & np.isfinite(d.q_target_min)]
    say(f'  Check at alpha = 0.95: t95 - q95 of the city table, median '
        f'{(ex.t_target_min - ex.q_target_min).median():.2f}'
        f' min; from the curves {S[(S.group == "all") & (S.alpha.round(2) == 0.95)].median_gap.iloc[0]:.2f} min.')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4.2, 3.0))
        cols = {
            'High income': '#2166ac', 'Upper Middle': '#67a9cf', 'Lower Middle': '#ef8a62', 'Low income': '#b2182b'
        }
        a = S[S.group == 'all'].sort_values('alpha')
        ax.fill_between(a.alpha, a.q25_gap.replace(np.inf, np.nan), a.q75_gap.replace(np.inf, np.nan), color='0.85',
                        lw=0, label='all cities, IQR')
        ax.plot(a.alpha, a.median_gap.replace(np.inf, np.nan), color='k', lw=1.4, label='all cities, median')
        for g in INCOME_ORDER:
            e = S[S.group == g].sort_values('alpha')
            ax.plot(e.alpha, e.median_gap.replace(np.inf, np.nan), color=cols[g], lw=1.0, label=g)
        ax.set_xlabel(r'Share of residents $\alpha$')
        ax.set_ylabel(r'$t_\alpha - q_\alpha$ (min)')
        ax.legend(fontsize=6, frameon=False)
        fig.tight_layout()
        fig.savefig(out_path('extra_walk.png'), dpi=200)
        plt.close(fig)
    except Exception as e:
        say(f'  (figure skipped: {type(e).__name__}: {e})')
    return S


def islands_at_similar_coverage(m):
    """Are richer cities more fragmented than poorer cities with a similar coverage? The last lines compare the
    critical time with the median walk."""
    say('', '## Islands in cities with a similar coverage')
    d = add_gap_and_islands(m[m.main])
    d['on_islands'] = (d.I / d.coverage).where(d.coverage > 0)

    def by_income(e):
        return ', '.join(
            f'{INCOME_SHORT[g]} {pct(e.on_islands[e.income == g].median())} ({int((e.income == g).sum())} cities)'
            for g in INCOME_ORDER if (e.income == g).any())
    q = d[d.coverage.between(0.3, 0.5)]
    say('  Covered residents on islands in the median city, for a coverage of 30 to 50%: ' + by_income(q))
    for lo, hi in ((0.2, 0.35), (0.35, 0.5), (0.5, 0.7), (0.7, np.inf)):
        say(f'    completeness from {lo:g} to {hi:g}: ' +
            by_income(q[(q.osm_completeness >= lo) & (q.osm_completeness < hi)]))
    if 'HDI' in d:
        for text, ctrl, within in (
                ('coverage', ['coverage'], False),
                ('coverage and the three controls', ['coverage'] + CONTROLS, False),
                ('coverage and the three controls, within countries', ['coverage'] + CONTROLS, True)):
            v = partial_corr(d, 'I', 'HDI', ctrl, within)
            lo, hi = bootstrap(lambda z: partial_corr(z, 'I', 'HDI', ctrl, within), d)
            say(f'  Rank correlation of the island share with HDI, fixed: {text}: {v:+.2f} [{lo:+.2f}, {hi:+.2f}]')
    ratio = (d.tau_c_min / d.median_min).replace([np.inf, -np.inf], np.nan)
    say(f'  Critical time divided by the median walk: median {ratio.median():.2f}, quartiles '
        f'{ratio.quantile(.25):.2f} and {ratio.quantile(.75):.2f}; '
        + ', '.join(f'{INCOME_SHORT[g]} {ratio[d.income == g].median():.2f}' for g in INCOME_ORDER))


# ---------------------------------------------------------------------------------------------------------------
# Islands in the null models
# ---------------------------------------------------------------------------------------------------------------
def first_maximum(tau, chi):
    """Earliest walking time at which chi is largest. Values that differ only by rounding count as equal."""
    chi = np.asarray(chi, float)
    return float(np.asarray(tau)[int(np.argmax(chi >= chi.max() *
                                               (1 - 1e-9)))]) if chi.size and chi.max() > 0 else np.nan


@city_job
def islands_city(job):
    """The real city, each need alone, and the null models. Every row holds the measures at 15 minutes and the
    islands at the coverage of the real city (F_same) and at the coverages 0.1, ..., 0.9 (F_10, ..., F_90)."""
    city, cfg, names, cd, w, active = load_city(job['place'])
    A, k, sw = city.A, minutes_per_meter(cfg), Sweep(city.A, w)
    N = int(active.sum())
    n_iter = job['n_iter'] if N <= 200_000 else max(3, job['n_iter'] // 3)      # fewer draws in very large cities
    if routines() is None:
        n_iter = min(n_iter, 3)
    grid = TAUS if routines() is not None or N <= 20_000 else np.arange(0, 120.1, 1.0)
    i15 = int(np.searchsorted(grid, MINUTES))
    real = np.where(active, cd.max(axis=0) * k, np.inf)
    C0 = float(w[real <= MINUTES].sum() / w.sum())

    def row(model, it, m_min):
        P, C, X, F = sw(m_min, grid, (C0,) + COVERAGES)
        return dict(place=city.place, model=model, iter=it, C15=C[i15], P15=P[i15], tau_c=first_maximum(grid, X),
                    F_same=F[0], **{f'F_{round(100 * c)}': x for c, x in zip(COVERAGES, F[1:])})
    rows = [row('real', 0, real)]
    for i, nm in enumerate(names):
        rows.append(row(f'need:{nm}', 0, np.where(active, cd[i] * k, np.inf)))
    f_idx, lab, first, inside = amenities_of(city, active, cfg['basket'])
    act = np.flatnonzero(active)
    lab_in, lab_out, out_idx = lab[inside], lab[~inside], f_idx[~inside]
    keep_out = [np.concatenate([mn._entry_nodes(city, f) for f in out_idx[lab_out == c]] or [np.zeros(0, int)])
                for c in range(len(names))]
    # relocate      every amenity moves to a random intersection of the urban center
    # relocate_pop  every amenity moves to the intersection of a random resident
    # labels        the needs are shuffled among the existing amenity sites
    # The number of amenities of every need stays the same in all three, and amenities in the buffer stay in place.
    p = w[act] / w[act].sum()
    for kind in ('relocate', 'relocate_pop', 'labels'):
        rng = np.random.default_rng([city_seed(city.place), {'relocate': 1, 'relocate_pop': 2, 'labels': 3}[kind]])
        for it in range(1, n_iter + 1):
            if kind == 'labels':
                perm = rng.permutation(lab)
                src = [np.concatenate([mn._entry_nodes(city, f) for f in f_idx[perm == c]] or [np.zeros(0, int)])
                       for c in range(len(names))]
            else:
                moved = rng.choice(act, size=int(inside.sum()), p=p if kind == 'relocate_pop' else None)
                src = [np.r_[moved[lab_in == c], keep_out[c]] for c in range(len(names))]
            rows.append(row(kind, it, np.where(
                active, np.max([distance_from(A, s) for s in src], axis=0) * k, np.inf)))
    return pd.DataFrame(rows)


def islands_in_null_models(m, workers=4, places=None, n_iter=10):
    """islands_city() for all cities of the main sample."""
    places = places or main_cities(m)
    run_cities('islands', islands_city, places, workers, m, extra=dict(n_iter=n_iter))
    islands_summary(m)


def islands_summary(m, n_boot=300):
    """The median over the draws in every city, then the results by income group."""
    T = collect('islands')
    if T.empty:
        return
    say('', '## Islands at the same coverage: real cities, null models and single needs')
    info = m.set_index('place')[['income', 'country', 'weight_total', 'area_km2'] if 'area_km2' in
                                m else ['income', 'country', 'weight_total']]
    med = T.groupby(['place', 'model'],
                    as_index=False)[[c for c in T.columns if c not in ('place', 'model', 'iter')]].median()
    med = med.join(info, on='place')
    real = med[med.model == 'real'].set_index('place')
    med['C_real'] = med.place.map(real.C15)
    med['I_same'] = med.F_same * med.C_real                       # islands when the coverage equals the real one
    med.to_csv(out_path('islands_per_city.csv'), index=False)
    F0 = med[med.model == 'real'].set_index('place').F_same
    rows = []
    label = {
        'real': 'real city', 'relocate': 'amenities at random intersections',
        'relocate_pop': 'amenities where residents are', 'labels': 'needs shuffled among the sites',
        'need': 'one need alone (mean over the seven)'
    }
    e = med.assign(kind=med.model.str.split(':').str[0])
    e = e.groupby(['place', 'kind', 'income', 'country'], as_index=False,
                  dropna=False)[['C15', 'P15', 'tau_c', 'I_same', 'F_same', 'C_real', 'weight_total'] +
                                [f'F_{round(100 * c)}' for c in COVERAGES]].mean()
    for grp in ['all'] + INCOME_ORDER:
        for k in ('real', 'relocate', 'relocate_pop', 'labels', 'need'):
            q = e[(e.kind == k) & ((e.income == grp) if grp != 'all' else True)]
            q = q[np.isfinite(q.I_same) & (q.C_real > 0)]
            if len(q) < 5:
                continue
            f0 = q.place.map(F0)
            d = q.assign(more=(q.F_same > f0 + 1e-9).astype(float) + 0.5 * ((q.F_same - f0).abs() <= 1e-9))
            lo, hi = bootstrap(lambda s: s.more.mean(), d, n_boot) if k != 'real' else (np.nan, np.nan)
            rows.append(dict(
                group=grp, model=k, cities=len(q), C15=q.C15.median(), P15=q.P15.median(), tau_c=q.tau_c.median(),
                islands_of_covered_median=q.F_same.median(),
                islands_of_covered_pooled=(q.I_same * q.weight_total).sum() / (q.C_real * q.weight_total).sum(),
                share_more_islands_than_real=d.more.mean() if k != 'real' else np.nan, lo=lo, hi=hi))
    S = pd.DataFrame(rows)
    S.to_csv(out_path('islands_summary.csv'), index=False)
    say('  At the coverage of the real city: share of the covered residents who live on islands (median city | '
        'pooled residents),',
        '  share of cities in which the model has more islands than the real city [95% over countries], and C(15), '
        'P_inf(15), tau_c of the model')
    for grp in ['all'] + INCOME_ORDER:
        for r in S[S.group == grp].itertuples():
            say(f'    {INCOME_SHORT.get(grp, grp):<3} {label[r.model]:<38} {pct(r.islands_of_covered_median)} | '
                f'{pct(r.islands_of_covered_pooled)}'
                + ('' if r.model == 'real' else
                   f'; more than real in {pct(r.share_more_islands_than_real)} [{pct(r.lo)}, {pct(r.hi)}]') +
                f'; C {r.C15:.2f}, P {r.P15:.2f}, tau_c {r.tau_c:.1f} ({r.cities})')
    lower = med[med.model == 'relocate'].set_index('place').C15 < real.C15 - 1e-12
    inc = real.income.reindex(lower.index)
    say('  Moving the amenities to random intersections lowers C(15) in ' + ', '.join(
        f'{pct(lower[inc == g].mean())} of the {INCOME_SHORT[g]} cities' for g in INCOME_ORDER if (inc == g).any()))
    # islands as a function of the coverage
    curve = []
    for (k, inc), q in e.groupby(['kind', 'income']):
        for c in COVERAGES:
            v = q[f'F_{round(100 * c)}']
            v = v[np.isfinite(v)]
            if len(v) >= 10:
                curve.append(dict(model=k, income=inc, C=c, F_mean=v.mean(), F_median=v.median(), q25=v.quantile(.25),
                                  q75=v.quantile(.75), cities=len(v)))
    Q = pd.DataFrame(curve)
    Q.to_csv(out_path('islands_by_coverage.csv'), index=False)
    say('  Mean share of the covered residents on islands when every city is read at the same coverage:')
    for inc in INCOME_ORDER:
        for k in ('real', 'relocate', 'need'):
            q = Q[(Q.model == k) & (Q.income == inc)]
            if len(q):
                say(f'    {INCOME_SHORT[inc]:<3} {label[k]:<38} '
                    + '  '.join(f'C={r.C:.1f}: {r.F_mean:.2f}' for r in q.itertuples()))
    islands_figure(Q)
    islands_and_development(e, m)


def islands_and_development(e, m):
    """Rank correlation of the island share with HDI at fixed coverage, in the data and in the null models. The
    label null keeps the sites of the amenities and the relocation null does not, so the comparison of the two
    shows whether the location of the amenities makes developed cities more fragmented. e: table of
    islands_summary()."""
    if 'HDI' not in m:
        return
    models = ['real', 'labels', 'relocate']
    piv = {v: e[e.kind.isin(models)].pivot(index='place', columns='kind', values=v) for v in ('I_same', 'C15')}
    d = add_gap_and_islands(m[m.main]).set_index('place') \
        .drop(columns=[c for c in models if c in m], errors='ignore').join(piv['I_same'])
    d.loc[d.coverage <= 0, models] = 0.0               # nobody is covered, so there are no islands in any model
    d = d.join(piv['C15'].add_prefix('C_'))
    d['log_area'] = np.log(pd.to_numeric(d.area_km2, errors='coerce')) if 'area_km2' in d else 0.0
    rows = []
    for ind in ('HDI', 'GDP per capita'):
        if ind not in d:
            continue
        for meas, lab, ctrl in (('coverage C(15)', 'nothing', []),
                                ('coverage C(15)', 'the three controls', CONTROLS),
                                ('island share', 'coverage', ['coverage']),
                                ('island share', 'coverage and area', ['coverage', 'log_area']),
                                ('island share', 'coverage and the three controls', ['coverage'] + CONTROLS)):
            cols = ['C_' + k for k in models] if meas.startswith('coverage') else models
            q = d[cols + ctrl + [ind, 'country']].replace([np.inf, -np.inf], np.nan).dropna()

            def f(z):
                v = [partial_corr(z, k, ind, ctrl) for k in cols]
                return v + [v[0] - v[1], v[0] - v[2]]
            v, (lo, hi) = f(q), bootstrap_many(f, q)
            rows += [dict(measure=meas, indicator=ind, fixed=lab, model=k, cities=len(q), rho=x, lo=a, hi=b)
                     for k, x, a, b in zip(models + ['real - labels', 'real - relocate'], v, lo, hi)]
    H = pd.DataFrame(rows)
    H.to_csv(out_path('islands_and_development.csv'), index=False)
    say('  Rank correlation of coverage and island share with development: real city; needs shuffled among the '
        'sites; amenities moved (null models)')
    for (ind, ms, fx), z in H.groupby(['indicator', 'measure', 'fixed'], sort=False):
        say(f'    {ind} ~ {ms}, fixed: {fx} ({int(z.cities.iloc[0])} cities): ' +
            '; '.join(f'{r.model} {r.rho:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]' for r in z.itertuples()))
    if 'area_km2' in d:
        q = d[models + ['coverage', 'log_area', 'country']].replace([np.inf, -np.inf], np.nan).dropna()

        def g(z):
            return [partial_corr(z, k, 'log_area', ['coverage']) for k in models]
        v, (lo, hi) = g(q), bootstrap_many(g, q)
        say('    city area, fixed: coverage: '
            + '; '.join(f'{k} {x:+.2f} [{a:+.2f}, {b:+.2f}]' for k, x, a, b in zip(models, v, lo, hi)))


def islands_figure(Q):
    """Share of the covered residents on islands against the coverage, by income group."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        col = {'High income': '#0072B2', 'Upper Middle': '#56B4E9', 'Lower Middle': '#E69F00',
               'Low income': '#D55E00'}
        fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
        for ax, k, ti in zip(axs, ('real', 'relocate'), ('(a) Real cities', '(b) Amenities at random intersections')):
            for inc, c in col.items():
                q = Q[(Q.model == k) & (Q.income == inc)]
                if len(q):
                    ax.plot(q.C, q.F_mean, '-o', ms=3, color=c,
                            label=inc.replace(' income', '').replace(' Middle', '-middle'))
            for (n, F), ls in zip(island_curves().items(), (':', '--', '-')):
                ax.plot(
                    np.arange(1, 20) * 0.05, F, ls=ls, color='0.6', lw=1,
                    label=f'no structure, {n} amenities per need')
            ax.set_title(ti, fontsize=9)
            ax.set_xlabel('Coverage $C$')
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
        axs[0].set_ylabel('Covered residents on islands')
        axs[1].legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(out_path('islands_by_coverage.pdf'))
        fig.savefig(out_path('islands_by_coverage.png'), dpi=200)
        plt.close(fig)
    except Exception as e:
        say(f'  (figure skipped: {type(e).__name__}: {e})')


# ---------------------------------------------------------------------------------------------------------------
# Are the amenities of a city concentrated in one center?
# ---------------------------------------------------------------------------------------------------------------
def find_centers(a, r, wr, need, size=1000.0):
    """a: points of the amenities, need: the need of every amenity, r and wr: points and numbers of residents.

    The city is divided into cells of 1 km, and the densest cells that together hold half of the amenities are
    kept. Cells that touch each other form a center.
    centers   number of centers
    half      share of the residents who live in these cells
    core      share of the amenities of these cells in the largest center
    spread    distance of the amenities from the center of the city, compared with that of the residents
    mix       share of the seven needs within 500 m of an amenity (mean over the amenities)"""
    c = (wr[:, None] * r).sum(0) / wr.sum()
    spread = np.sqrt(((a - c) ** 2).sum(1).mean()) / np.sqrt((wr * ((r - c) ** 2).sum(1)).sum() / wr.sum())
    lo = np.minimum(a.min(0), r.min(0))
    ia, ir = ((a - lo) // size).astype(int), ((r - lo) // size).astype(int)
    shape = np.maximum(ia.max(0), ir.max(0)) + 1
    n, p = np.zeros(shape), np.zeros(shape)
    np.add.at(n, tuple(ia.T), 1)
    np.add.at(p, tuple(ir.T), wr)
    lev = np.unique(n[n > 0])[::-1]
    held = np.array([n[n >= t].sum() for t in lev])
    dense = n >= lev[int(np.argmax(held >= 0.5 * n.sum()))]
    lab, k = label(dense, structure=np.ones((3, 3)))
    size_c = np.bincount(lab[dense], weights=n[dense], minlength=k + 1)[1:]
    # for every amenity: the share of the needs with an amenity within 500 m
    near = np.mean([cKDTree(a[need == j]).query(a)[0] <= 500.0 for j in np.unique(need)], axis=0)
    return dict(spread=float(spread), centers=int(k), core=float(size_c.max() / size_c.sum()),
                half=float(p[dense].sum() / p.sum()), mix=float(near.mean() * len(np.unique(need)) / 7.0))


@city_job
def centers_city(job):
    """The measures of find_centers() in the data and, as a comparison, for random locations (mean of five draws)."""
    city, cfg, names, cd, w, active = load_city(job['place'])
    f_idx, lab, first, inside = amenities_of(city, active, cfg['basket'])
    if inside.sum() < 5:
        raise ValueError('fewer than five amenities')
    act, pop = np.flatnonzero(active), np.flatnonzero(active & (w > 0))
    r, wr, need = city.coords[pop], w[pop], lab[inside]
    out = find_centers(city.coords[first[inside]], r, wr, need)
    rng = np.random.default_rng([city_seed(city.place), 7])
    null = pd.DataFrame([find_centers(city.coords[rng.choice(act, size=len(need))], r, wr, need)
                         for _ in range(5)]).mean()
    return pd.DataFrame([dict(place=city.place, amenities=int(inside.sum()), **out,
                              **{f'{k}_null': v for k, v in null.items()})])


def centers(m, workers=4, places=None):
    """centers_city() for all cities of the main sample."""
    places = places or main_cities(m)
    run_cities('centers', centers_city, places, workers, m, tasks=50)
    centers_summary(m)


def centers_summary(m):
    """The measures by income group, and whether they explain the islands of more developed cities."""
    T = collect('centers')
    if T.empty:
        return
    d = add_gap_and_islands(m[m.main]).merge(T, on='place')
    d.to_csv(out_path('centers_per_city.csv'), index=False)
    say('', f'## Are the amenities concentrated in one center? ({len(d)} cities; the same amenities at random '
            'intersections in brackets)')
    KEY = (('spread', 'spread of the amenities relative to the residents'),
           ('core', 'share of the amenities of the densest cells in the largest center'),
           ('centers', 'number of centers'),
           ('half', 'share of residents in the cells that hold half of the amenities'),
           ('mix', 'share of the seven needs within 500 m of an amenity'))
    rows = []
    for grp in ['all'] + INCOME_ORDER:
        q = d if grp == 'all' else d[d.income == grp]
        if len(q) >= 5:
            rows.append(dict(group=grp, cities=len(q), **{k: q[k].median() for k, _ in KEY},
                             **{f'{k}_null': q[f'{k}_null'].median() for k, _ in KEY}))
    S = pd.DataFrame(rows)
    S.to_csv(out_path('centers_summary.csv'), index=False)
    for k, lab in KEY:
        say(f'  {lab}: ' + ', '.join(f"{INCOME_SHORT.get(r['group'], r['group'])} {r[k]:.2f} ({r[k + '_null']:.2f})"
                                     for _, r in S.iterrows()))
    d['log_area'] = np.log(pd.to_numeric(d.area_km2, errors='coerce')) if 'area_km2' in d else 0.0
    say('  Rank correlations [95% over countries]: with HDI | island share at fixed coverage | island share at fixed '
        'coverage and area')
    out = []
    for k, _ in KEY:
        v = []
        for a, b, c in ((k, 'HDI', []), ('I', k, ['coverage']), ('I', k, ['coverage', 'log_area'])):
            x = partial_corr(d, a, b, c) if b in d and a in d else np.nan
            lo, hi = bootstrap(lambda q: partial_corr(q, a, b, c), d, 500) if np.isfinite(x) else (np.nan, np.nan)
            v.append((x, lo, hi))
            out.append(dict(measure=k, pair=f'{a} ~ {b}', fixed=', '.join(c), rho=x, lo=lo, hi=hi))
        say(f'    {k:<8}' + ' | '.join(f'{x:+.2f} [{lo:+.2f}, {hi:+.2f}]' for x, lo, hi in v))
    if 'HDI' in d:
        base = ['coverage', 'log_area']
        for lab, extra in (('coverage and area', []), ('+ spread', ['spread']), ('+ core', ['core']),
                           ('+ mix', ['mix']), ('+ all three', ['spread', 'core', 'mix'])):
            q = d[['I', 'HDI', 'country', 'spread', 'core', 'mix'] + base].replace([np.inf, -np.inf], np.nan).dropna()
            x = partial_corr(q, 'I', 'HDI', base + extra)
            lo, hi = bootstrap(lambda z: partial_corr(z, 'I', 'HDI', base + extra), q, 500)
            out.append(dict(measure='HDI', pair='I ~ HDI', fixed=lab, rho=x, lo=lo, hi=hi))
            say(f'    island share with HDI, fixed: {lab}: {x:+.2f} [{lo:+.2f}, {hi:+.2f}]')
        for base, name in ((['coverage'], 'coverage'), (['coverage', 'log_area'], 'coverage and area')):
            for lab, extra in ((name, []), (f'{name}, + number of centers', ['centers']),
                               (f'{name}, + all five measures', [k for k, _ in KEY])):
                x = partial_corr(d, 'I', 'HDI', base + extra)
                lo, hi = bootstrap(lambda z: partial_corr(z, 'I', 'HDI', base + extra), d, 500)
                out.append(dict(measure='HDI', pair='I ~ HDI', fixed=lab, rho=x, lo=lo, hi=hi))
                say(f'    island share with HDI, fixed: {lab}: {x:+.2f} [{lo:+.2f}, {hi:+.2f}]')
    say('  Cities with a single center: ' +
        ', '.join(f'{INCOME_SHORT[i]} {pct((d.centers[d.income == i] == 1).mean())}' for i in INCOME_ORDER))
    pd.DataFrame(out).to_csv(out_path('centers_correlations.csv'), index=False)


if __name__ == '__main__':
    command_line('islands', __doc__,
                 [residents_on_islands, extra_walk, islands_at_similar_coverage, islands_summary, centers_summary],
                 {'null-models': islands_in_null_models, 'centers': centers})
