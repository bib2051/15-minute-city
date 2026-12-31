"""
transition.py - how the islands of a city merge, and how sharp the transition is (Appendix F, Fig. 10).

    transition_classes      gradual growth, several steps, or one large jump
    largest_jumps           is a jump of the largest area made of new coverage or of islands that join?
    collapse_and_size       do the curves of different cities collapse, and does the transition get narrower with
                            size?
    lattice_test            the same estimator for random site percolation on square lattices, where the answer is
                            known
    width_by_income         width of the transition by income group, and over all ranges with a large chi
    random_order            the width when the intersections of the same streets are occupied in random order
    critical_coverage       coverage at the critical time in the data and in random order

    python analysis/transition.py random-order --workers 10     # 3 minutes, 400 cities
    python analysis/transition.py                               # everything else
"""
import os

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from common import (
    INCOME_ORDER, INCOME_SHORT, N_BOOT, PROCESSED, SEED, bootstrap, command_line, country_draws,
    load_curve, out_path, pct, rank_partial, run_parallel, say
)
from islands import first_maximum
import connector_sites as cs
import minuteness as mn

# ---------------------------------------------------------------------------------------------------------------
# Jumps of the largest area
# ---------------------------------------------------------------------------------------------------------------
JUMP_BIG, JUMP_STEP = 0.15, 0.05      # share of the residents that the largest area gains in one step of 0.25 min


def jump_features(c):
    """The largest rise of P_inf between two neighboring walking times of the curve, where it happens, how many
    rises are at least 5% of the residents, and the class of the city."""
    tau, P = c.tau_min.to_numpy(float), c.P_inf.to_numpy(float)
    C, chi = c.coverage.to_numpy(float), c.chi.to_numpy(float)
    if len(tau) < 3 or chi.max() <= 0:
        return {}
    i = int(np.argmax(chi))
    dP = np.diff(P)
    j = int(np.argmax(dP))
    rise = P.max() - P[0]
    t2, t5, t8 = (first_crossing(tau, P, y) for y in (0.2, 0.5, 0.8))
    f = dict(tau_c=tau[i], P_c=P[i], C_c=C[i], F_c=1 - P[i] / C[i] if C[i] > 0 else np.nan, jump_max=float(dP[j]),
             jump_tau=float(tau[j + 1]), jump_at=float(tau[j + 1] / tau[i]) if tau[i] > 0 else np.nan,
             jump_share=float(dP[j] / rise) if rise > 0 else np.nan, jumps_5=int((dP >= JUMP_STEP).sum()),
             width=(t8 - t2) / t5 if np.isfinite(t5) and t5 > 0 else np.nan)
    f['kind'] = ('one jump (>= 15%)' if f['jump_max'] >= JUMP_BIG else
                 'several steps (>= 5%)' if f['jumps_5'] >= 2 else 'gradual')
    return f


def transition_classes(m):
    """The class of every city, by income group and by size, and the islands at the same coverage by income group."""
    say('', '## Kinds of transition')
    d = m[m.main]
    rows = []
    for _, r in d.iterrows():
        c = load_curve(r.place)
        if c is None or not {'coverage', 'chi'} <= set(c.columns):
            continue
        f = jump_features(c)
        if f:
            rows.append(dict(place=r.place, country=r.country, income=r.income, region=r.sdg_region,
                             N=r.nodes_active, P15=r.largest_cluster, C15=r.coverage, **f))
    if not rows:
        say('  no curves found')
        return None
    T = pd.DataFrame(rows)
    T['logN'] = np.log(pd.to_numeric(T.N, errors='coerce'))
    B = out_path('budgets_per_city.csv')                       # the gain from new amenities, if placement.py was run
    if os.path.exists(B):
        b = pd.read_csv(B)
        b = b[(b.strategy == 'connector') & (b.budget == 0.10)][['place', 'dP', 'dC']]
        T = T.merge(b.rename(columns={'dP': 'dP_10', 'dC': 'dC_10'}), on='place', how='left')
    T.to_csv(out_path('transitions_per_city.csv'), index=False)
    T['size'] = pd.qcut(T.logN, 3, labels=['small', 'medium', 'large'])
    K = pd.concat([pd.crosstab(T.income, T.kind, normalize='index').reindex(INCOME_ORDER),
                   pd.crosstab(T['size'], T.kind, normalize='index')]).fillna(0.0)
    K.to_csv(out_path('transition_kinds.csv'))
    say(f'  {len(T)} cities: ' + ', '.join(f'{k} {v:.0%}' for k, v in T.kind.value_counts(normalize=True).items()))
    say('  by income: ' + '; '.join(
        f'{INCOME_SHORT[i]} ' + ', '.join(f'{k.split(" (")[0]} {v:.0%}' for k, v in K.loc[i].items())
        for i in INCOME_ORDER if i in K.index and K.loc[i].notna().any()))
    say('  by size tercile: ' + '; '.join(
        f'{s} ' + ', '.join(f'{k.split(" (")[0]} {v:.0%}' for k, v in K.loc[s].items())
        for s in ('small', 'medium', 'large') if s in K.index))
    say(f'  Largest single rise of P_inf: median {T.jump_max.median():.3f} (IQR {T.jump_max.quantile(.25):.3f}-'
        f'{T.jump_max.quantile(.75):.3f}); it happens at a median of {T.jump_at.median():.2f} tau_c. '
        f'Fragmentation at the transition F_c: median {T.F_c.median():.2f}.')
    e = T.dropna(subset=['jump_max', 'logN'])
    r = rank_partial(e.jump_max.to_numpy(), e.logN.to_numpy())
    say(f'  Rank correlation of the largest rise with the number of intersections: {r:+.2f}')
    # share of the covered residents who live on islands, for cities with a similar coverage
    d2 = m[m.main].copy()
    for c in ('coverage', 'largest_cluster', 'osm_completeness'):
        d2[c] = pd.to_numeric(d2[c], errors='coerce')
    d2['F15'] = (1 - d2.largest_cluster / d2.coverage).where(d2.coverage >= 0.1)
    d2['coverage band'] = pd.cut(d2.coverage, [0.1, 0.3, 0.5, 0.7, 0.9])
    d2['completeness band'] = pd.cut(d2.osm_completeness, [0.2, 0.35, 0.5, 1.01], right=False)
    Fr = pd.concat({k: d2.pivot_table(index='income', columns=k, values='F15', aggfunc='median', observed=True)
                    .reindex(INCOME_ORDER) for k in ('coverage band', 'completeness band')}, axis=1)
    Fr.to_csv(out_path('islands_at_equal_coverage.csv'))
    if 'coverage band' in Fr:
        cb = Fr['coverage band']
        say('  Share of the covered residents on islands, by coverage C(15) (median city):')
        for g in INCOME_ORDER:
            if g in cb.index and cb.loc[g].notna().any():
                say(f'    {INCOME_SHORT[g]:<3} '
                    + ', '.join(f'C {str(k)}: {v:.2f}' for k, v in cb.loc[g].items() if np.isfinite(v)))
    if 'dP_10' in T:
        e = T.dropna(subset=['dP_10', 'jump_max', 'logN', 'P15', 'tau_c'])
        if len(e) >= 20:
            Z = e[['logN', 'P15']].to_numpy()
            say(f'  Gain of P_inf(15) with +10% amenities (connector, {len(e)} cities) vs the largest rise: '
                f'{rank_partial(e.dP_10.to_numpy(), e.jump_max.to_numpy(), Z):+.2f}; vs tau_c: '
                f'{rank_partial(e.dP_10.to_numpy(), e.tau_c.to_numpy(), Z):+.2f} (both holding size and '
                f'P_inf(15) fixed)')
    show = T[T.place.str.contains('Paris|Dallas|Rotterdam|Amsterdam|Lagos|Mumbai', regex=True)]
    for _, r in show.iterrows():
        say(f'    {r.place}: tau_c {r.tau_c:.2f} min, largest rise {r.jump_max:.2f} at {r.jump_at:.2f} tau_c, '
            f'{r.jumps_5} rises >= 0.05, F_c {r.F_c:.2f} -> {r.kind}')
    return T


def largest_jumps(m):
    """Between two neighboring walking times the largest area grows by dP and the coverage by dC. Newly covered
    residents can add at most dC, so at least dP - dC of a jump are residents of islands that joined."""
    say('', '## The largest jump of P_inf: islands that join or new coverage?')
    rows = []
    for r in m[m.main].itertuples():
        c = load_curve(r.place)
        if c is None or 'coverage' not in c:
            continue
        P, C, t = c.P_inf.to_numpy(float), c.coverage.to_numpy(float), c.tau_min.to_numpy(float)
        dP, dC = np.diff(P), np.diff(C)
        if not dP.size:
            continue
        i = int(np.argmax(dP))
        big = dP >= 0.05
        kind = 'one jump' if dP[i] >= 0.15 else ('several steps' if big.sum() >= 2 else 'gradual')
        rows.append(dict(place=r.place, income=r.income, country=r.country, kind=kind, tau_from=t[i], tau_to=t[i + 1],
                         jump=dP[i], new_coverage=dC[i],
                         merger_at_least=max(dP[i] - dC[i], 0) / dP[i] if dP[i] > 0 else np.nan))
    J = pd.DataFrame(rows)
    if J.empty:
        say('  no curves')
        return
    # the critical time is the earliest walking time at which chi is largest: did rounding pick a later one anywhere?
    t0, t1 = [], []
    for r in m[m.main].itertuples():
        c = load_curve(r.place)
        if c is not None and 'chi' in c and np.isfinite(r.tau_c_min):
            t0.append(float(r.tau_c_min))
            t1.append(first_maximum(c.tau_min, c.chi))
    d = np.array(t0) - np.array(t1)
    say(f'  Check of tau_c: in {int((np.abs(d) > 1e-6).sum())} of {len(d)} cities chi is equally large (up to '
        'rounding) at another walking time than the stored tau_c (largest difference '
        f'{np.abs(d).max() if len(d) else 0:.2f} min)')
    J.to_csv(out_path('largest_jumps_per_city.csv'), index=False)
    for k in ('one jump', 'several steps', 'gradual'):
        e = J[J.kind == k]
        if len(e):
            say(f'  {k}: {len(e)} cities; islands that join make up at least {pct(e.merger_at_least.median())} of '
                f'the largest jump in the median city (10th percentile {pct(e.merger_at_least.quantile(.1))}); at '
                f'least half of it in {pct((e.merger_at_least >= 0.5).mean())} of these cities')
    for n in ('Rotterdam', 'Dallas', 'Mumbai'):
        for r in J[J.place.str.contains(n)].itertuples():
            say(f'    {r.place}: jump {r.jump:.3f} between {r.tau_from:g} and {r.tau_to:g} min, new coverage '
                f'{r.new_coverage:.3f}, mergers at least {pct(r.merger_at_least)}')


# ---------------------------------------------------------------------------------------------------------------
# Collapse of the curves and the size of the city
# ---------------------------------------------------------------------------------------------------------------
LEVELS = (0.5, 0.6, 0.7, 0.8)      # values of P_inf at which the distance from the transition is measured
NU_2D = 4.0 / 3.0                  # correlation length exponent of percolation in two dimensions


def first_crossing(x, y, level):
    """First x at which y reaches the level."""
    hit = np.flatnonzero(y >= level - 1e-12)
    return float(x[hit[0]]) if hit.size else np.nan


def curve_features(c, levels=LEVELS):
    """Numbers that describe one curve.

    tau_c, C_c, P_c, chi_max   the critical time, and coverage, largest area and chi there
    chiw_t, chiw_c             width of the transition: the range around tau_c in which chi is at least half of its
                               maximum, in tau / tau_c and in coverage
    rt_y, rc_y                 distance from tau_c to the point where P_inf = y, in time and in coverage
    width_t, width_c           width of the rise of P_inf from 0.2 to 0.8"""
    tau, P = c.tau_min.to_numpy(float), c.P_inf.to_numpy(float)
    C, chi = c.coverage.to_numpy(float), c.chi.to_numpy(float)
    if not len(tau) or chi.max() <= 0:
        return {}
    i = int(np.argmax(chi))
    f = dict(tau_c=tau[i], C_c=C[i], P_c=P[i], chi_max=chi[i])
    for y in levels:
        j = np.flatnonzero(P >= y - 1e-12)
        f[f'rt_{y:g}'] = tau[j[0]] / tau[i] - 1 if j.size and tau[i] > 0 else np.nan
        f[f'rc_{y:g}'] = C[j[0]] - C[i] if j.size else np.nan
    t2, t5, t8 = (first_crossing(tau, P, y) for y in (0.2, 0.5, 0.8))
    f['width_t'] = (t8 - t2) / t5 if np.isfinite(t5) and t5 > 0 else np.nan
    f['width_c'] = (np.interp(t8, tau, C) - np.interp(t2, tau, C)) if np.isfinite(t8) and np.isfinite(t2) else np.nan
    # walk from the peak to both sides until chi falls below half of its maximum
    lo = i
    while lo > 0 and chi[lo - 1] >= chi[i] / 2:
        lo -= 1
    hi = i
    while hi < len(chi) - 1 and chi[hi + 1] >= chi[i] / 2:
        hi += 1
    f['chiw_t'] = (tau[hi] - tau[lo]) / tau[i] if tau[i] > 0 else np.nan
    f['chiw_c'] = C[hi] - C[lo]
    return f


def log_slope(F, cols, logn='logN'):
    """Slope of log(value) against log(N). With several columns, each has its own intercept."""
    xs, ys = [], []
    for c in cols:
        r = F[c].to_numpy(float)
        x = F[logn].to_numpy(float)
        ok = np.isfinite(r) & (r > 0) & np.isfinite(x)
        if ok.sum() < 3:
            continue
        xs.append(x[ok] - x[ok].mean())
        ys.append(np.log(r[ok]) - np.log(r[ok]).mean())
    if not xs:
        return np.nan
    x, y = np.concatenate(xs), np.concatenate(ys)
    return float((x * y).sum() / (x * x).sum()) if (x * x).sum() > 0 else np.nan


def size_exponents(F, n_boot=N_BOOT, groups=None, seed=SEED):
    """How the features of curve_features() change with the number of intersections N, as exponents of N.
    groups: country of every city, for the bootstrap over countries (the lattices have none).

    Random percolation in two dimensions has these exponents:
        width of the chi peak       -1 / (2 nu) = -0.375
        chi_max per resident        gamma / (2 nu) - 1 = -0.104
        P_inf at tau_c              -beta / (2 nu) = -0.052
        distance and width of the rise of P_inf: 0, because they tend to constants"""
    rt = [c for c in F if c.startswith('rt_')]
    rc = [c for c in F if c.startswith('rc_')]
    F = F.copy()
    F['chi_per'] = F.chi_max / F.W
    stats = {'width of the chi peak (time)': lambda D: log_slope(D, ['chiw_t']),
             'width of the chi peak (coverage)': lambda D: log_slope(D, ['chiw_c']),
             'chi_max per resident': lambda D: log_slope(D, ['chi_per']),
             'P_inf at tau_c': lambda D: log_slope(D, ['P_c']),
             'distance past tau_c (time)': lambda D: log_slope(D, rt),
             'distance past tau_c (coverage)': lambda D: log_slope(D, rc),
             'width of the rise (time)': lambda D: log_slope(D, ['width_t']),
             'width of the rise (coverage)': lambda D: log_slope(D, ['width_c'])}
    theory = {'width of the chi peak (time)': -1 / (2 * NU_2D), 'width of the chi peak (coverage)': -1 / (2 * NU_2D),
              'chi_max per resident': 43 / 48 - 1, 'P_inf at tau_c': -5 / 96,
              'distance past tau_c (time)': 0.0, 'distance past tau_c (coverage)': 0.0,
              'width of the rise (time)': 0.0, 'width of the rise (coverage)': 0.0}
    rng = np.random.default_rng(seed)
    if groups is not None:
        draws = [idx for idx, _ in country_draws(np.asarray(groups), n_boot, seed)]
    else:
        draws = [rng.integers(0, len(F), len(F)) for _ in range(n_boot)]
    rows = []
    for name, fn in stats.items():
        est = fn(F)
        boot = np.array([fn(F.iloc[idx]) for idx in draws]) if n_boot else np.array([])
        boot = boot[np.isfinite(boot)]
        lo, hi = (np.percentile(boot, [2.5, 97.5]) if len(boot) >= 20 else (np.nan, np.nan))
        nu = (-1 / (2 * est) if name.startswith('width of the chi peak') and est < 0 and np.isfinite(hi) and hi < 0
              else np.nan)                          # only when the narrowing is clear
        rows.append(
            dict(quantity=name, slope_on_log_N=est, lo=lo, hi=hi, percolation_2d=theory[name], nu_effective=nu))
    return pd.DataFrame(rows)


def collapse_and_size(m, n_boot=N_BOOT, size='nodes_active'):
    """Do the curves P_inf fall on one curve when the walking time is divided by tau_c, or when P_inf is drawn
    against the coverage? The spread between cities (interquartile range) is the test. Then the exponents of
    size_exponents()."""
    say('', '## Collapse of the curves and the size of the city')
    d = m[m.main & np.isfinite(m.tau_c_min) & (m.tau_c_min > 0)].copy()
    curves, feats = {}, []
    for _, r in d.iterrows():
        c = load_curve(r.place)
        if c is None or not {'coverage', 'chi'} <= set(c.columns):
            continue
        curves[r.place] = c
        f = curve_features(c)
        if f:
            feats.append(dict(place=r.place, country=r.country, income=r.income, N=r[size], W=r.weight_total,
                              median_min=r.median_min, tau_c_table=r.tau_c_min, **f))
    if not feats:
        say('  no curves found in Results/curves')
        return None
    F = pd.DataFrame(feats)
    F = F[(F.N > 0) & np.isfinite(F.N)]
    F['logN'] = np.log(F.N)
    F.to_csv(out_path('curve_features_per_city.csv'), index=False)
    dtc = (F.tau_c - F.tau_c_table).abs()
    say(f'  {len(F)} cities with curves. tau_c from the curve equals the table in {(dtc < 1e-6).mean():.0%} of them.')
    # spread between the cities after rescaling
    grid = np.linspace(0, 4, 161)
    sel = (grid >= 0.25) & (grid <= 3)
    Tm = float(np.median(F.tau_c))
    scales = {'none (tau / median tau_c of all cities)': {p: Tm for p in F.place},
              'own tau_c': dict(zip(F.place, F.tau_c)),
              'own median minuteness': dict(zip(F.place, F.median_min))}
    curves_on = {}
    rows = []
    for name, sc in scales.items():
        Y, inc = [], []
        for p, s in sc.items():
            c = curves[p]
            if not (np.isfinite(s) and s > 0):
                continue
            Y.append(np.interp(grid * s, c.tau_min, c.P_inf, right=c.P_inf.iloc[-1]))
            inc.append(F.loc[F.place == p, 'income'].iloc[0])
        Y = np.array(Y)
        iqr = np.percentile(Y, 75, 0) - np.percentile(Y, 25, 0)
        curves_on[name] = (Y, np.array(inc))
        rows.append(dict(rescaling=name, cities=len(Y), mean_iqr=float(iqr[sel].mean()),
                         max_iqr=float(iqr[sel].max())))
    Cg = np.linspace(0, 1, 101)
    YC, incC = [], []
    for p in F.place:
        c = curves[p]
        YC.append(np.interp(Cg, c.coverage.to_numpy(float), c.P_inf.to_numpy(float)))
        incC.append(F.loc[F.place == p, 'income'].iloc[0])
    YC = np.array(YC)
    iqrC = np.percentile(YC, 75, 0) - np.percentile(YC, 25, 0)
    rows.append(dict(rescaling='P_inf against coverage C', cities=len(YC),
                     mean_iqr=float(iqrC[(Cg >= 0.1) & (Cg <= 0.9)].mean()),
                     max_iqr=float(iqrC[(Cg >= 0.1) & (Cg <= 0.9)].max())))
    col = pd.DataFrame(rows)
    col.to_csv(out_path('collapse.csv'), index=False)
    say('  Collapse: spread of P_inf between cities (interquartile range, mean over the transition region):')
    for _, r in col.iterrows():
        say(f'    {r.rescaling:<42} {r.mean_iqr:.3f} (largest {r.max_iqr:.3f})')
    Yr, incr = curves_on['own tau_c']
    by = []
    for g in INCOME_ORDER:
        k = incr == g
        if k.sum() >= 5:
            by.append(dict(income=g, cities=int(k.sum()),
                           **{f'P_inf at {x:g} tau_c': float(np.median(Yr[k][:, np.argmin(abs(grid - x))]))
                              for x in (0.75, 1.0, 1.5, 2.0)},
                           C_c=float(F[F.income == g].C_c.median()), P_c=float(F[F.income == g].P_c.median())))
    by = pd.DataFrame(by)
    by.to_csv(out_path('rescaled_by_income.csv'), index=False)
    say('  After rescaling by tau_c, median P_inf by income group (and coverage C_c at the transition):')
    for _, r in by.iterrows():
        say(f"    {INCOME_SHORT[r.income]:<3} n={r.cities:4d}  at 0.75 tau_c {r['P_inf at 0.75 tau_c']:.2f}, "
            f"at tau_c {r['P_inf at 1 tau_c']:.2f}, at 1.5 tau_c {r['P_inf at 1.5 tau_c']:.2f}, "
            f"at 2 tau_c {r['P_inf at 2 tau_c']:.2f} | C_c {r.C_c:.2f}")
    say(f'  The largest area forms at a coverage of C_c = {F.C_c.median():.2f} (IQR {F.C_c.quantile(.25):.2f} to '
        f'{F.C_c.quantile(.75):.2f}) and holds {F.P_c.median():.2f} of residents just before it merges.')
    # exponents
    fit = size_exponents(F, n_boot, groups=F.country.to_numpy())
    fit.to_csv(out_path('size_exponents.csv'), index=False)
    say(f'  Exponents of N ({size}) with 95% interval, and the values of random percolation in two dimensions:')
    for _, r in fit.iterrows():
        nu = f'  (nu_eff {r.nu_effective:.2f}; 2D: 1.33)' if np.isfinite(r.nu_effective) else ''
        say(f'    {r.quantity:<34} {r.slope_on_log_N:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]   2D: '
            f'{r.percolation_2d:+.3f}{nu}')
    try:
        collapse_figure(F, curves_on, grid, Cg, YC, np.array(incC), out_path('collapse_and_size.png'))
    except Exception as e:
        say(f'  (figure skipped: {type(e).__name__}: {e})')
    return F, col, fit


def collapse_figure(F, curves_on, grid, Cg, YC, incC, path):
    """Quick look at the rescaled curves and at the width (Fig. 10 of the paper is drawn by paper_figures.py)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cols = {'High income': '#2166ac', 'Upper Middle': '#1b7837', 'Lower Middle': '#e66101', 'Low income': '#b2182b'}
    fig, axs = plt.subplots(2, 2, figsize=(8, 6.6))
    Tm = float(np.median(F.tau_c))
    panels = (
        (axs[0, 0], curves_on['none (tau / median tau_c of all cities)'], grid * Tm, r'Walking time $\tau$ (min)'),
        (axs[0, 1], curves_on['own tau_c'], grid, r'$\tau / \tau_c$'),
        (axs[1, 0], (YC, incC), Cg, 'Coverage $C$'))
    for ax, (Y, inc), x, xl in panels:
        for g, c in cols.items():
            k = inc == g
            if k.sum() >= 5:
                ax.fill_between(x, np.percentile(Y[k], 25, 0), np.percentile(Y[k], 75, 0), color=c, alpha=0.15, lw=0)
                ax.plot(x, np.median(Y[k], 0), color=c, lw=1.4, label=f'{INCOME_SHORT[g]} ({k.sum()})')
        ax.set_xlabel(xl)
        ax.set_ylabel(r'Largest area $P_\infty$')
        ax.set_ylim(0, 1)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    axs[0, 0].set_xlim(0, 3 * Tm)
    axs[0, 1].axvline(1, color='#888888', lw=0.7, ls=':')
    axs[0, 0].legend(frameon=False, fontsize=7, loc='lower right')
    ax = axs[1, 1]
    x = F.logN.to_numpy(float)
    for c, mk, lab in (('chiw_c', 'o', 'in coverage'), ('chiw_t', 's', r'in $\tau / \tau_c$')):
        r = F[c].to_numpy(float)
        ok = np.isfinite(r) & (r > 0)
        if ok.sum() < 8:
            continue
        ax.scatter(np.exp(x[ok]), r[ok], s=3, lw=0, alpha=0.25, marker=mk, rasterized=True)
        bins = np.quantile(x[ok], np.linspace(0, 1, 9))
        idx = np.clip(np.digitize(x[ok], bins[1:-1]), 0, 7)
        bx = [np.median(x[ok][idx == b]) for b in range(8) if (idx == b).any()]
        by = [np.median(r[ok][idx == b]) for b in range(8) if (idx == b).any()]
        ax.plot(np.exp(bx), by, marker=mk, ms=3.5, lw=0.8, label=f'width of the $\\chi$ peak {lab}')
    xx = np.exp(np.linspace(x.min(), x.max(), 10))
    r0 = F['chiw_c'].to_numpy(float)
    y0 = np.nanmedian(r0[np.isfinite(r0) & (r0 > 0)])
    ax.plot(xx, y0 * (xx / np.exp(np.median(x))) ** (-1 / (2 * NU_2D)), color='#555555', ls='--', lw=0.8,
            label='slope $-3/8$ (2D percolation)')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Intersections in the urban center $N$')
    ax.set_ylabel('Width of the critical region')
    ax.legend(frameon=False, fontsize=6.5)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for a, t in zip(axs.flat, 'abcd'):
        a.text(-0.14, 1.02, t, transform=a.transAxes, fontweight='bold')
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def lattice_test(m=None, sizes=(32, 45, 64, 90, 128, 181, 256), reps=10, seed=0, n_boot=N_BOOT):
    """The estimator on random site percolation. Every site of a square lattice holds one resident and gets a
    random 'walking time' between 0 and 100, so the coverage is the walking time / 100. The width of the chi peak
    should have an exponent close to -0.375."""
    say('', '## Test of the estimator on square lattices')
    rng = np.random.default_rng(seed)
    taus = np.arange(40, 90.001, 0.25)
    rows = []
    for L in sizes:
        idx = np.arange(L * L).reshape(L, L)
        r = np.r_[idx[:, :-1].ravel(), idx[:-1, :].ravel()]
        c = np.r_[idx[:, 1:].ravel(), idx[1:, :].ravel()]
        A = coo_matrix((np.ones(2 * len(r)), (np.r_[r, c], np.r_[c, r])), shape=(L * L, L * L)).tocsr()
        w = np.ones(L * L)
        for k in range(reps):
            cv = cs.percolation_curve(A, rng.random(L * L) * 100, w, taus)
            f = curve_features(cv)
            rows.append(dict(place=f'L{L}_{k}', N=L * L, W=float(L * L), **f))
    F = pd.DataFrame(rows)
    F['logN'] = np.log(F.N)
    fit = size_exponents(F, n_boot)
    for _, r in fit.iterrows():
        say(f'  {r.quantity:<34} {r.slope_on_log_N:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]   theory {r.percolation_2d:+.3f}')
    return F, fit


# ---------------------------------------------------------------------------------------------------------------
# Width of the transition: data and random order
# ---------------------------------------------------------------------------------------------------------------
def count_ranges(b):
    """Number of separate stretches of True."""
    b = np.asarray(b, bool)
    return int(((b[1:] & ~b[:-1]).sum()) + (1 if b.size and b[0] else 0))


def width_by_income(m, n_boot=N_BOOT):
    """chi can exceed half of its maximum in several separate ranges of coverage. chiw_c is the range around the peak,
    span_c goes from the first to the last range, and measure_c adds up all ranges."""
    say('', '## Width of the transition by income group')
    d = m[m.main & np.isfinite(m.tau_c_min) & (m.tau_c_min > 0)]
    feats = []
    for _, r in d.iterrows():
        c = load_curve(r.place)
        if c is None or not {'coverage', 'chi'} <= set(c.columns):
            continue
        f = curve_features(c)
        if not f:
            continue
        C, chi = c.coverage.to_numpy(float), c.chi.to_numpy(float)
        half = chi >= chi.max() / 2
        idx = np.flatnonzero(half)
        f['span_c'] = float(C[idx[-1]] - C[idx[0]]) if idx.size else np.nan
        both = half[1:] & half[:-1]
        f['measure_c'] = float(np.diff(C)[both].sum())
        f['regions'] = count_ranges(half)
        feats.append(dict(place=r.place, country=r.country, income=r.income, N=r.nodes_active, W=r.weight_total, **f))
    F = pd.DataFrame(feats)
    if F.empty:
        say('  no curves')
        return None
    F = F[(F.N > 0) & np.isfinite(F.N)].copy()
    F['logN'] = np.log(F.N)
    F['chi_per'] = F.chi_max / F.W
    F.to_csv(out_path('transition_width_per_city.csv'), index=False)
    cols = {'width around the main peak (coverage)': 'chiw_c', 'width over the whole range (span)': 'span_c',
            'width over the whole range (sum of the parts)': 'measure_c', 'chi_max per resident': 'chi_per',
            'P_inf at tau_c': 'P_c'}
    rows = []
    for g in ['all'] + INCOME_ORDER:
        e = F if g == 'all' else F[F.income == g]
        if len(e) < 20:
            continue
        draws = [idx for idx, _ in country_draws(e.country.to_numpy(), n_boot, SEED)]
        for name, col in cols.items():
            est = log_slope(e, [col])
            b = np.array([log_slope(e.iloc[i], [col]) for i in draws])
            b = b[np.isfinite(b)]
            rows.append(dict(group=g, quantity=name, cities=len(e), slope=est,
                             lo=np.percentile(b, 2.5) if len(b) >= 20 else np.nan,
                             hi=np.percentile(b, 97.5) if len(b) >= 20 else np.nan))
        rows.append(dict(group=g, quantity='share with a split half-height region', cities=len(e),
                         slope=float((e.regions >= 2).mean()), lo=np.nan, hi=np.nan))
    T = pd.DataFrame(rows)
    if T.empty:
        say('  fewer than 20 cities, so no exponents')
        return None
    T.to_csv(out_path('transition_width_slopes.csv'), index=False)
    for g, e in T.groupby('group', sort=False):
        say(f'  {("all" if g == "all" else INCOME_SHORT[g])}: ' + '; '.join(
            f'{r.quantity} {r.slope:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]' if 'share' not in r.quantity
            else f'{r.quantity} {pct(r.slope)}' for _, r in e.iterrows()))
    say('  Random 2D site percolation: width -0.375, chi_max per resident -0.104, P_inf at tau_c -0.052.')
    # the width grows only among small cities: median width in eight size classes, and the exponent of the larger
    # cities
    e = F[F.chiw_c > 0]
    size = np.clip(np.digitize(e.logN, np.quantile(e.logN, np.linspace(0, 1, 9))[1:-1]), 0, 7)
    say('  Median width in eight size classes: ' + ', '.join(
        f'{q.chiw_c.median():.3f} at N = {q.N.median():,.0f}' for _, q in e.groupby(size)))
    for least in (10000, 20000):
        q = e[e.N >= least]
        if len(q) >= 20:
            lo, hi = bootstrap(lambda x: log_slope(x, ['chiw_c']), q, n_boot)
            say(f'  Exponent of the width for N >= {least:,}: {log_slope(q, ["chiw_c"]):+.2f} [{lo:+.2f}, {hi:+.2f}] '
                f'({len(q)} cities)')
    return T


def random_order_city(job):
    """Occupies the intersections of one city in random order, a few times, and measures the transition. chi is first
    computed on a coarse grid of the occupied share and then on a fine grid around its peak."""
    place, reps, seed = job['place'], job['reps'], job['seed']
    try:
        city = mn.City(mn.npz_path(place, PROCESSED))
        cfg = dict(mn.MAIN)
        w, active, _ = city.weights(cfg['weight'], cfg['boundary'])
        idx = np.flatnonzero(active)
        n = idx.size
        sub = city.A[idx][:, idx].tocoo()
        keep = sub.row < sub.col
        r_, c_ = sub.row[keep], sub.col[keep]
        ww = w[idx]
        W = ww.sum()
        rng = np.random.default_rng(seed)
        out = []
        for rep in range(reps):
            rank = np.empty(n, int)
            rank[rng.permutation(n)] = np.arange(n)

            def stats(p):
                occ = rank < int(round(p * n))
                k = occ[r_] & occ[c_]
                g = coo_matrix((np.ones(int(k.sum())), (r_[k], c_[k])), shape=(n, n))
                nc, lab = connected_components(g, directed=False)
                s = np.bincount(lab[occ], weights=ww[occ], minlength=nc)
                smax = s.max() if s.size else 0.0
                return ww[occ].sum() / W, smax / W, ((s ** 2).sum() - smax ** 2) / W
            ps = np.linspace(0.0, 1.0, 51)
            rows = [stats(p) for p in ps]
            chi = np.array([x[2] for x in rows])
            p0 = ps[int(np.argmax(chi))]
            ps = np.unique(np.r_[ps, np.linspace(max(p0 - 0.08, 0), min(p0 + 0.08, 1), 81)])
            rows = [stats(p) for p in ps]
            C = np.array([x[0] for x in rows])
            P = np.array([x[1] for x in rows])
            chi = np.array([x[2] for x in rows])
            i = int(np.argmax(chi))
            lo = i
            while lo > 0 and chi[lo - 1] >= chi[i] / 2:
                lo -= 1
            hi = i
            while hi < len(chi) - 1 and chi[hi + 1] >= chi[i] / 2:
                hi += 1
            out.append(dict(place=place, rep=rep, N=n, W=W, p_c=ps[i], C_c=C[i], P_c=P[i], chi_max=chi[i],
                            width_c=C[hi] - C[lo], width_p=ps[hi] - ps[lo]))
        return out
    except Exception as e:
        return [dict(place=place, error=f'{type(e).__name__}: {e}')]


def random_order(m, workers=4, places=None, n=400, reps=3, seed=SEED):
    """About 400 cities of the main sample, the same number in each of ten size classes."""
    d = m[m.main & (m.nodes_active > 0)].copy()
    d['bin'] = pd.qcut(np.log(d.nodes_active.astype(float)), 10, labels=False, duplicates='drop')
    rng = np.random.default_rng(seed)
    pick = []
    for b, e in d.groupby('bin'):
        pick += list(rng.choice(e.place.to_numpy(), min(len(e), max(1, n // 10)), replace=False))
    f = out_path('random_order_per_city.csv')
    done = set(pd.read_csv(f).place) if os.path.exists(f) else set()
    jobs = [dict(place=p, reps=reps, seed=seed + i) for i, p in enumerate(pick) if p not in done]
    say(f'Random occupation: {len(jobs)} cities to do ({len(done)} done earlier), {reps} orders each.')
    for res in run_parallel(random_order_city, jobs, workers):
        pd.DataFrame(res).to_csv(f, mode='a', header=not os.path.exists(f), index=False)
    return random_order_summary(m)


def random_order_summary(m, n_boot=N_BOOT):
    """Exponents for the random order, and for the data in the same cities."""
    f = out_path('random_order_per_city.csv')
    if not os.path.exists(f):
        return None
    T = pd.read_csv(f)
    if 'error' in T:
        T = T[T.error.isna()]
    if T.empty:
        return None
    say('', '## Width of the transition when the same intersections are occupied in random order')
    G = T.groupby('place').agg(N=('N', 'first'), W=('W', 'first'), width_c=('width_c', 'median'),
                               chi_max=('chi_max', 'median'), P_c=('P_c', 'median'),
                               p_c=('p_c', 'median')).reset_index()
    G['chi_per'] = G.chi_max / G.W
    G['logN'] = np.log(G.N)
    mm = m.set_index('place')
    G['country'] = G.place.map(mm.country)
    G['income'] = G.place.map(mm.income)
    real = out_path('transition_width_per_city.csv')
    R9 = pd.read_csv(real) if os.path.exists(real) else None
    rows = []
    for g in ['all'] + INCOME_ORDER:
        e = G if g == 'all' else G[G.income == g]
        if len(e) < 15:
            continue
        draws = [idx for idx, _ in country_draws(e.country.astype(str).to_numpy(), n_boot, SEED)]
        for name, col in (('width (coverage)', 'width_c'), ('chi_max per resident', 'chi_per'),
                          ('P_inf at peak', 'P_c')):
            est = log_slope(e, [col])
            b = np.array([log_slope(e.iloc[i], [col]) for i in draws])
            b = b[np.isfinite(b)]
            row = dict(group=g, quantity=name, cities=len(e), random_slope=est, lo=np.percentile(b, 2.5),
                       hi=np.percentile(b, 97.5))
            if R9 is not None and name == 'width (coverage)':
                r9 = R9[R9.place.isin(e.place)]
                row['real_slope_same_cities'] = log_slope(r9, ['chiw_c'])
            rows.append(row)
    S = pd.DataFrame(rows)
    S.to_csv(out_path('random_order_slopes.csv'), index=False)
    for _, r in S.iterrows():
        real = r.get('real_slope_same_cities', np.nan)
        extra = f'; real occupation on the same cities {real:+.3f}' if np.isfinite(real) else ''
        say(f'  {("all" if r.group == "all" else INCOME_SHORT[r.group]):<4} {r.quantity:<22} random order '
            f'{r.random_slope:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}] ({r.cities} cities){extra}')
    say(f'  Median occupied share of intersections at the peak: {G.p_c.median():.3f}.')
    return S


def critical_coverage(m):
    """Coverage at the critical time in the data and when the intersections of the same street networks are
    occupied in random order."""
    say('', '## Coverage at the critical time: data and random order')
    fo, fw = out_path('random_order_per_city.csv'), out_path('transition_width_per_city.csv')
    if not (os.path.exists(fo) and os.path.exists(fw)):
        say('  no runs in random order yet (python analysis/transition.py random-order)')
        return
    O = pd.read_csv(fo).groupby('place', as_index=False) \
        .agg(C_random=('C_c', 'median'), w_random=('width_c', 'median'))
    z = O.merge(pd.read_csv(fw)[['place', 'country', 'income', 'N', 'C_c', 'chiw_c']],
                on='place').dropna(subset=['C_random', 'C_c'])
    z.to_csv(out_path('critical_coverage.csv'), index=False)
    for lab, q in (('all', z), ('N < 5,000', z[z.N < 5000]), ('5,000 to 20,000', z[z.N.between(5000, 19999)]),
                   ('N >= 20,000', z[z.N >= 20000])):
        if len(q) < 10:
            continue
        a, b = (bootstrap(lambda s: s[k].median(), q) for k in ('C_c', 'C_random'))
        say(f'  {lab:<16} {len(q)} cities: median coverage at tau_c {q.C_c.median():.2f} [{a[0]:.2f}, {a[1]:.2f}] in '
            f'the data, {q.C_random.median():.2f} [{b[0]:.2f}, {b[1]:.2f}] in random order; lower in the data in '
            f'{pct((q.C_c < q.C_random).mean())}; width {q.chiw_c.median():.3f} and {q.w_random.median():.3f}, wider '
            f'in the data in {pct((q.chiw_c > q.w_random).mean())}')


if __name__ == '__main__':
    command_line('transition', __doc__,
                 [transition_classes, largest_jumps, collapse_and_size, lattice_test, width_by_income,
                  random_order_summary, critical_coverage],
                 {'random-order': random_order})
