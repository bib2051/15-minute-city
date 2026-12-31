"""
presentation_figures.py - large figures for talks, and the main numbers, from the results of the pipeline.

    python extras/presentation_figures.py       # writes Results/presentation/
"""
import glob
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

R = 'Results'
OUT = os.path.join(R, 'presentation')
MIN_COMPLETENESS = 0.2
INK, INK2, GRID, BG = '#14213D', '#4A5568', '#DADDE3', '#F7F6F2'
BLUE, ORANGE, GREEN, GOLD, PINK = '#2A6FDB', '#E8762C', '#1B9E77', '#C9A227', '#B5527A'
INCOME = [('High income', BLUE), ('Upper Middle', GREEN), ('Lower Middle', ORANGE), ('Low income', PINK)]
INCOME_LABEL = {'High income': 'High income', 'Upper Middle': 'Upper-middle', 'Lower Middle': 'Lower-middle',
                'Low income': 'Low income'}
REGION_SHORT = {
    'Australia and New Zealand': 'Australia & NZ', 'Central and Southern Asia': 'Central & South Asia',
    'Eastern and South-Eastern Asia': 'East & SE Asia', 'Latin America and the Caribbean': 'Latin America',
    'Northern Africa and Western Asia': 'N Africa & W Asia', 'Northern America': 'North America',
    'Sub-Saharan Africa': 'Sub-Saharan Africa', 'Europe': 'Europe', 'Oceania': 'Oceania'
}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 20, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.facecolor': BG, 'figure.facecolor': BG,
                     'savefig.facecolor': BG})
KEY = {}


def style(ax, grid='y'):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(True, axis=grid, color=GRID, lw=1)
    ax.set_axisbelow(True)


def horizontal_boxes(ax, data):
    """Horizontal boxes, with the old or the new name of the option in matplotlib."""
    kw = dict(showfliers=False, patch_artist=True, widths=0.6)
    try:
        return ax.boxplot(data, orientation='horizontal', **kw)
    except TypeError:                                           # matplotlib before 3.10
        return ax.boxplot(data, vert=False, **kw)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)
    print('  wrote', name)


def load():
    """The measures of all cities with the facts of their urban center."""
    m = pd.read_csv(os.path.join(R, 'city_metrics.csv'), low_memory=False)
    m = m[m.variant == 'main'].copy()
    cat = pd.read_csv(os.path.join(R, 'urban_centres.csv'), keep_default_na=False, na_values=[''])
    cat['uc_id'] = pd.to_numeric(cat.uc_id, errors='coerce')
    m['uc_id'] = pd.to_numeric(m.uc_id, errors='coerce')
    keep = [
        c for c in ('uc_id', 'name', 'country', 'pop', 'area_km2', 'income', 'sdg_region', 'builtup_m2', 'lon', 'lat',
                    'named_city') if c in cat
    ]
    m = m.drop(columns=[c for c in keep if c != 'uc_id' and c in m.columns]).merge(cat[keep], on='uc_id', how='left')
    bu = pd.to_numeric(m.builtup_m2, errors='coerce') / 1e6
    m['completeness'] = pd.to_numeric(m.get('osm_building_km2'), errors='coerce') / bu.where(bu > 0)
    m['region'] = m.sdg_region.map(lambda x: REGION_SHORT.get(x, x))
    m['complete'] = m.complete.astype(bool)
    return m


def key_numbers(m):
    """The numbers for the slides."""
    ok = m[m.complete]
    good = ok[ok.completeness >= MIN_COMPLETENESS]
    KEY['cities_measured'] = int(len(m))
    KEY['cities_all_7_needs'] = int(len(ok))
    KEY['cities_completeness_ge_0.2'] = int(len(good))
    KEY['countries'] = int(m.country.nunique())
    KEY['residents_millions'] = round(float(m.weight_total.sum()) / 1e6, 1)
    t = good.t_target_min
    KEY['share_cities_15min_t95_le_15'] = round(float((t <= 15).mean()), 3)
    KEY['share_cities_half_residents_in_largest_area'] = round(float((good.largest_cluster >= 0.5).mean()), 3)
    w = good.weight_total
    KEY['share_residents_within_15min_all_cities'] = round(float((good.coverage * w).sum() / w.sum()), 3)
    KEY['median_city'] = {k: round(float(good[k].median()), 3) for k in
                          ('coverage', 'largest_cluster', 'median_min', 't_target_min', 'tau_c_min') if k in good}
    by = good.groupby('income')[['coverage', 'largest_cluster', 'median_min', 't_target_min',
                                 'completeness']].median()
    KEY['median_by_income'] = by.round(3).to_dict('index')
    KEY['cities_by_income'] = good.income.value_counts().to_dict()
    big = good[good['pop'] >= 1e6]
    cols = ['name', 'country', 'largest_cluster', 'median_min', 't_target_min']
    KEY['top15_largest_area_1M'] = big.sort_values('largest_cluster',
                                                   ascending=False)[cols].head(15).round(3).to_dict('records')
    KEY['bottom10_largest_area_1M_well_mapped'] = big[big.completeness >= 0.5].sort_values(
        'largest_cluster')[cols].head(10).round(3).to_dict('records')
    for nm in ('Paris', 'Dallas', 'Tokyo', 'London', 'New York City', 'Lagos', 'Mumbai', 'São Paulo', 'Delhi',
               'Beijing'):
        r = m[m.name == nm].sort_values('pop', ascending=False)
        if len(r):
            r = r.iloc[0]
            KEY.setdefault('cities', {})[nm] = {k: (round(float(r[k]), 3) if pd.notna(r[k]) else None) for k in
                                               ('pop', 'coverage', 'largest_cluster', 'median_min', 't_target_min',
                                                'tau_c_min', 'completeness')}
    if 'missing_classes' in m:
        miss = m.missing_classes.fillna('').str.split('; ').explode()
        KEY['missing_class_counts'] = miss[miss != ''].value_counts().to_dict()


def fig_world(m):
    d = m[m.complete & m.lon.notna()].copy()
    d = d.sort_values('largest_cluster')
    fig, ax = plt.subplots(figsize=(16, 8))
    ax.set_facecolor('#E9EDF3')
    s = 6 + 40 * (np.log10(d['pop'].clip(1e5)) - 5)
    sc = ax.scatter(d.lon, d.lat, c=d.largest_cluster, cmap='viridis', vmin=0, vmax=1, s=s, lw=0, alpha=0.85)
    poor = d[d.completeness < MIN_COMPLETENESS]
    ax.scatter(poor.lon, poor.lat, s=6, facecolors='none', edgecolors='#8A94A6', lw=0.6)
    ax.set_xlim(-170, 180); ax.set_ylim(-50, 70); ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_visible(False)
    cb = fig.colorbar(sc, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label('Share of residents in the largest 15-min area')
    save(fig, 'world_map.png')


def fig_t95(m):
    d = m[m.complete & (m.completeness >= MIN_COMPLETENESS)]
    t = d.t_target_min.replace([np.inf, -np.inf], np.nan).dropna().clip(1, 300)
    fig, ax = plt.subplots(figsize=(13, 7.5)); style(ax)
    bins = np.logspace(0, np.log10(300), 40)
    ax.hist(t, bins=bins, color=BLUE, alpha=0.85)
    ax.set_xscale('log'); ax.axvline(15, color=ORANGE, lw=3)
    ax.text(15.8, ax.get_ylim()[1] * 0.92, f'15 min: {(t <= 15).mean():.0%} of cities', color=ORANGE, fontsize=22)
    ax.set_xticks([2, 5, 10, 15, 30, 60, 120, 300])
    ax.set_xticklabels(['2', '5', '10', '15', '30', '60', '120', '300'])
    ax.set_xlabel('t95: walking time at which 95% of residents form one connected area (min)')
    ax.set_ylabel('Cities')
    save(fig, 't95_histogram.png')


def fig_region(m):
    d = m[m.complete & (m.completeness >= MIN_COMPLETENESS)]
    order = d.groupby('region').median_min.median().sort_values().index.tolist()
    data = [d[d.region == r].median_min.clip(upper=120).values for r in order]
    fig, ax = plt.subplots(figsize=(13, 7.5)); style(ax, 'x')
    bp = horizontal_boxes(ax, data)
    for b in bp['boxes']:
        b.set(facecolor='#9DB9E8', edgecolor=INK2)
    for med in bp['medians']:
        med.set(color=INK, lw=2.5)
    ax.set_yticks(range(1, len(order) + 1)); ax.set_yticklabels([f'{r} ({len(x)})' for r, x in zip(order, data)])
    ax.axvline(15, color=ORANGE, lw=3)
    ax.set_xlabel('Median minuteness of the city (min)')
    save(fig, 'region_minuteness.png')


def fig_percolation(m):
    d = m[m.complete & (m.completeness >= MIN_COMPLETENESS)].set_index('place')
    grid = np.arange(0, 90.25, 0.25)
    fig, ax = plt.subplots(figsize=(13, 7.5)); style(ax)
    for inc, col in INCOME:
        Y = []
        for p in d.index[d.income == inc]:
            f = os.path.join(R, 'curves', f'{p}.csv')
            if os.path.exists(f):
                c = pd.read_csv(f)
                Y.append(np.interp(grid, c.tau_min, c.P_inf, right=c.P_inf.iloc[-1]))
        if Y:
            Y = np.array(Y)
            ax.plot(grid, np.median(Y, 0), color=col, lw=3.5, label=f'{INCOME_LABEL[inc]} ({len(Y)})')
            ax.fill_between(grid, np.percentile(Y, 25, 0), np.percentile(Y, 75, 0), color=col, alpha=0.15, lw=0)
    ax.axvline(15, color=INK2, ls='--', lw=2); ax.text(15.8, 0.03, '15 min', color=INK2, fontsize=20)
    ax.set_xlim(0, 90); ax.set_ylim(0, 1.02)
    ax.set_xlabel('Walking-time threshold τ (min)'); ax.set_ylabel('Residents in the largest connected area')
    ax.legend(frameon=False, loc='lower right', fontsize=20)
    save(fig, 'percolation_by_income.png')


def fig_size(m):
    d = m[m.complete & (m.completeness >= MIN_COMPLETENESS)].copy()
    d = d[np.isfinite(d.tau_c_min) & (d['pop'] > 0)]
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.5))
    for ax, col, lab in ((axes[0], 'tau_c_min', 'τc: clusters merge (min)'),
                         (axes[1], 'largest_cluster', 'Residents in largest 15-min area')):
        style(ax, 'both')
        for inc, c in INCOME:
            e = d[d.income == inc]
            ax.scatter(e['pop'], e[col], s=10, color=c, alpha=0.5, lw=0, label=INCOME_LABEL[inc])
        ax.set_xscale('log'); ax.set_xlabel('Residents of the urban center (GHSL 2025)'); ax.set_ylabel(lab)
        rho = spearmanr(d['pop'], d[col], nan_policy='omit')[0]
        ax.set_title(f'Spearman ρ with size = {rho:.2f}', fontsize=20, loc='left')
        KEY[f'rho_size_{col}'] = round(float(rho), 3)
    axes[0].set_ylim(0, min(120, d.tau_c_min.quantile(0.99) * 1.1))
    axes[1].legend(frameon=False, fontsize=17, markerscale=3, loc='upper right')
    save(fig, 'size_scaling.png')


def fig_correlations():
    p = os.path.join(R, 'correlations.csv')
    if not os.path.exists(p):
        return
    c = pd.read_csv(p)
    c = c[c.measure == 'median_min'].copy()
    name = {
        'GHSL GDP per capita 2020': 'GDP per capita', 'GHSL HDI 2020': 'HDI',
        'GHSL life expectancy 2020': 'Life expectancy', 'GHSL mean years of schooling 2020': 'Years of schooling',
        'GHSL share aged 65+ 2020': 'Share aged 65+', 'GHSL share aged 0-14 2020': 'Share aged 0-14',
        'GHSL fixed internet download speed 2023': 'Internet speed', 'per capita': 'Income (UN)',
        'internet access': 'Internet access (UN)', 'City Prosperity': 'City Prosperity (UN)',
        'Public Transport': 'Public transport (UN)', 'LOSI Index': 'LOSI (UN)', 'poverty rate': 'Poverty (UN)',
        'Gini coefficient': 'Gini (UN)', 'traffic fatalities': 'Traffic deaths (UN)',
        'unemployment rate': 'Unemployment (UN)'
    }
    c = c[c.indicator.isin(name)].copy()
    c['label'] = c.indicator.map(name)
    c = c.reindex(c.rho.abs().sort_values().index)
    fig, ax = plt.subplots(figsize=(14, 9)); style(ax, 'x')
    y = np.arange(len(c))
    ax.barh(y + 0.2, -c.rho, height=0.38, color=BLUE, label='Minuteness (shorter walks)')
    ax.barh(y - 0.2, c.rho_amenity_density, height=0.38, color='#B8C2D3', label='Amenity density')
    sig = c.q_fdr <= 0.05 if 'q_fdr' in c else pd.Series(False, index=c.index)
    for yi, r, s_ in zip(y, -c.rho, sig):
        ax.text(r + (0.02 if r >= 0 else -0.02), yi + 0.2, f'{r:.2f}{"*" if s_ else ""}', va='center',
                ha='left' if r >= 0 else 'right', fontsize=16, color=INK)
    ax.set_yticks(y); ax.set_yticklabels([f'{l} (n={n})' for l, n in zip(c.label, c.n)], fontsize=17)
    ax.axvline(0, color=INK2, lw=1); ax.set_xlim(-1, 1)
    ax.set_xlabel('Spearman correlation (signs set so that positive = better access in better-off cities)')
    ax.legend(frameon=False, loc='lower right', fontsize=17)
    save(fig, 'correlations.png')
    KEY['correlations_median_min'] = c.set_index('label')[
        [x for x in ('n', 'rho', 'rho_partial', 'rho_partial_amenity', 'p_used', 'q_fdr', 'rho_amenity_density')
         if x in c]].round(4).to_dict('index')
    if 'rho_partial_amenity' in c:
        g = c[c.indicator.str.startswith('GHSL')]
        fig, ax = plt.subplots(figsize=(13, 7.5)); style(ax)
        x = np.arange(len(g))
        ax.bar(x - 0.2, -g.rho, width=0.38, color=BLUE, label='Correlation')
        ax.bar(x + 0.2, -g.rho_partial_amenity, width=0.38, color=ORANGE,
               label='At equal amenity density, size, density, completeness')
        ax.set_xticks(x); ax.set_xticklabels(g.label, rotation=20, ha='right', fontsize=17)
        ax.axhline(0, color=INK2, lw=1); ax.set_ylabel('Correlation with shorter walks')
        ax.legend(frameon=False, fontsize=16, loc='upper right')
        save(fig, 'beyond_density.png')


def fig_completeness():
    p = os.path.join(R, 'correlations_by_completeness.csv')
    if not os.path.exists(p):
        return
    c = pd.read_csv(p)
    c = c[(c.measure == 'median_min') & c.indicator.str.startswith('GHSL')]
    show = {
        'GHSL GDP per capita 2020': ('GDP per capita', BLUE), 'GHSL HDI 2020': ('HDI', ORANGE),
        'GHSL life expectancy 2020': ('Life expectancy', GREEN), 'GHSL share aged 65+ 2020': ('Share aged 65+', PINK)
    }
    fig, ax = plt.subplots(figsize=(13, 7.5)); style(ax)
    for ind, (lab, col) in show.items():
        d = c[c.indicator == ind].sort_values('min_completeness')
        ax.plot(d.min_completeness, -d.rho, marker='o', ms=11, lw=3, color=col, label=lab)
    ns = c[c.indicator == 'GHSL GDP per capita 2020'].sort_values('min_completeness')
    ax.set_xticks(ns.min_completeness)
    ax.set_xticklabels([f'≥ {t:g}\nn = {n}' for t, n in zip(ns.min_completeness, ns.n)])
    ax.set_ylim(0, 1); ax.set_ylabel('Correlation with shorter walks')
    ax.set_xlabel('OSM completeness of the cities, and number of cities')
    ax.legend(frameon=False, loc='lower right', fontsize=20)
    save(fig, 'completeness_effect.png')


def _curves(strategy, places=None):
    out = {}
    for f in glob.glob(os.path.join(R, 'Interventions', '*', 'strategy_steps.csv')):
        place = os.path.basename(os.path.dirname(f))
        if places is not None and place not in places:
            continue
        st = pd.read_csv(f)
        df = st[st.strategy == strategy].sort_values('step')
        if len(df) >= 2 and df.effort.notna().any():
            out[place] = df
    return out


def _on_grid(df, xs):
    reached = bool((df.lcc_frac >= 0.95).any())
    v = np.interp(xs, df.effort, df.lcc_frac)
    return np.where(xs <= df.effort.iloc[-1], v, df.lcc_frac.iloc[-1] if reached else np.nan)


def fig_effort(m):
    xs = np.linspace(0, 0.5, 201)
    inc = m.set_index('place').income
    fig, ax = plt.subplots(figsize=(13, 7.5)); style(ax)
    cur = _curves('connector')
    for g, col in INCOME:
        Y = np.array([_on_grid(df, xs) for p, df in cur.items() if inc.get(p) == g])
        if len(Y):
            ax.plot(xs, np.nanmedian(Y, 0), color=col, lw=3.5, label=f'{INCOME_LABEL[g]} ({len(Y)})')
            ax.fill_between(xs, np.nanpercentile(Y, 25, 0), np.nanpercentile(Y, 75, 0), color=col, alpha=0.13, lw=0)
    for r, lab in ((0.1, '+10%'), (0.25, '+25%'), (0.5, '+50%'), (1.0, '×2')):
        ax.axvline(r / (1 + r), color=GRID, lw=1.5)
        ax.text(r / (1 + r), 0.02, lab, color=INK2, fontsize=17, ha='center')
    ax.axhline(0.95, color=INK2, ls=':', lw=2)
    ax.set_xlabel('Effort: added ÷ (existing + added) amenities')
    ax.set_ylabel('Residents in the largest 15-min area')
    ax.set_ylim(0, 1.02); ax.legend(frameon=False, loc='lower right', fontsize=18)
    ax.set_title('Connector, every urban center ≥ 1 million', loc='left', fontsize=20)
    save(fig, 'connector_effort_by_income.png')

    sm = os.path.join(R, 'strategy_measures.csv')
    if os.path.exists(sm):
        t = pd.read_csv(sm)
        con = t[t.strategy == 'connector'].merge(m[['place', 'region', 'income']], on='place', how='left')
        con['added_pct'] = 100 * con.added_per_existing
        KEY['connector_cities'] = int(len(con))
        KEY['connector_reached'] = int(con.reached.sum())
        KEY['connector_added_pct_median_by_income'] = con.groupby('income').added_pct.median().round(1).to_dict()
        KEY['connector_added_pct_median'] = round(float(con.added_pct.median()), 1)
        order = con.groupby('region').added_pct.median().sort_values().index.tolist()
        data = [con[con.region == r].added_pct.dropna().clip(upper=400).values for r in order]
        fig, ax = plt.subplots(figsize=(13, 7.5)); style(ax, 'x')
        bp = horizontal_boxes(ax, data)
        for b in bp['boxes']:
            b.set(facecolor='#F2C29B', edgecolor=INK2)
        for med in bp['medians']:
            med.set(color=INK, lw=2.5)
        ax.set_yticks(range(1, len(order) + 1)); ax.set_yticklabels([f'{r} ({len(x)})' for r, x in zip(order, data)])
        ax.set_xlabel('Distance to minuteness: amenities to add, % of existing (connector)')
        save(fig, 'distance_to_minuteness_region.png')

        full = t.groupby('place').strategy.nunique()
        full = set(full[full == full.max()].index)
        cols = {'connector': BLUE, 'coverage': ORANGE, 'random': GOLD, 'worst': GREEN, 'cascade': PINK}
        fig, ax = plt.subplots(figsize=(13, 7.5)); style(ax)
        for s, col in cols.items():
            cur = _curves(s, full)
            Y = np.array([_on_grid(df, xs) for df in cur.values()])
            if len(Y):
                ax.plot(xs, np.nanmedian(Y, 0), color=col, lw=3.5, label=f'{s}')
        ax.axhline(0.95, color=INK2, ls=':', lw=2)
        ax.set_xlabel('Effort: added ÷ (existing + added) amenities')
        ax.set_ylabel('Residents in the largest 15-min area')
        ax.set_ylim(0, 1.02); ax.legend(frameon=False, loc='lower right', fontsize=18)
        ax.set_title(f'Median over the {len(full)} comparison cities', loc='left', fontsize=20)
        save(fig, 'strategy_curves.png')


def fig_robustness():
    p = os.path.join(R, 'sensitivity_rank_stability.csv')
    if not os.path.exists(p):
        return
    s = pd.read_csv(p)
    s = s[s.measure == 'median_min'].sort_values('rank_correlation_with_main')
    KEY['robustness_rank_corr_median'] = round(float(s.rank_correlation_with_main.median()), 3)
    KEY['robustness_rank_corr_min'] = s.iloc[0][['variant', 'rank_correlation_with_main']].to_dict()
    fig, ax = plt.subplots(figsize=(13, 9)); style(ax, 'x')
    y = np.arange(len(s))
    ax.barh(y, s.rank_correlation_with_main, color=BLUE, height=0.7)
    ax.set_yticks(y); ax.set_yticklabels(s.variant, fontsize=11)
    ax.set_xlim(0, 1); ax.axvline(0.9, color=ORANGE, ls='--', lw=2)
    ax.set_xlabel('Rank correlation of city ranking with the main setting')
    save(fig, 'robustness_settings.png')
    t = os.path.join(R, 'sensitivity_thinning.csv')
    if os.path.exists(t):
        th = pd.read_csv(t)
        KEY['thinning_rank_corr'] = th[th.measure == 'median_min'].set_index(
            'frac_deleted').rank_correlation_with_main.round(3).to_dict()


def main():
    os.makedirs(OUT, exist_ok=True)
    m = load()
    print(f"{len(m)} cities")
    for name, fn in (('key numbers', lambda: key_numbers(m)), ('world map', lambda: fig_world(m)),
                     ('t95', lambda: fig_t95(m)), ('regions', lambda: fig_region(m)),
                     ('percolation', lambda: fig_percolation(m)), ('size', lambda: fig_size(m)),
                     ('correlations', fig_correlations), ('completeness', fig_completeness),
                     ('effort', lambda: fig_effort(m)), ('robustness', fig_robustness)):
        try:
            fn()
        except Exception as e:
            print(f'  {name}: FAILED {type(e).__name__}: {e}')
    with open(os.path.join(OUT, 'key_numbers.json'), 'w') as f:
        json.dump(KEY, f, indent=1, default=str)
    print(f'The figures are in {OUT}/')


if __name__ == '__main__':
    main()
