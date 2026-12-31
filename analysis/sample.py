"""
sample.py - the cities, their needs, and the quality of the map (Appendix A and D, Fig. 7).

This script comes first, because it writes the city table that all other analyses read.

    build_base_table        one row per city: measures, facts from the GHSL database, amenities of every need
    quality_flags           does the completeness of the buildings say something about the amenities? Cities with few
                            amenities for their residents or for their mapped buildings get a quality flag
    missing_needs           which needs are missing in the incomplete cities (most often culture and community)
    controls_one_by_one     which control makes the partial correlations stronger than the simple ones
    health_facilities       OpenStreetMap against a public list of health facilities in sub-Saharan Africa
                            (Maina et al. 2019), if the list is there

    python analysis/sample.py                                        # writes base_table.csv and quality_flags.csv
    python analysis/sample.py --health-list health_facilities_ssa.xlsx
"""
import argparse
import glob
import json
import os
from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import INCOME_ORDER, MAIN_COMPLETENESS, STUDY_DIR, out_path, say, write_summary
import correlations as cr
import minuteness as mn

METRICS = os.path.join(mn.RESULTS, 'city_metrics.csv')
CONTROL_COLUMNS = {'size': 'log_residents', 'density': 'log_density', 'completeness': 'osm_completeness'}
BINS = [0, 0.1, 0.2, 0.35, 0.5, 0.7, np.inf]      # bands of the completeness
BIN_LABELS = ['<0.1', '0.1-0.2', '0.2-0.35', '0.35-0.5', '0.5-0.7', '>=0.7']
COLORS = {'High income': '#2A6FDB', 'Upper Middle': '#1B9E77', 'Lower Middle': '#E8762C', 'Low income': '#B5527A'}


def spearman(x, y):
    """Rank correlation and number of cities, for columns with missing values."""
    x, y = pd.to_numeric(x, errors='coerce'), pd.to_numeric(y, errors='coerce')
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 8:
        return np.nan, int(ok.sum())
    return float(spearmanr(x[ok], y[ok])[0]), int(ok.sum())


def indicators_in(tab):
    """The GHSL indicators of a table."""
    return [c for c in cr.GHSL_INDICATORS if c in tab.columns]


def short_name(ind):
    """Name of an indicator without the source and the year."""
    return ind.replace('GHSL ', '').replace(' 2020', '').replace(' 2023', '')


# ---------------------------------------------------------------------------------------------------------------
# The city table
# ---------------------------------------------------------------------------------------------------------------
def count_groups_in_city(path):
    """Number of amenities of every group of tags. Only the small arrays of the city file are read, so this is
    fast."""
    try:
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(str(f['meta']))
            groups = [str(x) for x in f['groups']]
            fg, fp, fn = f['feat_group'], f['feat_ptr'], f['feat_nodes']
            inside = f['inside_main']
    except Exception as e:                         # an unreadable file should not stop the batch
        return {'place': os.path.basename(path)[:-4], 'error': str(e)}
    fg = np.asarray(fg, int)
    row = {'place': meta.get('place', os.path.basename(path)[:-4]), 'uc_id': meta.get('uc_id')}
    if fg.size:
        first = np.asarray(fn)[np.asarray(fp)[:fg.size]]
        ins = np.asarray(inside, bool)[first]
        n_in = np.bincount(fg[ins], minlength=len(groups))
        n_ext = np.bincount(fg, minlength=len(groups))
    else:
        n_in = n_ext = np.zeros(len(groups), int)
    for g, a, b in zip(groups, n_in, n_ext):
        row[f'n_in:{g}'] = int(a)          # inside the study area
        row[f'n_ext:{g}'] = int(b)         # anywhere in the download (study area + 2 km)
    return row


def group_counts(processed=mn.PROCESSED, workers=8, overwrite=False):
    """count_groups_in_city() for all cities. The table is stored and used again; delete it after adding cities."""
    path = out_path('amenity_group_counts.csv')
    if os.path.exists(path) and not overwrite:
        return pd.read_csv(path)
    files = sorted(glob.glob(os.path.join(glob.escape(processed), '*.npz')))
    print(f'counting amenities in {len(files):,} processed cities ...')
    if workers > 1:
        with Pool(workers) as pool:
            rows = list(pool.imap_unordered(count_groups_in_city, files, chunksize=20))
    else:
        rows = [count_groups_in_city(f) for f in files]
    df = pd.DataFrame(rows)
    num = [c for c in df.columns if c.startswith('n_')]
    df[num] = df[num].fillna(0).astype(int)
    df.to_csv(path, index=False)
    bad = df['error'].notna().sum() if 'error' in df else 0
    print(f'  -> {path}' + (f' ({bad} unreadable files)' if bad else ''))
    return df


def build_base_table(metrics_csv=METRICS, processed=mn.PROCESSED, workers=8):
    """All measured cities with the main settings."""
    m = pd.read_csv(metrics_csv)
    m = m[m.variant == 'main'].copy()
    m = cr.add_catalogue(m)
    gc = group_counts(processed, workers).drop(columns=['uc_id', 'error'], errors='ignore')
    m = m.merge(gc, on='place', how='left')
    for c, gs in mn.MAIN_CLASSES.items():
        m[f'need:{c}'] = sum(m.get(f'n_in:{g}', 0) for g in gs)
    needs = [f'need:{c}' for c in mn.MAIN_CLASSES]
    m['amenities'] = m[needs].sum(axis=1)
    m['residents'] = pd.to_numeric(m['weight_total'], errors='coerce').where(m['weight_kind'] == 'residents')
    m['amen_per_10k'] = m['amenities'] / m['residents'] * 1e4
    for c in mn.MAIN_CLASSES:
        m[f'per10k:{c}'] = m[f'need:{c}'] / m['residents'] * 1e4
    bkm2 = pd.to_numeric(m['osm_building_km2'], errors='coerce') if 'osm_building_km2' in m else pd.Series(
        np.nan, m.index)
    m['amen_per_bldg_km2'] = m['amenities'] / bkm2.where(bkm2 > 0)     # amenities per km2 of mapped buildings
    m['completeness_bin'] = pd.cut(m['osm_completeness'], BINS, labels=BIN_LABELS, right=False)
    m['n_missing'] = m['missing_classes'].fillna('').astype(str).map(lambda s: len([x for x in s.split('; ') if x]))
    return m


# ---------------------------------------------------------------------------------------------------------------
# Quality flags
# ---------------------------------------------------------------------------------------------------------------
def quality_flags(m, low_q=0.10, ratio_frac=0.25):
    """Two flags within the income group of a city: amenities per resident in the lowest tenth, and amenities per
    km2 of mapped buildings below a quarter of the median. The second one finds cities whose buildings were traced
    from satellite images while nobody mapped the amenities."""
    say('', '## Completeness of the buildings against the mapping of amenities')
    m = m[m.income.isin(INCOME_ORDER)]
    # amenities per 10,000 residents by completeness, within every income group
    rows = []
    for inc in INCOME_ORDER:
        d = m[m.income == inc]
        for b in BIN_LABELS:
            e = d[d.completeness_bin == b]
            rows.append(dict(income=inc, completeness=b, cities=len(e),
                             amen_per_10k=e.amen_per_10k.median(),
                             **{f'{c}_per_10k': e[f'per10k:{c}'].median() for c in mn.MAIN_CLASSES}))
    bins = pd.DataFrame(rows)
    bins.to_csv(out_path('amenities_by_completeness.csv'), index=False)
    # rank correlation of the completeness with the amenities per resident
    rows = []
    for inc in INCOME_ORDER:
        d = m[m.income == inc]
        r, n = spearman(d.osm_completeness, d.amen_per_10k)
        row = dict(income=inc, cities=n, rho_total=r)
        for c in mn.MAIN_CLASSES:
            row[f'rho:{c}'] = spearman(d.osm_completeness, d[f'per10k:{c}'])[0]
        rows.append(row)
    rho = pd.DataFrame(rows)
    rho.to_csv(out_path('completeness_and_amenities.csv'), index=False)
    say('Spearman rho, completeness vs amenities per 10k residents (within income group):')
    for _, r in rho.iterrows():
        say(f"  {r.income:<13} n={r.cities:<5} rho={r.rho_total:+.2f}")
    plot_amenities_by_completeness(bins)
    # the flags
    main = m[(m.complete.astype(bool)) & (m.osm_completeness >= MAIN_COMPLETENESS)].copy()
    q = main.groupby('income').amen_per_10k.quantile(low_q)
    med_ratio = main.groupby('income').amen_per_bldg_km2.median()
    main['flag_low_amenities'] = main.amen_per_10k < main.income.map(q)
    main['flag_buildings_without_amenities'] = main.amen_per_bldg_km2 < ratio_frac * main.income.map(med_ratio)
    main['flagged'] = main.flag_low_amenities | main.flag_buildings_without_amenities
    cols = ['place', 'income', 'sdg_region', 'residents', 'osm_completeness', 'amenities', 'amen_per_10k',
            'amen_per_bldg_km2', 'median_min', 'largest_cluster', 'flag_low_amenities',
            'flag_buildings_without_amenities']
    flagged = main[main.flagged].sort_values(['income', 'amen_per_10k'])[cols]
    flagged.to_csv(out_path('quality_flags.csv'), index=False)
    say(f'Quality flags in the {len(main):,} cities with all needs and a completeness of at least '
        f'{MAIN_COMPLETENESS}:')
    for inc in INCOME_ORDER:
        d = main[main.income == inc]
        say(f"  {inc:<13} buildings without amenities {int(d.flag_buildings_without_amenities.sum()):>4}   "
            f"lowest amenities {int(d.flag_low_amenities.sum()):>4}   of {len(d):,}")
    # the correlations without the flagged cities
    tab = cr.city_table(METRICS, variant='main', min_completeness=MAIN_COMPLETENESS)
    tab = tab.merge(main[['place', 'flagged', 'amen_per_bldg_km2']], on='place', how='left')
    ratio_ok = tab.amen_per_bldg_km2 >= tab.income.map(med_ratio)
    sets = {'main sample': tab, 'without flagged cities': tab[tab.flagged != True],
            'only amenity-rich mapping (ratio >= group median) and completeness >= 0.35':
                tab[ratio_ok & (tab.osm_completeness >= 0.35)]}
    rows = []
    for name, d in sets.items():
        for ind in indicators_in(d):
            for meas in ('median_min', 'largest_cluster'):
                r, n = spearman(d[ind], d[meas])
                ok = d[[ind, meas] + list(CONTROL_COLUMNS.values())].apply(pd.to_numeric, errors='coerce').dropna()
                rp = cr.partial_spearman(ok[ind], ok[meas], ok[list(CONTROL_COLUMNS.values())].to_numpy())[0] \
                    if len(ok) > 10 else np.nan
                rows.append(dict(sample=name, indicator=short_name(ind), measure=meas, n=n, rho=r, rho_partial=rp))
    st = pd.DataFrame(rows)
    st.to_csv(out_path('correlations_without_flagged.csv'), index=False)
    say('Correlation with median minuteness. Columns: main sample | without any flagged city | only cities with '
        'amenities per building area >= their group median and completeness >= 0.35:')
    piv = st[st.measure == 'median_min'].pivot_table(index='indicator', columns='sample', values='rho')
    piv = piv[[c for c in sets if c in piv.columns]]
    ns = st[st.measure == 'median_min'].groupby('sample').n.max()
    for ind, r in piv.iterrows():
        say(f"  {ind:<32} " + '  '.join(f'{v:+.2f}' for v in r.to_numpy()))
    say('  cities: ' + '  '.join(f'{ns.get(s, 0):,}' for s in piv.columns))
    return flagged


def plot_amenities_by_completeness(bins):
    """Amenities per resident against the completeness of the buildings, by income group."""
    if not (bins.cities >= 5).any():                 # only groups of at least five cities are shown
        return
    fig, ax = plt.subplots(figsize=(11, 6.5))
    x = np.arange(len(BIN_LABELS))
    for inc in INCOME_ORDER:
        d = bins[bins.income == inc].set_index('completeness').reindex(BIN_LABELS)
        ok = d.cities.fillna(0) >= 5
        ax.plot(x[ok.to_numpy()], d.amen_per_10k[ok], marker='o', lw=3, ms=9, color=COLORS[inc], label=inc)
    ax.set_xticks(x)
    ax.set_xticklabels(BIN_LABELS)
    ax.set_xlabel('OSM completeness (building area / GHSL built-up area)')
    ax.set_ylabel('Median amenities per 10,000 residents')
    ax.set_yscale('log')
    ax.legend(frameon=False)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path('amenities_by_completeness.png'), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------
# Missing needs
# ---------------------------------------------------------------------------------------------------------------
def missing_needs(m):
    """How many cities lack each need, and whether the results change when culture and community is left out."""
    say('', '## Cities without an amenity of some need')
    say('Tag groups: ' + '; '.join(f"{g} = {mn.GROUPS[g]}" for g in mn.MAIN_CLASSES['Culture & community']))
    miss = m.missing_classes.fillna('').astype(str)
    rows = [dict(need=c, cities_missing=int(miss.str.contains(c, regex=False).sum())) for c in mn.MAIN_CLASSES]
    need_tab = pd.DataFrame(rows).sort_values('cities_missing', ascending=False)
    say(f'Cities measured: {len(m):,}; complete: {int(m.complete.astype(bool).sum()):,}')
    say('Cities missing each need (no amenity of that need within the study area + 2 km):')
    for _, r in need_tab.iterrows():
        say(f'  {r.need:<24} {r.cities_missing:,}')
    say('Cities by number of missing needs: ' +
        ', '.join(f'{k}: {v:,}' for k, v in m.n_missing.value_counts().sort_index().items()))
    cul = miss.str.contains('Culture & community', regex=False)
    m = m.assign(missing_culture=cul)
    by_inc = pd.crosstab(m.income, m.missing_culture, normalize='index').rename(
        columns={True: 'share_missing_culture', False: 'share_with_culture'})
    by_bin = pd.crosstab(m.completeness_bin, m.missing_culture, normalize='index').rename(
        columns={True: 'share_missing_culture', False: 'share_with_culture'})
    by_inc.to_csv(out_path('missing_culture_by_income.csv'))
    by_bin.to_csv(out_path('missing_culture_by_completeness.csv'))
    say('Share of cities missing Culture & community, by completeness:')
    for b, r in by_bin.iterrows():
        say(f"  {b:<9} {r.get('share_missing_culture', 0):.0%}")
    say('... and by income group:')
    for inc in INCOME_ORDER:
        if inc in by_inc.index:
            say(f"  {inc:<13} {by_inc.loc[inc].get('share_missing_culture', 0):.0%}")
    # which groups of culture and community exist at all, and would places of worship fill the gap?
    gcols = {g: f'n_ext:{g}' for g in mn.MAIN_CLASSES['Culture & community'] + ['worship', 'eating', 'university']}
    rows = []
    for g, col in gcols.items():
        if col in m:
            rows.append(dict(
                group=g, share_cities_with_any=(m[col] > 0).mean(),
                share_of_culture_missing_cities_with_any=(m.loc[cul, col] > 0).mean() if cul.any() else np.nan))
    grp = pd.DataFrame(rows)
    grp.to_csv(out_path('culture_groups.csv'), index=False)
    say('Share of cities with at least one amenity of each group (all cities | cities missing Culture & community):')
    for _, r in grp.iterrows():
        say(f"  {r.group:<13} {r.share_cities_with_any:.0%} | {r.share_of_culture_missing_cities_with_any:.0%}")
    # the results with six needs, which more cities have
    res = [variant_summary('main (all 7 needs)', 'main', max_missing=0)]
    res.append(variant_summary('without Culture & community (6 needs)', 'basket=without:Culture & community',
                                max_missing=0))
    res.append(variant_summary('any 6 of 7 needs', 'agg=6of7', max_missing=1))
    res = [r for r in res if r is not None]
    summ = pd.concat([r[0] for r in res], ignore_index=True)
    corr = pd.concat([r[1] for r in res], ignore_index=True)
    summ.to_csv(out_path('six_needs_by_income.csv'), index=False)
    corr.to_csv(out_path('six_needs_correlations.csv'), index=False)
    say('Secondary analyses (completeness >= 0.2): cities and median-city largest-area share by income group:')
    for name, d in summ.groupby('analysis', sort=False):
        say(f"  {name:<40} n={int(d.cities.sum()):,}  " +
            '  '.join(f"{r.income.split()[0]} {r.largest_cluster:.2f}" for _, r in d.iterrows()))
    say('... and rho of median minuteness with GHSL indicators. Columns: all 7 needs | without Culture & community '
        '| any 6 of 7:')
    piv = corr.pivot_table(index='indicator', columns='analysis', values='rho', sort=False)
    for ind, r in piv.iterrows():
        say(f"  {ind:<32} " + '  '.join(f'{v:+.2f}' for v in r.to_numpy()))
    return dict(needs=need_tab, by_income=by_inc, by_completeness=by_bin, groups=grp, secondary=summ, corr=corr)


def variant_summary(name, variant, max_missing=0):
    """Medians by income group and correlations for another definition of the measures."""
    if variant not in set(pd.read_csv(METRICS, usecols=['variant']).variant):
        print(f'  variant {variant!r} not in {METRICS}: skipped')
        return None
    tab = cr.city_table(METRICS, variant=variant, complete_only=False, min_completeness=MAIN_COMPLETENESS)
    nm = tab.missing_classes.fillna('').astype(str).map(lambda s: len([x for x in s.split('; ') if x]))
    tab = tab[nm <= max_missing]
    tab = tab[tab.income.isin(INCOME_ORDER)]
    med = tab.groupby('income')[['coverage', 'largest_cluster', 'median_min', 't_target_min']].median()
    med['cities'] = tab.income.value_counts()
    med['share_t95_le_15'] = tab.groupby('income').t_target_min.apply(lambda s: (s <= 15).mean())
    med = med.reindex(INCOME_ORDER).reset_index().rename(columns={'index': 'income'})
    med.insert(0, 'analysis', name)
    rows = []
    for ind in indicators_in(tab):
        r, n = spearman(tab[ind], tab['median_min'])
        ok = tab[[ind, 'median_min'] + list(CONTROL_COLUMNS.values())].apply(pd.to_numeric, errors='coerce').dropna()
        rp = cr.partial_spearman(ok[ind], ok['median_min'], ok[list(CONTROL_COLUMNS.values())].to_numpy())[0] \
            if len(ok) > 10 else np.nan
        rows.append(dict(analysis=name, indicator=short_name(ind), n=n, rho=r, rho_partial=rp))
    return med, pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------
# The controls, one at a time
# ---------------------------------------------------------------------------------------------------------------
def controls_one_by_one(m, measures=('median_min', 'largest_cluster')):
    """A control makes a correlation stronger when it goes together with longer walks and with poorer cities."""
    say('', '## Partial correlations with one control at a time')
    tab = cr.city_table(METRICS, variant='main', min_completeness=MAIN_COMPLETENESS)
    ctrl = dict(CONTROL_COLUMNS, amenity_density='log_amenity_density')
    rows = []
    for meas in measures:
        for ind in indicators_in(tab):
            d = tab[[ind, meas] + list(ctrl.values())].apply(pd.to_numeric, errors='coerce')
            d = d.replace([np.inf, -np.inf], np.nan).dropna()
            if len(d) < 30:
                continue
            x, y = d[ind], d[meas]
            row = dict(measure=meas, indicator=short_name(ind), n=len(d), raw=spearman(x, y)[0])
            for k, c in ctrl.items():
                row[f'only_{k}'] = cr.partial_spearman(x, y, d[[c]].to_numpy())[0]
                row[f'rho_{k}_with_indicator'] = spearman(d[c], x)[0]
                row[f'rho_{k}_with_measure'] = spearman(d[c], y)[0]
            row['size+density+completeness'] = cr.partial_spearman(
                x, y, d[list(CONTROL_COLUMNS.values())].to_numpy())[0]
            row['all_four'] = cr.partial_spearman(x, y, d[list(ctrl.values())].to_numpy())[0]
            single = {k: abs(row[f'only_{k}']) - abs(row['raw']) for k in CONTROL_COLUMNS}
            row['strengthens_most'] = max(single, key=single.get)
            rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        say('fewer than 30 cities, so no partial correlations')
        return None
    out.to_csv(out_path('controls_one_by_one.csv'), index=False)
    say('Median minuteness: raw rho -> with only size / only density / only completeness -> all three:')
    for _, r in out[out.measure == 'median_min'].iterrows():
        say(f"  {r.indicator:<32} {r.raw:+.2f} -> {r.only_size:+.2f} / {r.only_density:+.2f} / "
            f"{r.only_completeness:+.2f} -> {r['size+density+completeness']:+.2f}  (most: {r.strengthens_most})")
    say('Correlations of each control with minuteness: ' +
        ', '.join(f"{k} {out[out.measure == 'median_min'][f'rho_{k}_with_measure'].iloc[0]:+.2f}"
                  for k in CONTROL_COLUMNS))
    return out


# ---------------------------------------------------------------------------------------------------------------
# Health facilities in sub-Saharan Africa
# ---------------------------------------------------------------------------------------------------------------
def health_facilities(m, points_file, groups=('primary_care', 'hospital'), lon_col=None, lat_col=None):
    """Clinics, doctors and hospitals on the OpenStreetMap divided by the facilities of the list, for every city.
    Pharmacies and dentists are left out, because the list does not have them."""
    import geopandas as gpd
    say('', '## Health facilities in sub-Saharan Africa: OpenStreetMap against a public list')
    pts = pd.read_excel(points_file) if points_file.lower().endswith(('.xlsx', '.xls')) else pd.read_csv(points_file)
    low = {c.lower(): c for c in pts.columns}
    lon_col = lon_col or next((low[c] for c in ('long', 'lon', 'longitude', 'x') if c in low), None)
    lat_col = lat_col or next((low[c] for c in ('lat', 'latitude', 'y') if c in low), None)
    if lon_col is None or lat_col is None:
        raise KeyError(f'no longitude/latitude columns found in {points_file}: {list(pts.columns)}; '
                       f'pass lon_col= and lat_col=')
    pts = pts[[lon_col, lat_col]].apply(pd.to_numeric, errors='coerce').dropna()
    gp = gpd.GeoDataFrame(geometry=gpd.points_from_xy(pts[lon_col], pts[lat_col]), crs='EPSG:4326')
    xmin, ymin, xmax, ymax = gp.total_bounds
    polys = []
    for place in m.place:
        p = os.path.join(STUDY_DIR, f'{place}.pkl')
        if not os.path.exists(p):
            continue
        g = pd.read_pickle(p)
        g = g[g.role == 'main']
        if g.empty:
            continue
        b = g.total_bounds
        if b[2] < xmin or b[0] > xmax or b[3] < ymin or b[1] > ymax:
            continue
        polys.append(dict(place=place, geometry=g.geometry.iloc[0]))
    if not polys:
        say('  no study area overlaps the points')
        return None
    pg = gpd.GeoDataFrame(polys, crs='EPSG:4326')
    j = gpd.sjoin(gp, pg, predicate='within')
    ext = j.groupby('place').size().rename('external')
    d = m[m.place.isin(pg.place)].set_index('place')
    d['external'] = ext.reindex(d.index).fillna(0)
    d['osm'] = sum(d.get(f'n_in:{g}', 0) for g in groups)
    d = d[d.external >= 5]
    d['osm_per_external'] = d.osm / d.external
    d[['income', 'osm_completeness', 'osm', 'external', 'osm_per_external']].to_csv(
        out_path('health_facilities.csv'))
    r1, n1 = spearman(d.osm, d.external)
    r2, n2 = spearman(d.osm_completeness, d.osm_per_external)
    say(f'  cities with >= 5 listed facilities: {n1}; rho(OSM count, external count) = {r1:+.2f}',
        f'  rho(completeness, OSM/external) = {r2:+.2f}  (positive = the completeness score tracks amenity mapping)',
        '  median OSM/external by completeness bin: ' + ', '.join(f'{b} {v:.2f}' for b, v in d.groupby(
            'completeness_bin', observed=True).osm_per_external.median().items()))
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(d.osm_completeness, d.osm_per_external, s=18, alpha=0.6, color='#2A6FDB')
    ax.set_xlabel('OSM completeness score')
    ax.set_ylabel('OSM facilities / independent list')
    ax.set_yscale('log')
    ax.axhline(1, color='#999', lw=1)
    fig.tight_layout()
    fig.savefig(out_path('health_facilities.png'), dpi=150)
    plt.close(fig)
    # by band of completeness, for Nigeria and for the other countries
    d['nigeria'] = d.country == 'Nigeria'
    d['band'] = pd.cut(d.osm_completeness, [0, 0.1, 0.2, 0.35, 0.5, 1.01], right=False)
    g = d.groupby(['band', 'nigeria'], observed=True).osm_per_external.agg(['count', 'median'])
    g.to_csv(out_path('health_facilities_by_band.csv'))
    say('  median ratio by completeness band (cities):')
    for (band, nigeria), r in g.iterrows():
        say(f'    {str(band):<13} {"Nigeria" if nigeria else "other countries":<16} {r["median"]:.2f} '
            f'({int(r["count"])})')
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--health-list', default=None, help='file with the public health facilities (Maina et al. 2019)')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    m = build_base_table(workers=a.workers)
    m.to_csv(out_path('base_table.csv'), index=False)
    quality_flags(m)
    missing_needs(m)
    controls_one_by_one(m)
    if a.health_list:
        health_facilities(m, a.health_list)
    write_summary('sample')


if __name__ == '__main__':
    main()
