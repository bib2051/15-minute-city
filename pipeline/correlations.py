"""
correlations.py - rank correlations between the measures and socioeconomic indicators.

For every indicator and every measure:
    rho                      Spearman correlation across cities
    p_null                   p-value from the null model: (1 + number of random versions with |rho_null| >= |rho|)
                             / (1 + n)
    q_fdr                    p-value corrected for the number of tests (Benjamini and Hochberg)
    rho_partial, p_partial   the same correlation with residents, population density and completeness held fixed

The indicators of the paper are from the GHSL database (GHSL_INDICATORS). They have one value per urban center and
are matched by its number. Other indicators can be added as CSV files with one row per city name (load_indicators);
they are not used in the paper.

    import correlations as cr
    table = cr.correlate()                                   # Results/correlations.csv and a figure
    table = cr.correlate(null_kind='relocate')               # with the relocation null
"""
import os
import re
import unicodedata

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t as t_dist

INDICATORS = ['per capita', 'unemployment rate', 'internet access', 'traffic fatalities', 'Gini coefficient',
              'poverty rate', 'youth unemployment', 'pm10 conc', 'voter turnout', 'LOSI Index',
              'City Prosperity', 'Public Transport']
MEASURES = {'median_min': 'Median minuteness', 'largest_cluster': 'Share in largest 15-min area',
            'coverage': 'Share within 15 min', 't_target_min': 't95', 'fragmentation': 'Fragmentation',
            'connector_effort_to_target': 'Effort to 95% (connector)',
            'connector_share_at_+10%': 'Share after +10% amenities (connector)',
            'connector_auc_to_doubling': 'Area under effort curve (connector)'}
# Indicators of the GHSL Urban Centre Database. GDP per capita is the total GDP of the urban center (Kummu et al.)
# divided by its population of 2020. HDI, life expectancy and years of schooling are values of the province or
# state (Global Data Lab, Smits and Permanyer), so cities of the same province have the same value.
GHSL_SOCIO = 'GHS_UCDB_THEME_SOCIOECONOMIC_GLOBE_R2024A.gpkg'
GHSL_UCDB = 'GHS_UCDB_THEME_GHSL_GLOBE_R2024A.gpkg'
GHSL_INDICATORS = {
    'GHSL GDP per capita 2020': lambda s: s['SC_GDP_SUM_2020'] / s['GH_POP_TOT_2020'],
    'GHSL HDI 2020': lambda s: s['SC_SEC_HDI_2020'],
    'GHSL life expectancy 2020': lambda s: s['SC_SEC_LET_2020'],
    'GHSL mean years of schooling 2020': lambda s: s['SC_SEC_SYT_2020'],
    'GHSL share aged 65+ 2020': lambda s: s['SC_SEC_PCO_2020'],
    'GHSL share aged 0-14 2020': lambda s: s['SC_SEC_PCY_2020'],
    'GHSL fixed internet download speed 2023': lambda s: s['SC_CON_DSF_2023'],
}
NULL_FILES = {'labels': 'Results/null_metrics.csv', 'relocate': 'Results/null_metrics_relocate.csv',
              'relocate_pop': 'Results/null_metrics_relocate_pop.csv'}
CATALOGUE = 'Results/urban_centres.csv'          # written by urban_centres.build_catalogue
MIN_COMPLETENESS = None                          # smallest completeness of a city; run_pipeline.py sets it to 0.2
COMPLETENESS_LEVELS = (0.0, 0.25, 0.5, 0.75)     # the same correlations at each threshold
PRIMARY = ('median_min', 'largest_cluster')


def _clean(s):
    return s.astype(str).str.strip().str.title()


def load_indicators(data_dir='Data'):
    """Optional indicators by city name, from CSV files in data_dir. Not used in the paper."""
    specs = [('UN.csv', {'city': 'City'}), ('EGOV_DATA_2022.csv', {'City Name': 'City'}),
             ('Habitat.csv', {'Indicator Location': 'City', 'Value of the indicator': 'City Prosperity'}),
             ('Share.csv', {}), ('Public Transport.csv', {'City Name': 'City', 'city': 'City'})]
    out = None
    if not os.path.isdir(data_dir):
        return None
    for fname, ren in specs:
        p = os.path.join(data_dir, fname)
        if not os.path.exists(p):
            print(f"  (missing {p}, skipped)")
            continue
        df = pd.read_csv(p).rename(columns=ren)
        if 'City' not in df.columns:
            print(f"  ({fname} has no city column, skipped)")
            continue
        df['City'] = _clean(df['City'])
        keep = ['City'] + [c for c in INDICATORS if c in df.columns]
        df = df[keep].copy()
        for c in keep[1:]:
            if not pd.api.types.is_numeric_dtype(df[c]):     # text such as '12.5%'
                df[c] = pd.to_numeric(df[c].astype(str).str.replace('%', '', regex=False), errors='coerce')
        df = df.groupby('City', as_index=False).mean(numeric_only=True)
        out = df if out is None else out.merge(df[[c for c in df.columns if c == 'City' or c not in out.columns]],
                                               on='City', how='outer')
    return out


def _bh(p):
    """p-values corrected with the method of Benjamini and Hochberg."""
    p = np.asarray(p, float)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        pv = p[ok]
        o = np.argsort(pv)
        r = pv[o] * len(pv) / np.arange(1, len(pv) + 1)
        r = np.minimum.accumulate(r[::-1])[::-1]
        qq = np.empty_like(pv)
        qq[o] = np.minimum(r, 1)
        q[ok] = qq
    return q


def partial_spearman(x, y, Z):
    """Spearman correlation of x and y with the columns of Z held fixed (linear effect on the ranks removed)."""
    rk = lambda a: pd.Series(a).rank().to_numpy(float)
    Zr = np.column_stack([np.ones(len(x))] + [rk(z) for z in np.atleast_2d(np.asarray(Z, float).T)])
    ex = rk(x) - Zr @ np.linalg.lstsq(Zr, rk(x), rcond=None)[0]
    ey = rk(y) - Zr @ np.linalg.lstsq(Zr, rk(y), rcond=None)[0]
    r = float(np.corrcoef(ex, ey)[0, 1])
    df = len(x) - 2 - (Zr.shape[1] - 1)
    if df <= 0 or not np.isfinite(r) or abs(r) >= 1:
        return r, np.nan
    tt = r * np.sqrt(df / (1 - r * r))
    return r, float(2 * t_dist.sf(abs(tt), df))


def _read_table(path, columns=None):
    """A GHSL table from .gpkg (without the shapes), .csv or .xlsx. '-' means missing."""
    if path.lower().endswith('.gpkg'):
        import geopandas as gpd
        layer = None
        try:                                   # a file has several layers: take the one with these columns
            import pyogrio
            best = -1
            for name in pyogrio.list_layers(path)[:, 0]:
                if 'CENTROID' in str(name).upper():
                    continue
                fields = set(pyogrio.read_info(path, layer=name)['fields'])
                hit = len(fields & set(columns or []))
                if hit > best:
                    layer, best = name, hit
        except Exception:
            pass
        try:                                   # only these columns, because the file has about 550
            df = pd.DataFrame(gpd.read_file(path, layer=layer, columns=columns, ignore_geometry=True))
        except Exception:
            df = pd.DataFrame(gpd.read_file(path, layer=layer, ignore_geometry=True))
    elif path.lower().endswith('.csv'):
        df = pd.read_csv(path, low_memory=False)
    else:
        xl = pd.ExcelFile(path)
        df = xl.parse([sh for sh in xl.sheet_names if sh not in ('Description', 'Index')][0])
    if columns:
        df = df[[c for c in columns if c in df.columns]]
    return df


def load_ghsl_indicators(socio=None, ucdb=None):
    """One row per urban center with its number and the indicators, or None if the files are not there."""
    socio, ucdb = socio or GHSL_SOCIO, ucdb or GHSL_UCDB
    if not (socio and os.path.exists(socio)):
        return None
    need = ['ID_UC_G0', 'SC_GDP_SUM_2020', 'SC_SEC_HDI_2020', 'SC_SEC_LET_2020', 'SC_SEC_SYT_2020',
            'SC_SEC_PCO_2020', 'SC_SEC_PCY_2020', 'SC_CON_DSF_2023']
    s = _read_table(socio, need)
    if ucdb and os.path.exists(ucdb):
        s = s.merge(_read_table(ucdb, ['ID_UC_G0', 'GH_POP_TOT_2020']), on='ID_UC_G0', how='left')
    for c in s.columns:
        s[c] = pd.to_numeric(s[c], errors='coerce')
    out = pd.DataFrame({'uc_id': s['ID_UC_G0'].astype('Int64').astype(str)})
    for name, fn in GHSL_INDICATORS.items():
        try:
            out[name] = fn(s).to_numpy(float)
        except KeyError:
            pass
    return out


def add_catalogue(m, catalogue=None):
    """Adds the facts of the urban center (income group, world region, population, built-up area) and the
    completeness of the map, which is the building area in OpenStreetMap divided by the built-up area of the GHSL
    database."""
    catalogue = catalogue or CATALOGUE
    if not (catalogue and os.path.exists(catalogue)) or 'uc_id' not in m:
        return m
    cat = pd.read_csv(catalogue, keep_default_na=False, na_values=[''])
    cat['uc_id'] = pd.to_numeric(cat['uc_id'], errors='coerce').astype('Int64').astype(str)
    keep = [c for c in ('uc_id', 'income', 'sdg_region', 'pop', 'area_km2', 'builtup_m2', 'plausibility',
                        'named_city', 'capital') if c in cat]
    cat = cat[keep].rename(columns={'pop': 'ghsl_pop', 'area_km2': 'ghsl_area_km2'})
    m = m.copy()
    m['uc_id'] = pd.to_numeric(m['uc_id'], errors='coerce').astype('Int64').astype(str)
    m = m.merge(cat.drop_duplicates('uc_id'), on='uc_id', how='left')
    if 'osm_building_km2' in m and 'builtup_m2' in m:
        bu = pd.to_numeric(m['builtup_m2'], errors='coerce') / 1e6
        m['osm_completeness'] = pd.to_numeric(m['osm_building_km2'], errors='coerce') / bu.where(bu > 0)
    return m


def city_table(metrics_csv='Results/city_metrics.csv', variant='main', data_dir='Data', complete_only=True,
               ghsl_socio=None, ghsl_ucdb=None, min_completeness='config', catalogue=None):
    """One row per city with the measures and the indicators. min_completeness: smallest completeness of a city
    ('config' means MIN_COMPLETENESS, None keeps all cities)."""
    m = pd.read_csv(metrics_csv)
    m = m[m.variant == variant].copy()
    if 'boundary_ok' in m:          # False if another boundary was not found or not fully downloaded
        m = m[m.boundary_ok.astype(bool)]
    if complete_only and 'complete' in m:
        dropped = m.place[~m.complete.astype(bool)].tolist()
        if dropped:
            print(f"  {len(dropped)} cities miss a class and are left out: "
                  f"{dropped[:10]}{' ...' if len(dropped) > 10 else ''}")
        m = m[m.complete.astype(bool)]
    m = add_catalogue(m, catalogue)
    thr = MIN_COMPLETENESS if min_completeness == 'config' else min_completeness
    if thr is not None and 'osm_completeness' in m:
        m = m[m.osm_completeness >= thr]
    # name for matching the optional indicator files
    if 'named_city' in m and m['named_city'].fillna('').astype(str).str.len().gt(0).any():
        m['City'] = _clean(m['named_city'].fillna('').astype(str).str.split(',').str[0])
        m.loc[m['named_city'].fillna('').astype(str) == '', 'City'] = np.nan
    else:
        m['City'] = _clean(m['city'])
        dup = m.City[m.City.duplicated(keep=False)].unique().tolist()
        if dup:
            print(f"  city names shared by two places, left out to avoid wrong matches: {dup}")
            m = m[~m.City.isin(dup)]
    m['log_residents'] = np.log(m['weight_total'].where(m['weight_kind'] == 'residents'))
    m['log_density'] = np.log(m['pop_density_km2'])
    m['log_amenity_density'] = np.log(pd.to_numeric(m['amenity_density_km2'], errors='coerce').where(lambda x: x > 0))
    sp = os.path.join(os.path.dirname(metrics_csv) or '.', 'strategy_measures.csv')
    if variant == 'main' and os.path.exists(sp):             # add the measures of the connector runs
        st = pd.read_csv(sp)
        st = st[st.strategy == 'connector'].set_index('place')
        for c in ('effort_to_target', 'share_at_+10%', 'auc_to_doubling'):
            if c in st:
                m['connector_' + c] = m.place.map(st[c])
    ind = load_indicators(data_dir)
    if ind is not None:
        m = m.merge(ind, on='City', how='left')
    gh = load_ghsl_indicators(ghsl_socio or GHSL_SOCIO, ghsl_ucdb or GHSL_UCDB)
    if gh is not None and 'uc_id' in m.columns:
        m['uc_id'] = pd.to_numeric(m['uc_id'], errors='coerce').astype('Int64').astype(str)
        m = m.merge(gh, on='uc_id', how='left')
        m = _one_city_per_urban_centre(m, [c for c in GHSL_INDICATORS if c in m.columns])
    return m


def _one_city_per_urban_centre(m, cols):
    """Several cities can lie in the same urban center, for example Guangzhou, Dongguan and Shenzhen. Only one of
    them keeps the indicators (the one that gives the urban center its name, or the largest one), so no value
    counts twice."""
    if not cols:
        return m
    ok = m['uc_id'].notna() & (m['uc_id'] != '<NA>')
    shared = m[ok & m['uc_id'].duplicated(keep=False)]
    if shared.empty:
        return m
    norm = lambda x: re.sub(r'[^a-z]', '',
                            unicodedata.normalize('NFKD', str(x)).encode('ascii', 'ignore').decode().lower())
    named = [int(bool(norm(c)) and norm(c) in norm(u)) for c, u in
             zip(shared['City'], shared['uc_name'] if 'uc_name' in shared else [''] * len(shared))]
    order = shared.assign(_named=named, _w=pd.to_numeric(shared.get('weight_total'), errors='coerce'))
    keep = order.sort_values(['_named', '_w'], ascending=False).groupby('uc_id').head(1).index
    drop = shared.index.difference(keep)
    m.loc[drop, cols] = np.nan
    groups = shared.groupby('uc_id')['place'].apply(list).tolist()
    print(f"  shared urban centers {groups}: GHSL indicators kept for {m.loc[keep, 'place'].tolist()} only")
    return m


def indicator_list(tab):
    return [c for c in INDICATORS + list(GHSL_INDICATORS) if c in tab.columns]


def correlate(metrics_csv='Results/city_metrics.csv', null_kind='labels', variant='main',
              data_dir='Data', measures=None, controls=('log_residents', 'log_density'), out_dir='Results',
              plot=True, null_csv=None, save=True, min_completeness='config', control_completeness=True):
    """null_kind: 'labels', 'relocate' or 'relocate_pop' (see minuteness.null_model). The null models exist only
    for the main settings.
    p_null      (1 + number of random versions with |rho_null| >= |rho|) / (1 + n); needs about 100 random versions
    p_null_z    from z = (rho - mean of rho_null) / standard deviation of rho_null; works with 20 random versions
    p_used      p_null with at least 99 random versions, otherwise p_null_z, otherwise the usual p-value"""
    measures = list(measures or MEASURES)
    tab = city_table(metrics_csv, variant, data_dir, min_completeness=min_completeness)
    controls = list(controls)
    if control_completeness and 'osm_completeness' in tab and tab['osm_completeness'].notna().sum() >= 8:
        controls.append('osm_completeness')
    null_csv = null_csv or NULL_FILES.get(null_kind)
    null = pd.read_csv(null_csv) if (variant == 'main' and null_csv and os.path.exists(null_csv)) else None
    rows = []
    for ind in indicator_list(tab):
        for meas in measures:
            if meas not in tab:
                continue
            sub = tab.dropna(subset=[ind, meas, 'amenity_density_km2'])
            sub = sub[np.isfinite(sub[meas])]
            n = len(sub)
            if n < 8:
                continue
            rho, p_par = spearmanr(sub[meas], sub[ind])
            rho_den, _ = spearmanr(sub['amenity_density_km2'], sub[ind])
            p_null, p_z, n_null, rho_null_mean, n_null_cities, rho_null_set = np.nan, np.nan, 0, np.nan, 0, np.nan
            if null is not None and meas in null:
                # not every city has a null model, so the real correlation is computed again for the cities that have
                # one (rho_null_set)
                piv = null[null.place.isin(sub.place)].pivot_table(index='iter', columns='place', values=meas)
                piv = piv.dropna(axis=1, thresh=min(20, len(piv))).dropna(axis=0, how='any')
                common = [p for p in sub.place if p in set(piv.columns)]
                if len(piv) and len(common) >= 8:
                    s2 = sub.set_index('place').loc[common]
                    rho_null_set = spearmanr(s2[meas], s2[ind])[0]
                    r0 = np.array([spearmanr(piv.loc[k, common], s2[ind])[0] for k in piv.index])
                    r0 = r0[np.isfinite(r0)]
                    n_null, n_null_cities = len(r0), len(common)
                    if n_null:
                        p_null = (1 + np.sum(np.abs(r0) >= abs(rho_null_set))) / (1 + n_null)
                        rho_null_mean = float(r0.mean())
                    if n_null >= 3 and r0.std(ddof=1) > 0:
                        from scipy.stats import norm
                        p_z = float(2 * norm.sf(abs(rho_null_set - r0.mean()) / r0.std(ddof=1)))
            ok = sub[list(controls)].notna().all(axis=1) & np.isfinite(sub[list(controls)]).all(axis=1)
            rp, pp = partial_spearman(sub.loc[ok, meas], sub.loc[ok, ind], sub.loc[ok, list(controls)].to_numpy()) \
                if ok.sum() >= 8 else (np.nan, np.nan)
            # does the measure say more than the density of the amenities?
            c2 = list(controls) + ['log_amenity_density']
            ok2 = ok & sub['log_amenity_density'].notna() & np.isfinite(sub['log_amenity_density'])
            rp2, pp2 = partial_spearman(sub.loc[ok2, meas], sub.loc[ok2, ind], sub.loc[ok2, c2].to_numpy()) \
                if ok2.sum() >= 8 else (np.nan, np.nan)
            rows.append(dict(indicator=ind, measure=meas, n=n, rho=rho, p_param=p_par, p_null=p_null, p_null_z=p_z,
                             n_null=n_null, n_null_cities=n_null_cities, rho_null_set=rho_null_set,
                             rho_null_mean=rho_null_mean, rho_partial=rp, p_partial=pp,
                             n_partial=int(ok.sum()), controls='+'.join(controls), rho_partial_amenity=rp2,
                             p_partial_amenity=pp2, rho_amenity_density=rho_den))
    res = pd.DataFrame(rows)
    if len(res):
        emp = res.p_null.where(res.n_null >= 99)
        res['p_used'] = emp.fillna(res.p_null_z).fillna(res.p_param)
        res['q_fdr'] = _bh(res.p_used)
        res['primary'] = res.measure.isin(PRIMARY)
    if len(res):
        res.insert(0, 'variant', variant)
        res.insert(1, 'null', null_kind if null is not None else '')
        res.insert(2, 'min_completeness', MIN_COMPLETENESS if min_completeness == 'config' else min_completeness)
    if not save:
        return res
    os.makedirs(out_dir, exist_ok=True)
    tag = ('' if variant == 'main' else '_' + variant.replace('=', '-').replace(':', '-')) + \
          ('' if null_kind == 'labels' else f'_null-{null_kind}')
    res.to_csv(os.path.join(out_dir, f'correlations{tag}.csv'), index=False)
    if plot and len(res):
        plot_correlations(res, os.path.join(out_dir, f'correlations{tag}.png'))
    return res


def completeness_sensitivity(metrics_csv='Results/city_metrics.csv', levels=None, data_dir='Data',
                             measures=PRIMARY, null_kind='labels', out_dir='Results'):
    """The main correlations for the cities above several cutoffs of the completeness. If a result holds in well
    mapped cities, it does not come from missing data."""
    parts = []
    for lv in levels or COMPLETENESS_LEVELS:
        r = correlate(metrics_csv, null_kind=null_kind, data_dir=data_dir, measures=list(measures), plot=False,
                      save=False, min_completeness=lv)
        if r is not None and len(r):
            parts.append(r)
    if not parts:
        return None
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(os.path.join(out_dir, 'correlations_by_completeness.csv'), index=False)
    return out


def completeness_summary(metrics_csv='Results/city_metrics.csv', out_dir='Results', levels=(0.25, 0.5, 0.75)):
    """Completeness by income group and world region: the median, and the share of the urban centers and of the
    residents above several cutoffs."""
    m = pd.read_csv(metrics_csv)
    m = add_catalogue(m[m.variant == 'main'], None)
    if 'osm_completeness' not in m:
        return None
    rows = []
    for by in [c for c in ('income', 'sdg_region') if c in m]:
        for g, d in list(m.groupby(by)) + [('all', m)]:
            d = d[d.osm_completeness.notna()]
            if d.empty:
                continue
            w = pd.to_numeric(d.weight_total, errors='coerce').fillna(0)
            r = dict(grouping=by, group=g, cities=len(d), median_completeness=float(d.osm_completeness.median()))
            for lv in levels:
                above = d.osm_completeness >= lv
                r[f'share_cities_>={lv}'] = float(above.mean())
                r[f'share_residents_>={lv}'] = float(w[above].sum() / w.sum()) if w.sum() > 0 else np.nan
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(out_dir, 'osm_completeness_by_group.csv'), index=False)
    return out


def specification_curve(metrics_csv='Results/city_metrics.csv', data_dir='Data', measures=PRIMARY,
                        out_dir='Results', plot=True):
    """All correlations with all other settings of the measures. Shows whether a result depends on a single choice."""
    variants = pd.read_csv(metrics_csv, usecols=['variant']).variant.unique()
    parts = []
    for v in variants:
        r = correlate(metrics_csv, variant=v, data_dir=data_dir, measures=list(measures), plot=False, save=False)
        if r is not None and len(r):
            parts.append(r)
    if not parts:
        print("  specification curve: fewer than 8 cities with indicators in every setting yet; skipped")
        return None, None
    spec = pd.concat(parts, ignore_index=True)
    spec.to_csv(os.path.join(out_dir, 'specification_curve.csv'), index=False)
    summ = []
    for (ind, meas), d in spec.groupby(['indicator', 'measure']):
        main = d[d.variant == 'main']
        s0 = np.sign(main.rho.iloc[0]) if len(main) else np.sign(d.rho.median())
        summ.append(dict(indicator=ind, measure=meas, settings=len(d),
                         rho_main=float(main.rho.iloc[0]) if len(main) else np.nan,
                         rho_min=d.rho.min(), rho_median=d.rho.median(), rho_max=d.rho.max(),
                         share_same_sign=float((np.sign(d.rho) == s0).mean()),
                         share_same_sign_and_p05=float(((np.sign(d.rho) == s0) & (d.p_param < 0.05)).mean())))
    summ = pd.DataFrame(summ)
    summ.to_csv(os.path.join(out_dir, 'specification_summary.csv'), index=False)
    if plot and len(spec):
        _plot_spec(spec, os.path.join(out_dir, 'fig_specification_curve.png'), measures)
    return spec, summ


def _plot_spec(spec, path, measures):
    """Correlations with every indicator for all settings. Diamonds show the main setting, and open circles are not
    significant."""
    import matplotlib.pyplot as plt
    inds = list(dict.fromkeys(spec.indicator))
    fig, axes = plt.subplots(1, len(measures), figsize=(5.5 * len(measures), 0.42 * len(inds) + 1.6),
                             sharey=True, squeeze=False)
    for ax, meas in zip(axes[0], measures):
        d = spec[spec.measure == meas]
        for i, ind in enumerate(inds):
            e = d[d.indicator == ind]
            sig = e.p_param < 0.05
            ax.scatter(e.rho[~sig], np.full((~sig).sum(), i), s=14, facecolors='none', edgecolors='#8a8984', lw=0.8)
            ax.scatter(e.rho[sig], np.full(sig.sum(), i), s=14, color='#2a78d6', lw=0)
            mm = e[e.variant == 'main']
            if len(mm):
                ax.scatter(mm.rho, [i], marker='D', s=40, color='#eb6834', zorder=5)
        ax.axvline(0, color='#52514e', lw=1)
        ax.set_xlim(-1, 1)
        ax.set_yticks(range(len(inds)))
        ax.set_yticklabels(inds, fontsize=9)
        ax.set_xlabel('Spearman correlation')
        ax.set_title(MEASURES.get(meas, meas), loc='left', fontsize=11)
        for sdir in ('top', 'right'):
            ax.spines[sdir].set_visible(False)
    fig.text(0.01, 0.005, 'Each dot is one analysis setting (filled: p < 0.05); diamond: main setting',
             fontsize=8, color='#52514e')
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_correlations(res, path, measure='median_min'):
    """Bars with the correlations of one measure and the range of the null model."""
    import matplotlib.pyplot as plt
    d = res[res.measure == measure].copy()
    if d.empty:
        return
    d = d.reindex(d.rho.abs().sort_values().index)
    star = lambda q: '***' if q <= 0.01 else '**' if q <= 0.05 else '*' if q <= 0.1 else 'ns'
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(d) + 1.5))
    y = np.arange(len(d))
    ax.barh(y + 0.2, d.rho, height=0.38, color='#2a78d6', label=MEASURES.get(measure, measure))
    ax.barh(y - 0.2, d.rho_amenity_density, height=0.38, color='#c3c2b7', label='Amenity density')
    for yi, (r, q) in zip(y, zip(d.rho, d.q_fdr)):
        ax.text(r + (0.02 if r >= 0 else -0.02), yi + 0.2, f"{r:.2f} {star(q)}", va='center',
                ha='left' if r >= 0 else 'right', fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{i} (n={n})" for i, n in zip(d.indicator, d.n)], fontsize=9)
    ax.axvline(0, color='#52514e', lw=1)
    ax.set_xlim(-1, 1)
    ax.set_xlabel('Spearman rank correlation')
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc='lower right')
    fig.text(0.01, 0.005, 'Stars: FDR-adjusted p against the label-shuffle null  *** ≤0.01  ** ≤0.05  * ≤0.1',
             fontsize=8, color='#52514e')
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
