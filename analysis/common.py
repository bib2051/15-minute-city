"""
common.py - helpers that the analysis scripts share.

    the city table          one row per urban center, with the measures, the indicators and the main-sample flag
    statistics              rank correlations, partial correlations, bootstrap over countries
    stored placement runs   what a rule reaches with a given number of new amenities
    many cities             run one function over all cities in parallel and keep one small file per city

Importing this file also puts the pipeline/ folder on the Python path, so the scripts can import minuteness and
connector_sites directly.
"""
import argparse
import functools
import glob
import multiprocessing as mp
import os
import re
import sys
import time
import traceback
import unicodedata
import zlib

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import dijkstra
from scipy.stats import binomtest, rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
PIPELINE = os.path.join(os.path.dirname(HERE), 'pipeline')
for _folder in (PIPELINE, HERE):
    if _folder not in sys.path:
        sys.path.insert(0, _folder)

import connector_sites as cs    # noqa: E402  (needs the path above)
import correlations as cr       # noqa: E402
import minuteness as mn         # noqa: E402

# Folders. Every script is started from the folder that holds Processed/ and Results/.
R = 'Results'
PROCESSED = 'Processed'
STUDY_DIR = 'Study_areas'
OUT = os.path.join(R, 'analysis')
GHSL_SOCIO = 'GHS_UCDB_THEME_SOCIOECONOMIC_GLOBE_R2024A.gpkg'
GHSL_UCDB = 'GHS_UCDB_THEME_GHSL_GLOBE_R2024A.gpkg'

MINUTES = 15.0                  # target walking time
TARGET = 0.95                   # share of residents behind t95 and D95
SNAP_M = 200.0                  # an amenity is attached to the nearest intersection within this distance
MAIN_COMPLETENESS = 0.2         # completeness cutoff of the main sample
MIN_POP = 1e5                   # only urban centers with at least this many inhabitants in 2025
N_BOOT, SEED = 1000, 1

INCOME_ORDER = ['High income', 'Upper Middle', 'Lower Middle', 'Low income']
INCOME_SHORT = {'High income': 'H', 'Upper Middle': 'UM', 'Lower Middle': 'LM', 'Low income': 'L'}
RULES = ('connector', 'coverage', 'random', 'worst', 'cascade')
NEEDS = ('Food supply', 'Healthcare', 'Education & childcare', 'Transit', 'Green space', 'Culture & community',
         'Everyday services')

# Indicators of development from the GHSL database. HDI, life expectancy and schooling are values of the province or
# state (Global Data Lab), averaged over the urban center.
INDICATORS = {
    'GDP per capita': lambda s: s['SC_GDP_SUM_2020'] / s['GH_POP_TOT_2020'],
    'HDI': lambda s: s['SC_SEC_HDI_2020'],
    'life expectancy': lambda s: s['SC_SEC_LET_2020'],
    'years of schooling': lambda s: s['SC_SEC_SYT_2020'],
    'share aged 65+': lambda s: s['SC_SEC_PCO_2020'],
    'share aged 0-14': lambda s: s['SC_SEC_PCY_2020'],
    'internet speed': lambda s: s['SC_CON_DSF_2023'],
}
HEADLINE = ('HDI', 'GDP per capita')
CONTROLS = ['log_residents', 'log_density', 'osm_completeness']

_LINES = []                     # what say() has printed, for the summary file
_CACHE = {}


# ---------------------------------------------------------------------------------------------------------------
# Printing and files
# ---------------------------------------------------------------------------------------------------------------
def say(*lines):
    """Print a line and remember it for the summary file."""
    for line in lines:
        print(line, flush=True)
        _LINES.append(str(line))


def write_summary(name):
    """Results/analysis/summary_<name>.md: everything that say() has printed."""
    path = out_path(f'summary_{name}.md')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f'# {name}\n\n```\n' + '\n'.join(_LINES) + '\n```\n')
    print(f'\nWrote {path}', flush=True)


def out_path(name, sub=None):
    """Path of an output file in Results/analysis (or in a subfolder of it); the folder is made if needed."""
    d = os.path.join(OUT, sub) if sub else OUT
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)


def save_csv(df, path):
    """Write to a temporary file first, so that a stopped run never leaves half a table."""
    tmp = path + '.tmp'
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def safe_name(place):
    """A city name that is safe as a file name."""
    ascii_name = unicodedata.normalize('NFKD', place).encode('ascii', 'ignore').decode()
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', ascii_name)[:150]


def pct(x, nd=0):
    """A share as text in percent."""
    return 'n/a' if x is None or not np.isfinite(x) else f'{100 * x:.{nd}f}%'


def fmt(x, nd=1):
    """A number as text, with "never" for infinity."""
    if x is None or np.isnan(x):
        return 'n/a'
    return 'never' if np.isinf(x) else f'{x:.{nd}f}'


def to_bool(s):
    """A True/False column that was read from a CSV file (True, 1, 'True', 'yes'; missing counts as False)."""
    s = pd.Series(s)
    if s.dtype == bool:
        return s
    return s.map(lambda x: str(x).strip().lower() in ('true', '1', '1.0', 'yes'))


# ---------------------------------------------------------------------------------------------------------------
# The city table
# ---------------------------------------------------------------------------------------------------------------
def read_ghsl(path, columns):
    """Some columns of a GHSL table, from .gpkg, .xlsx or .csv."""
    if path.lower().endswith('.gpkg'):
        return cr._read_table(path, columns)
    if path.lower().endswith('.csv'):
        df = pd.read_csv(path, low_memory=False)
    else:
        xl = pd.ExcelFile(path)
        sheet = [s for s in xl.sheet_names if s not in ('Description', 'Index')][0]
        df = xl.parse(sheet, usecols=lambda c: c in columns)
    return df[[c for c in columns if c in df.columns]]


def ghsl_table(ghsl_csv=None, socio=GHSL_SOCIO, ucdb=GHSL_UCDB):
    """One row per urban center of the database: name, country, population in 2020 and 2025, and the indicators.

    ghsl_csv is a saved copy of this table, for a computer without the two GHSL files."""
    if 'ghsl' in _CACHE:
        return _CACHE['ghsl']
    if ghsl_csv:
        out = pd.read_csv(ghsl_csv)
        out['uc_id'] = pd.to_numeric(out['uc_id'], errors='coerce').astype('Int64')
        _CACHE['ghsl'] = out
        return out
    s = read_ghsl(socio, ['ID_UC_G0', 'SC_GDP_SUM_2020', 'SC_SEC_HDI_2020', 'SC_SEC_LET_2020', 'SC_SEC_SYT_2020',
                          'SC_SEC_PCO_2020', 'SC_SEC_PCY_2020', 'SC_CON_DSF_2023'])
    g = read_ghsl(ucdb, ['ID_UC_G0', 'GC_UCN_MAI_2025', 'GC_CNT_GAD_2025', 'GC_POP_TOT_2025', 'GH_POP_TOT_2020'])
    s = s.merge(g, on='ID_UC_G0', how='outer')
    for c in s.columns:
        if c not in ('GC_UCN_MAI_2025', 'GC_CNT_GAD_2025'):
            s[c] = pd.to_numeric(s[c], errors='coerce')        # '-' means missing in the GHSL files
    out = pd.DataFrame({'uc_id': s['ID_UC_G0'].astype('Int64'), 'ucdb_name': s.get('GC_UCN_MAI_2025'),
                        'ucdb_country': s.get('GC_CNT_GAD_2025'), 'pop_2025': s.get('GC_POP_TOT_2025'),
                        'pop_2020': s.get('GH_POP_TOT_2020')})
    for name, fn in INDICATORS.items():
        try:
            out[name] = fn(s).to_numpy(float)
        except KeyError:
            pass
    _CACHE['ghsl'] = out
    return out


def city_table(ghsl_csv=None):
    """Every measured city with its measures (main setting), indicators, controls and quality flags.

    in_scope   at least 100,000 inhabitants in 2025
    main       in scope, all seven needs present, and a completeness of at least 0.2
    flagged    has one of the two quality flags of sample.py

    The table needs base_table.csv and quality_flags.csv, which sample.py writes."""
    if 'm' in _CACHE:
        return _CACHE['m']
    m = pd.read_csv(os.path.join(OUT, 'base_table.csv'), low_memory=False)
    if 'variant' in m:
        m = m[m.variant == 'main'].copy()
    m['uc_id'] = pd.to_numeric(m['uc_id'], errors='coerce').astype('Int64')
    g = ghsl_table(ghsl_csv)
    m = m.merge(g.drop_duplicates('uc_id'), on='uc_id', how='left').drop_duplicates('place').reset_index(drop=True)
    for c in ('t_target_min', 'tau_c_min', 'largest_cluster', 'coverage', 'median_min', 'nodes_active',
              'weight_total', 'osm_completeness'):
        if c in m:
            m[c] = pd.to_numeric(m[c], errors='coerce')
    ok = to_bool(m['boundary_ok']) if 'boundary_ok' in m else True
    m['in_scope'] = pd.to_numeric(m['pop_2025'], errors='coerce') >= MIN_POP
    m['main'] = m['in_scope'] & to_bool(m['complete']) & (m['osm_completeness'] >= MAIN_COMPLETENESS) & ok
    m['flagged'] = False
    flags = os.path.join(OUT, 'quality_flags.csv')
    if os.path.exists(flags):
        f = pd.read_csv(flags)
        m['flagged'] = m.place.isin(set(f.place[f.flag_low_amenities | f.flag_buildings_without_amenities]))
    m['log_residents'] = np.log(m['weight_total'].where(m['weight_kind'] == 'residents'))
    m['log_density'] = np.log(pd.to_numeric(m['pop_density_km2'], errors='coerce'))
    m['log_amenity_density'] = np.log(pd.to_numeric(m['amenity_density_km2'], errors='coerce').where(lambda x: x > 0))
    m['pop'] = pd.to_numeric(m['ghsl_pop'], errors='coerce')
    _CACHE['m'] = m
    return m


def add_gap_and_islands(d):
    """Adds the median gap E and the island share I = C - P_inf at 15 minutes."""
    d = d.copy()
    d['E'] = np.log(d.median_min / MINUTES)
    d['I'] = d.coverage - d.largest_cluster
    return d


# ---------------------------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------------------------
def median(v):
    """Median that keeps +inf: a city that never reaches a target counts as farther than all others."""
    v = np.sort(np.asarray(v, float))
    return np.nan if not len(v) else float((v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2)


def quantile(v, q):
    """Quantile that allows infinite values."""
    v = np.sort(np.asarray(v, float))
    return np.nan if not len(v) else float(v[min(len(v) - 1, max(0, int(np.ceil(q * len(v))) - 1))])


def drop_missing(d, cols):
    """The rows of some columns without missing or infinite values."""
    return d[cols].replace([np.inf, -np.inf], np.nan).dropna()


def group_codes(groups):
    """Numbers 0, 1, 2 ... for the groups."""
    a = np.asarray(groups)
    return pd.factorize(a)[0] if np.issubdtype(a.dtype, np.integer) else pd.factorize(pd.Series(a).astype(str))[0]


def demean(a, codes):
    """Subtract the group mean (fixed effects) from every column of a."""
    k = codes.max() + 1
    cnt = np.bincount(codes, minlength=k).astype(float)
    if a.ndim == 1:
        return a - (np.bincount(codes, weights=a, minlength=k) / cnt)[codes]
    return np.column_stack([demean(a[:, j], codes) for j in range(a.shape[1])])


def rank_partial(x, y, Z=None, groups=None):
    """Spearman correlation of x and y.

    Z        columns that are held fixed: x, y and Z are ranked, and the linear effect of Z is removed
    groups   country of every city: the country means of the ranks are removed first (country fixed effects), so
             only the differences between cities of the same country count"""
    E = np.column_stack([rankdata(x), rankdata(y)])
    Z = None if Z is None or np.size(Z) == 0 else np.asarray(Z, float)
    X = np.column_stack([rankdata(z) for z in Z.T]) if Z is not None else np.zeros((len(E), 0))
    if groups is not None:
        c = group_codes(groups)
        E = demean(E, c)
        X = demean(X, c) if X.shape[1] else X
    else:
        E = E - E.mean(0)
        X = X - X.mean(0) if X.shape[1] else X
    if X.shape[1]:
        E = E - X @ np.linalg.lstsq(X, E, rcond=None)[0]
    den = np.sqrt((E ** 2).sum(0))
    return float((E[:, 0] * E[:, 1]).sum() / (den[0] * den[1])) if np.all(den > 1e-9) else np.nan


def partial_corr(table, a, b, controls=(), within=False):
    """rank_partial() for two columns of a table. Cities with a missing value are left out."""
    q = drop_missing(table, [a, b, 'country'] + list(controls))
    if len(q) < 10:
        return np.nan
    return rank_partial(q[a], q[b], q[list(controls)].to_numpy(float) if len(controls) else None,
                        q.country if within else None)


def country_draws(countries, n_boot=N_BOOT, seed=SEED):
    """Bootstrap over countries: draw countries with replacement and keep all their cities.

    Gives the row numbers of the cities and their cluster. A country that is drawn twice counts as two clusters."""
    codes = group_codes(countries)
    members = [np.flatnonzero(codes == k) for k in range(codes.max() + 1)]
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        pick = rng.integers(0, len(members), len(members))
        rows = np.concatenate([members[k] for k in pick])
        cluster = np.concatenate([np.full(len(members[k]), j) for j, k in enumerate(pick)])
        yield rows, cluster


def interval(values):
    """95% interval of a list of bootstrap values."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return (np.nan, np.nan) if len(v) < 20 else tuple(np.percentile(v, [2.5, 97.5]))


def median_interval(v, countries, n_boot=N_BOOT, seed=SEED):
    """95% interval of the median from the bootstrap over countries (infinite values allowed)."""
    v = np.asarray(v, float)
    if len(v) < 10 or n_boot <= 0:
        return np.nan, np.nan
    meds = np.array([median(v[rows]) for rows, _ in country_draws(np.asarray(countries), n_boot, seed)])
    return float(np.percentile(meds, 2.5, method='lower')), float(np.percentile(meds, 97.5, method='higher'))


def bootstrap(fn, table, n=N_BOOT, seed=SEED):
    """95% interval of fn(table) from the bootstrap over countries."""
    d = table.reset_index(drop=True)
    g = {c: i.to_numpy() for c, i in d.groupby('country').groups.items()}
    keys = list(g)
    if len(keys) < 5:
        return np.nan, np.nan
    rng, out = np.random.default_rng(seed), []
    for _ in range(n):
        pick = [g[k] for k in rng.choice(np.array(keys, dtype=object), len(keys))]
        q = d.iloc[np.concatenate(pick)].copy()
        q['country'] = np.repeat(np.arange(len(pick)), [len(i) for i in pick])
        try:
            v = fn(q)
        except Exception:
            continue
        if np.isfinite(v):
            out.append(v)
    return (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))) if len(out) >= 50 else (np.nan, np.nan)


def bootstrap_many(fn, table, n=N_BOOT, seed=SEED):
    """As bootstrap(), for a function that returns several numbers."""
    d = table.reset_index(drop=True)
    g = [i.to_numpy() for i in d.groupby('country').groups.values()]
    rng, out = np.random.default_rng(seed), []
    for _ in range(n):
        out.append(fn(d.iloc[np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))])]))
    return np.nanpercentile(np.array(out, float), [2.5, 97.5], axis=0)


def share_interval(flags, countries, n_boot=N_BOOT):
    """Share of True, with a 95% interval from the bootstrap over countries."""
    f = np.asarray(flags, float)
    if len(f) < 10:
        return float(f.mean()) if len(f) else np.nan, np.nan, np.nan
    b = [f[rows].mean() for rows, _ in country_draws(np.asarray(countries), n_boot, SEED)]
    return float(f.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def sign_test(win, lose):
    """Two-sided p-value for `win` against `lose` with equal chances."""
    return float(binomtest(int(win), int(win + lose)).pvalue) if win + lose else np.nan


def country_sign_test(diff, countries, eps=1e-12):
    """One vote per country: +1 if the first rule wins in more of its cities than it loses, -1 if it loses in more.
    Returns the numbers of votes (+, -, tied) and the two-sided p-value over the countries with a vote."""
    diff = np.asarray(diff, float)
    d = pd.DataFrame({'c': np.asarray(countries).astype(str), 'w': (diff > eps).astype(int),
                      'l': (diff < -eps).astype(int)})
    agg = d.groupby('c')[['w', 'l']].sum()
    v = np.sign(agg.w - agg.l)
    win, lose = int((v > 0).sum()), int((v < 0).sum())
    return win, lose, int((v == 0).sum()), sign_test(win, lose)


def group_table(d, cols, samples, n_boot=N_BOOT):
    """Median, quartiles and interval of the median for every column, sample and group (all cities, income groups,
    world regions). Infinite values are cities that never reach the target."""
    rows = []
    for sname, mask in samples.items():
        e = d[mask]
        for by in ('all', 'income', 'sdg_region'):
            if by == 'all':
                groups = [('all', e)]
            else:
                order = INCOME_ORDER if by == 'income' else sorted(e[by].dropna().unique())
                groups = [(g, e[e[by] == g]) for g in order]
            for grp, f in groups:
                for c in cols:
                    raw = f[c].to_numpy(float)
                    ok = ~np.isnan(raw)
                    v = raw[ok]
                    lo, hi = median_interval(v, f['country'].to_numpy()[ok], n_boot)
                    rows.append(dict(sample=sname, grouping=by, group=grp, measure=c, cities=int(len(v)),
                                     not_reached=int(np.isinf(v).sum()), median=median(v), q25=quantile(v, 0.25),
                                     q75=quantile(v, 0.75), median_lo=lo, median_hi=hi))
    return pd.DataFrame(rows)


def group_line(tab, sample, measure, percent=False):
    """One line of group_table(): the median of all cities and of every income group."""
    e = tab[(tab['sample'] == sample) & (tab.measure == measure) & tab.grouping.isin(['all', 'income'])]
    k, parts = 100 if percent else 1, []
    for g in ['all'] + INCOME_ORDER:
        r = e[e.group == g]
        if r.empty or r.cities.iloc[0] == 0:
            continue
        r = r.iloc[0]
        med = r['median']                     # r.median would be the method of the Series
        ci = '' if np.isnan(r.median_lo) else f' [{fmt(r.median_lo * k)}, {fmt(r.median_hi * k)}]'
        never = f', {int(r.not_reached)} never' if r.not_reached else ''
        parts.append(f'{INCOME_SHORT.get(g, g)} {fmt(med * k)}{"%" if percent and np.isfinite(med) else ""}'
                     f'{ci} (n={int(r.cities)}{never})')
    return '; '.join(parts)


# ---------------------------------------------------------------------------------------------------------------
# Curves and placement runs that the pipeline has stored
# ---------------------------------------------------------------------------------------------------------------
def load_curve(place):
    """Percolation curve of a city (walking time, largest area, coverage, susceptibility), or None."""
    f = os.path.join(R, 'curves', f'{place}.csv')
    if not os.path.exists(f):
        return None
    c = pd.read_csv(f)
    return c.sort_values('tau_min').reset_index(drop=True) if {'tau_min', 'P_inf'} <= set(c.columns) else None


def existing_amenities(place, steps):
    """Number of existing amenities behind a stored run."""
    f = os.path.join(R, 'Interventions', place, 'strategy_summary.csv')
    if os.path.exists(f):
        t = pd.read_csv(f)
        if 'existing_amenities' in t and t.existing_amenities.notna().any():
            return float(t.existing_amenities.dropna().iloc[0])
    e = steps[steps.effort.notna() & (steps.effort > 0)] if 'effort' in steps else steps.iloc[:0]
    if len(e):                                # from the definition of the effort f = added / (existing + added)
        r = e.iloc[-1]
        return float(round(r.services_cum * (1 - r.effort) / r.effort))
    return np.nan


def stored_runs():
    """{city: (steps of all its rules, number of existing amenities)} for every city with a placement run."""
    if 'runs' in _CACHE:
        return _CACHE['runs']
    out = {}
    for f in sorted(glob.glob(os.path.join(R, 'Interventions', '*', 'strategy_steps.csv'))):
        place = os.path.basename(os.path.dirname(f))
        s = pd.read_csv(f)
        if 'strategy' not in s or s.empty:
            continue
        con = s[s.strategy == 'connector'].sort_values('step')
        out[place] = (s, existing_amenities(place, con if len(con) else s))
    _CACHE['runs'] = out
    return out


def rule_steps(place, rule):
    """Steps of one rule in one city and the number of existing amenities."""
    s, existing = stored_runs().get(place, (None, np.nan))
    if s is None:
        return None, existing
    df = s[s.strategy == rule].sort_values('step')
    return (df if len(df) else None), existing


def at_budget(df, existing, b, target=TARGET):
    """Largest area, coverage and used amenities after adding at most b x existing amenities.

    The state after the last site that still fits the budget counts. A run that reached the target earlier keeps its
    final values, and a run that stopped earlier for another reason (the time limit) gives NaN."""
    if df is None or not len(df) or not (np.isfinite(existing) and existing > 0):
        return np.nan, np.nan, np.nan
    a = df.services_cum.to_numpy(float)
    y = df.lcc_frac.to_numpy(float)
    c = df.coverage_frac.to_numpy(float) if 'coverage_frac' in df else np.full(len(df), np.nan)
    lim = b * existing
    if a[-1] < lim - 1e-9 and y[-1] < target - 1e-12:
        return np.nan, np.nan, np.nan
    i = max(int(np.searchsorted(a, lim + 1e-9, side='right')) - 1, 0)
    return float(y[i]), float(c[i]), float(a[i])


def comparison_cities():
    """The cities in which all five rules were run, and the table with one row per city and rule."""
    f = os.path.join(R, 'strategy_measures.csv')
    if not os.path.exists(f):
        return [], None
    tab = pd.read_csv(f)
    n = tab.groupby('place').strategy.nunique()
    return sorted(n[n == tab.strategy.nunique()].index), tab


# ---------------------------------------------------------------------------------------------------------------
# One processed city
# ---------------------------------------------------------------------------------------------------------------
def load_city(place):
    """City object, settings, names of the needs, walking distances (need x intersection, in meters), residents and
    the mask of the intersections inside the urban center."""
    city = mn.City(mn.npz_path(place, PROCESSED))
    cfg = dict(mn.MAIN)
    names, cd = city.class_dist(cfg['basket'])
    w, active, _ = city.weights(cfg['weight'], cfg['boundary'])
    return city, cfg, names, cd, w, active


def amenities_of(city, active, basket='main'):
    """Amenities of the city: their numbers, their needs, their first intersection, and which lie inside."""
    f_idx, need = city.basket_features(basket)
    first = city.feat_nodes[city.feat_ptr[f_idx]] if f_idx.size else np.zeros(0, int)
    inside = active[first] if f_idx.size else np.zeros(0, bool)
    return f_idx, np.asarray(need), first, inside


def minutes_per_meter(cfg):
    """Minutes for one meter at the walking speed."""
    return 60.0 / (1000.0 * cfg['speed_kmh'])


def distance_from(A, sources):
    """Walking distance from every intersection to the nearest of the source intersections."""
    sources = np.unique(np.asarray(sources, dtype=np.int64))
    if not sources.size:
        return np.full(A.shape[0], np.inf)
    return dijkstra(A, directed=False, indices=sources, min_only=True)


def coverage_and_largest(A, occupied, w, W):
    """Coverage and largest area (shares of the residents) for a mask of occupied intersections."""
    return float(w[occupied].sum() / W), float(cs.largest_cluster(A, occupied, w) / W)


def city_seed(place):
    """The same random numbers for a city in every run."""
    return zlib.crc32(place.encode('utf-8')) % (2 ** 32)


# ---------------------------------------------------------------------------------------------------------------
# Many cities
# ---------------------------------------------------------------------------------------------------------------
def run_parallel(fn, jobs, workers, tasks_per_worker=10):
    """Runs fn over the jobs in worker processes and gives the results as they finish.

    The workers start from a clean process ('forkserver'). Copying a process that already runs threads can leave a
    worker stuck forever. A worker is replaced after a few jobs, which gives its memory back."""
    if workers <= 1 or len(jobs) <= 1:
        for j in jobs:
            yield fn(j)
        return
    methods = mp.get_all_start_methods()
    ctx = mp.get_context('forkserver' if 'forkserver' in methods else 'spawn')
    if 'forkserver' in methods:
        try:
            ctx.set_forkserver_preload(['numpy', 'pandas', 'scipy.sparse.csgraph', 'scipy.spatial'])
        except Exception:
            pass
    with ctx.Pool(min(workers, len(jobs)), maxtasksperchild=tasks_per_worker) as pool:
        for r in pool.imap_unordered(fn, jobs):
            yield r


def city_job(fn):
    """For a function that returns the table of one city: stores the table and reports errors instead of raising."""
    @functools.wraps(fn)
    def run(job):
        t0 = time.time()
        try:
            df = fn(job)
            if df is None or not len(df):
                raise ValueError('no result')
            save_csv(df, os.path.join(OUT, job['part'], 'cities', safe_name(job['place']) + '.csv'))
            return dict(place=job['place'], seconds=round(time.time() - t0, 1))
        except Exception as e:
            return dict(place=job['place'], error=f'{type(e).__name__}: {e}', where=traceback.format_exc()[-600:])
    return run


def run_cities(part, fn, places, workers, m, big_first=True, extra=None, tasks=10):
    """Runs a city_job() function for every city that has no finished file in Results/analysis/<part>/cities/.
    After a stop, the same command goes on where it was. A city that failed is tried again."""
    folder = os.path.join(OUT, part, 'cities')
    os.makedirs(folder, exist_ok=True)
    todo = [p for p in places if not os.path.exists(os.path.join(folder, safe_name(p) + '.csv'))]
    size = dict(zip(m.place, m.nodes_active.fillna(0)))
    todo = sorted(todo, key=lambda p: -size.get(p, 0) if big_first else size.get(p, 0))
    print(f'{part}: {len(todo)} cities to do ({len(places) - len(todo)} done earlier), {workers} at a time',
          flush=True)
    jobs = [dict(place=p, part=part, **(extra or {})) for p in todo]
    log, t0, bad = out_path('errors.csv', part), time.time(), 0
    for i, r in enumerate(run_parallel(fn, jobs, workers, tasks_per_worker=tasks), 1):
        if r.get('error'):
            bad += 1
            pd.DataFrame([r]).to_csv(log, mode='a', header=not os.path.exists(log), index=False)
            if bad <= 10:
                print(f"  {r['place']}: {r['error'][:200]}", flush=True)
        if i % max(1, len(jobs) // 20) == 0 or i == len(jobs):
            print(f'  {i}/{len(jobs)} ({(time.time() - t0) / 60:.1f} min)', flush=True)
    if bad:
        print(f'  {bad} cities failed: see {log}', flush=True)


def collect(part, folder=OUT):
    """All finished cities of a part in one table."""
    parts = []
    for f in sorted(glob.glob(os.path.join(folder, part, 'cities', '*.csv'))):
        try:
            parts.append(pd.read_csv(f))
        except Exception:
            pass
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def main_cities(m):
    """Cities of the main sample that have a processed file."""
    return [p for p in m.place[m.main] if os.path.exists(os.path.join(PROCESSED, f'{p}.npz'))]


# ---------------------------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------------------------
def command_line(name, text, quick, long_parts=None):
    """Command line of an analysis script.

    quick        functions of the city table. They take seconds or minutes and run when no part is named, together
                 with the summaries of the long parts that are finished.
    long_parts   {name on the command line: function(m, workers, places)}. They take up to some hours."""
    long_parts = long_parts or {}
    ap = argparse.ArgumentParser(description=text, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('part', nargs='?', default=None, choices=list(long_parts) or None,
                    help='a long part; without it, the quick analyses run and the summary is written')
    ap.add_argument('--workers', type=int, default=4, help='number of cities that are computed at the same time')
    ap.add_argument('--places', nargs='*', default=None, help='only these cities (exact names)')
    ap.add_argument('--ghsl-csv', default=None, help='a saved copy of ghsl_table(), if the GHSL files are not here')
    a = ap.parse_args()
    m, t0, failed = city_table(a.ghsl_csv), time.time(), 0
    if a.part:
        long_parts[a.part](m, a.workers, a.places)
    else:
        for fn in quick:
            try:
                fn(m)
            except Exception as e:
                failed += 1
                say(f'  {fn.__name__} FAILED: {type(e).__name__}: {e}')
                traceback.print_exc()
        write_summary(name)
    print(f'({a.part or "quick analyses"}: {(time.time() - t0) / 60:.1f} min)', flush=True)
    if failed:
        sys.exit(1)
