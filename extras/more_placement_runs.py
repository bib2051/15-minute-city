"""
more_placement_runs.py - other versions of the placement rules.

variants     finer and coarser grids of candidate sites, a rule that starts as the connector and goes on as the
             coverage rule, and a connector with a price for every need
replay       the stored runs measured in other ways: median walk, residents far from amenities, inequality, and the
             fifth of the residents with the longest walks; also a rule that places amenities where most people
             live
six-needs    the connector when one need is left out

    python extras/more_placement_runs.py variants --workers 10
    python extras/more_placement_runs.py replay --workers 10
    python extras/more_placement_runs.py six-needs --workers 10
"""
import argparse
import glob
import json
import os
import re
import time

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import dijkstra
from scipy.stats import spearmanr

from extras_common import EXTRAS, extras_path      # first, because it sets the path
from common import (INCOME_ORDER, N_BOOT, PROCESSED, R, RULES, SEED, city_table, group_line, group_table,
                    run_parallel, safe_name, say, stored_runs, to_bool)
from distance import ALPHAS, d_alpha, label
import connector_sites as cs
import minuteness as mn

# Relative cost of one new amenity of each need for the 'costs tiered' variant: a clinic or a school costs far
# more than a bus stop. Illustrative values: edit them (or agree them with the co-authors) before running.
PRICES = {'Healthcare': 10.0, 'Education & childcare': 10.0, 'Culture & community': 5.0, 'Green space': 5.0,
              'Food supply': 2.0, 'Everyday services': 2.0, 'Transit': 1.0}
VARIANT_ROOT = os.path.join(EXTRAS, 'variants')
VARIANTS = {'grid x0.5': dict(grid=0.5, strategies=('connector', 'coverage')),
               'grid x2': dict(grid=2.0, strategies=('connector', 'coverage')),
               'mixed 0.5': dict(switch=0.5, strategies=('mixed',)),
               'mixed 0.8': dict(switch=0.8, strategies=('mixed',)),
               'costs': dict(costs='scarcity', strategies=('connector_cost',)),
               'costs tiered': dict(costs=PRICES, strategies=('connector_cost',))}


def prices_of_needs(per_need, kind='scarcity', names=None):
    """Price of one amenity of every need. 'scarcity': a need with few amenities in the city is expensive (mean
    price 1). 'equal': every price is 1. A dictionary {need: price} or a list is used as it is."""
    per_need = np.asarray(per_need, float)
    if isinstance(kind, dict):
        names = list(names) if names is not None else list(kind)
        return np.array([float(kind.get(n, 1.0)) for n in names])
    if isinstance(kind, (list, tuple, np.ndarray)):
        return np.asarray(kind, float)
    if kind == 'equal':
        return np.ones(len(per_need))
    c = 1.0 / np.maximum(per_need, 1.0)
    return c / c.mean()


def money_spent(steps, names, cost):
    """Total price after every step of the runs."""
    idx = {n: i for i, n in enumerate(names)}
    per = [sum(cost[idx[c]] for c in str(cl).split('+') if c in idx) if isinstance(cl, str) and cl else 0.0
           for cl in steps.classes_added]
    out = np.zeros(len(steps))
    for s in steps.strategy.unique():
        k = (steps.strategy == s).to_numpy()
        out[k] = np.cumsum(np.asarray(per)[k])
    return out


def sample_of_cities(n=40, seed=SEED, always=('Dallas', 'Paris')):
    """About n of the cities with all five rules, at least five of every income group if there are enough, and
    always the cities in `always`."""
    t = pd.read_csv(os.path.join(R, 'strategy_measures.csv'))
    k = t.groupby('place').strategy.nunique()
    comp = sorted(k[k == k.max()].index)
    m = city_table()
    inc = m.set_index('place').income.reindex(comp).fillna('-')
    picks = [p for p in comp for a in always if a.lower() in p.lower()]
    rng = np.random.default_rng(seed)
    left = max(0, n - len(picks))
    groups = {g: [p for p in comp if inc[p] == g and p not in picks] for g in INCOME_ORDER}
    tot = sum(len(v) for v in groups.values()) or 1
    for g, ps in groups.items():
        want = min(len(ps), max(5, int(round(left * len(ps) / tot))))
        picks += [str(p) for p in rng.permutation(ps)[:want]]
    return list(dict.fromkeys(picks))


def variant_city(job):
    """One version of the rules in one city. Written to Results/extras/variants/<version>/<city>/."""
    place, vname, spec, time_limit_s = job
    d = os.path.join(VARIANT_ROOT, re.sub(r'[^A-Za-z0-9.]+', '_', vname), place)
    if os.path.exists(os.path.join(d, 'summary.csv')):
        return dict(place=place, variant=vname, status='done earlier')
    t0 = time.time()
    try:
        city = mn.City(mn.npz_path(place, PROCESSED))
        cfg = dict(mn.MAIN)
        names, cd = city.class_dist(cfg['basket'])
        w, active, _ = city.weights(cfg['weight'], cfg['boundary'])
        D = cfg['speed_kmh'] * 1000.0 / 60.0 * cfg['minutes']
        f_idx, f_cls = city.basket_features(cfg['basket'])
        first = city.feat_nodes[city.feat_ptr[f_idx]] if f_idx.size else np.zeros(0, int)
        inside = active[first] if first.size else np.zeros(0, bool)
        existing = int(inside.sum())
        per_need = np.bincount(np.asarray(f_cls)[inside], minlength=len(names)) if first.size else np.zeros(
            len(names))
        base = os.path.join(R, 'Interventions', place, 'strategy_steps.csv')
        grid0 = None
        if os.path.exists(base):
            g = pd.read_csv(base, usecols=lambda c: c == 'grid_m')
            grid0 = float(g.grid_m.dropna().iloc[0]) if 'grid_m' in g and g.grid_m.notna().any() else None
        if grid0 is None:
            a_km2 = (city.meta.get('area_km2') or {}).get(cfg['boundary'])
            area = a_km2 if a_km2 else np.prod(np.ptp(city.coords[active], axis=0)) / 1e6
            grid0 = float(max(500.0, np.sqrt(area * 1e6 / 15000)))
        grid = grid0 * spec.get('grid', 1.0)
        cost = prices_of_needs(per_need, spec.get('costs', 'scarcity'), names)
        model = cs.ConnectorModel(city.stub_graph(), cd, w, D, 'bottleneck', active=active)
        model.class_names = names
        model.build_candidates(grid, verbose=False)
        orig = cs._key
        recs = []
        for s in spec['strategies']:
            if s == 'mixed':
                sw = spec['switch']

                def key(_, sw=sw):
                    return orig('coverage') if model.lcc_frac >= sw else orig('connector')
                base_s = 'connector'
            elif s == 'connector_cost':
                def key(_):
                    def k(r):
                        cc = float(cost[np.asarray(r['classes'], bool)].sum()) or 1.0
                        return (r['lcc_gain'] / cc, r['reconnected'] / cc, r['cov_gain'] / cc)
                    return k
                base_s = 'connector'
            else:
                key, base_s = orig, s
            cs._key = key
            try:
                r = cs.run_greedy(model, base_s, target=cfg['target'], max_services=50000, seed=0, verbose=False,
                                  lazy=True, time_limit_s=time_limit_s)
            finally:
                cs._key = orig
            for x in r:
                x['strategy'] = s
                x['seconds'] = round(time.time() - t0, 1)
            recs += r
        steps = pd.DataFrame(recs)
        steps['effort'] = steps.services_cum / (existing + steps.services_cum) if existing else np.nan
        steps['grid_m'] = grid
        steps['cost_cum'] = money_spent(steps, names, cost)
        rows = []
        for s, df in steps.groupby('strategy', sort=False):
            hit = df[df.lcc_frac >= cfg['target']]
            rows.append(dict(
                place=place, variant=vname, strategy=s, grid_m=grid, reached=len(hit) > 0,
                services=float(hit.services_cum.iloc[0]) if len(hit) else np.nan,
                cost_to_target=float(hit.cost_cum.iloc[0]) if len(hit) else np.nan,
                seconds=float(df.seconds.iloc[-1]), costs=json.dumps(dict(zip(names, np.round(cost, 4).tolist()))),
                **mn.curve_measures(df, existing, cfg['target'])))
        os.makedirs(d, exist_ok=True)
        steps.to_csv(os.path.join(d, 'steps.csv'), index=False)
        pd.DataFrame(rows).to_csv(os.path.join(d, 'summary.csv'), index=False)
        return dict(place=place, variant=vname, status='ok', minutes=round((time.time() - t0) / 60, 1))
    except Exception as e:
        return dict(place=place, variant=vname, status=f'{type(e).__name__}: {str(e)[:200]}')


def run_variants(places=None, n=40, variants=None, workers=4, time_limit_s=3600):
    """All versions (VARIANTS) in a sample of cities, the smallest ones first. Finished runs are kept."""
    places = places or sample_of_cities(n)
    variants = variants or list(VARIANTS)
    size = {}
    for p in places:
        f = os.path.join(PROCESSED, f'{p}.npz')
        size[p] = os.path.getsize(f) if os.path.exists(f) else -1
    places = [p for p in sorted(places, key=size.get) if size[p] > 0]
    jobs = [(p, v, VARIANTS[v], time_limit_s) for p in places for v in variants]
    print(f'{len(places)} cities x {len(variants)} versions = {len(jobs)} runs, {workers} at a time',
          flush=True)
    log = extras_path('variants_log.csv')
    t0 = time.time()
    for i, r in enumerate(run_parallel(variant_city, jobs, workers), 1):
        r['utc'] = time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime())
        pd.DataFrame([r]).to_csv(log, mode='a', header=not os.path.exists(log), index=False)
        print(f"  [{i}/{len(jobs)}] {r['place']} | {r['variant']}: {r['status']} ({(time.time() - t0) / 60:.0f} min)",
              flush=True)
    return variants_summary()


def variants_summary():
    """Every version against the stored runs of the pipeline."""
    say('', '## Other grids, a mixed rule, and prices')
    parts = [pd.read_csv(f) for f in glob.glob(os.path.join(VARIANT_ROOT, '*', '*', 'summary.csv'))]
    if not parts:
        say('  no runs yet')
        return None
    V = pd.concat(parts, ignore_index=True)
    V['D95'] = (V.services / V.existing_amenities).where(V.reached.astype(bool), np.inf)
    base = []
    for p in V.place.unique():
        f = os.path.join(R, 'Interventions', p, 'strategy_steps.csv')
        s = os.path.join(R, 'Interventions', p, 'strategy_summary.csv')
        if not (os.path.exists(f) and os.path.exists(s)):
            continue
        st, sm = pd.read_csv(f), pd.read_csv(s)
        for strat in ('connector', 'coverage'):
            r = sm[sm.strategy == strat]
            if r.empty:
                continue
            r = r.iloc[0]
            row = dict(place=p, strategy=strat, base_services=r.services if bool(r.reached) else np.inf,
                       base_D95=(r.services / r.existing_amenities) if bool(r.reached) else np.inf,
                       base_auc=r.get('auc_to_doubling', np.nan))
            ss = st[st.strategy == strat].sort_values('step')
            hit = np.flatnonzero(ss.lcc_frac.to_numpy() >= 0.95)
            for cv in [v for v in VARIANTS if v.startswith('costs')]:
                costs = V[(V.place == p) & (V.variant == cv)].costs
                if len(costs) and len(ss):            # the sites of the rule without prices, paid with these prices
                    cvec = json.loads(costs.iloc[0])
                    cc = money_spent(ss, list(cvec), np.array(list(cvec.values())))
                    row[f'base_cost {cv}'] = float(cc[hit[0]]) if hit.size else np.inf
            base.append(row)
    B = pd.DataFrame(base)
    V.to_csv(extras_path('variants_runs.csv'), index=False)
    rows = []

    def cmp(label, a, b, what):
        ok = np.isfinite(a) & np.isfinite(b) & (b > 0)
        if ok.sum() == 0:
            return
        ratio = a[ok] / b[ok]
        rows.append(dict(comparison=label, measure=what, cities=int(ok.sum()), median_ratio=float(np.median(ratio)),
                         share_lower=float((ratio < 1).mean()), share_equal=float((ratio == 1).mean())))

    if not B.empty:
        for v in ('grid x0.5', 'grid x2'):
            for strat in ('connector', 'coverage'):
                e = V[(V.variant == v) & (V.strategy == strat)].merge(B[B.strategy == strat], on='place')
                cmp(f'{strat}, {v} vs main grid', e.D95.to_numpy(float), e.base_D95.to_numpy(float), 'D95')
            e = V[V.variant == v]
            w = e.pivot_table(index='place', columns='strategy', values='services')
            if {'connector', 'coverage'} <= set(w.columns):
                cmp(f'connector vs coverage, {v}', w.connector.to_numpy(float), w.coverage.to_numpy(float),
                    'amenities')
        for v in ('mixed 0.5', 'mixed 0.8'):
            e = V[V.variant == v]
            for strat in ('connector', 'coverage'):
                x = e.merge(B[B.strategy == strat], on='place', suffixes=('', '_b'))
                cmp(f'{v} vs {strat}', x.services.to_numpy(float), x.base_services.to_numpy(float), 'amenities')
                cmp(f'{v} vs {strat}', x.auc_to_doubling.to_numpy(float), x.base_auc.to_numpy(float),
                    'area under curve')
        for cv in [v for v in VARIANTS if v.startswith('costs')]:
            for strat in ('connector', 'coverage'):
                e = V[V.variant == cv].merge(B[B.strategy == strat], on='place')
                if f'base_cost {cv}' in e:
                    cmp(f'{cv}: cost-aware connector vs plain {strat}', e.cost_to_target.to_numpy(float),
                        e[f'base_cost {cv}'].to_numpy(float), 'cost to 95%')
                    cmp(f'{cv}: cost-aware connector vs plain {strat}', e.services.to_numpy(float),
                        e.base_services.to_numpy(float), 'amenities')
    S = pd.DataFrame(rows)
    S.to_csv(extras_path('variants_comparisons.csv'), index=False)
    for _, r in S.iterrows():
        say(f'  {r.comparison:<44} {r.measure:<17} n={r.cities:3d}  median ratio {r.median_ratio:.3f}, '
            f'lower in {r.share_lower:.0%}')
    if not B.empty:
        for v in ('grid x0.5', 'grid x2'):
            e = V[(V.variant == v) & (V.strategy == 'connector')].merge(B[B.strategy == 'connector'], on='place')
            ok = np.isfinite(e.D95) & np.isfinite(e.base_D95)
            if ok.sum() >= 5:
                say(f'  Rank correlation of D95 between the main grid and {v}: '
                    f'{spearmanr(e.D95[ok], e.base_D95[ok])[0]:.3f} ({ok.sum()} cities)')
    return S


REPLAY_RULES = ('connector', 'coverage', 'random', 'worst', 'cascade', 'proportional')
REPLAY_BUDGETS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.50)
REPLAY_ROOT = os.path.join(EXTRAS, 'replay')
CAP_MIN = 60.0            # longer walks count as 60 min in the mean and in the Gini coefficient
FAR_MIN = 30.0            # 'far' means more than 30 min from some need
REPLAY_MEASURES = {'coverage': True, 'largest': True, 'median_min': False, 'p90_min': False, 'mean_capped': False,
                   'gini_capped': False, 'far_share': False, 'worst_reached': True}    # True: a high value is better


def weighted_quantiles(x, w, qs):
    """Weighted quantiles. Infinite values are allowed."""
    o = np.argsort(x, kind='stable')
    cw = np.cumsum(w[o])
    cw = cw / cw[-1]
    return [float(x[o][min(int(np.searchsorted(cw, q)), len(cw) - 1)]) for q in qs]


def gini(x, w):
    """Weighted Gini coefficient of x >= 0."""
    o = np.argsort(x, kind='stable')
    x, w = x[o], w[o]
    S = np.cumsum(w * x)
    if S[-1] <= 0:
        return 0.0
    return float(1 - (w * (2 * S - w * x)).sum() / (w.sum() * S[-1]))


def access_measures(A, cd, w, active, to_min, tau0, worst):
    """Coverage, largest area, median and 90th percentile of the walk, its mean and Gini coefficient, the share of
    residents more than 30 min away, and the share of the fifth with the longest walks that now has access."""
    m = cd.max(axis=0) * to_min
    k = active & (w > 0)
    W = float(w[k].sum())
    x, ww = m[k], w[k]
    occ = active & (m <= tau0)
    med, p90 = weighted_quantiles(x, ww, (0.5, 0.9))
    xc = np.minimum(x, CAP_MIN)
    return dict(coverage=float(w[occ].sum() / W), largest=cs.largest_cluster(A, occ, w) / W, median_min=med,
                p90_min=p90, mean_capped=float((xc * ww).sum() / W), gini_capped=gini(xc, ww),
                far_share=float(ww[x > FAR_MIN].sum() / W),
                worst_reached=float(w[worst & occ].sum() / w[worst].sum()) if w[worst].sum() > 0 else np.nan)


def stored_sites(df, names):
    """The sites of a stored run with their needs, the number of amenities so far, and the stored largest area and
    coverage."""
    df = df[(df.step > 0) & (df.node >= 0)].sort_values('step')
    idx = {n: i for i, n in enumerate(names)}
    units = []
    for node, cl in zip(df.node.to_numpy(int), df.classes_added.fillna('').astype(str)):
        S = np.zeros(len(names), bool)
        for c in cl.split('+'):
            if c in idx:
                S[idx[c]] = True
        units.append((np.array([node]), S[None, :]))
    return (units, df.services_cum.to_numpy(float), df.lcc_frac.to_numpy(float),
            df.coverage_frac.to_numpy(float) if 'coverage_frac' in df else np.full(len(df), np.nan))


def cascade_sites(model, target):
    """The sites of the cascading grid are not stored, so the rule runs again. It always gives the same sites."""
    layers = []
    plain = model.add_sites

    def keep(sites, S_list):
        layers.append((np.asarray(sites, int), np.array(S_list, bool).reshape(len(sites), model.C)))
        return plain(sites, S_list)
    model.add_sites = keep
    try:
        recs = cs.run_cascade(model, target=target, verbose=False)
    finally:
        del model.add_sites
    recs = [r for r in recs if r['step'] > 0]
    units, cum, P, C = [], [], [], []
    li = 0
    for r in recs:
        n_hubs = int(str(r['classes_added']).split()[0]) if str(r['classes_added'])[:1].isdigit() else 0
        if n_hubs:
            units.append(layers[li])
            li += 1
        else:
            units.append((np.zeros(0, int), np.zeros((0, model.C), bool)))
        cum.append(r['services_cum'])
        P.append(r['lcc_frac'])
        C.append(r['coverage_frac'])
    return units, np.array(cum, float), np.array(P), np.array(C)


def proportional_sites(model, target, max_services=50000, seed=0, time_limit_s=None):
    """New amenities where people live: every site is a random intersection without access, drawn in proportion to its
    residents, as in the algorithm of Bruno et al. (2024). The site gets its missing needs, as in the other rules."""
    model.reset()
    rng = np.random.default_rng(seed)
    units, cum, P, C = [], [], [], []
    ns, t0 = 0, time.time()
    while model.lcc_frac < target and ns < max_services:
        if time_limit_s and time.time() - t0 > time_limit_s:
            break
        un = np.flatnonzero(~model.occ & model.active & (model.w > 0))
        if un.size:
            k = int(rng.choice(un, p=model.w[un] / model.w[un].sum()))
        else:
            un = np.flatnonzero(~model.occ & model.active)
            if not un.size:
                break
            k = int(rng.choice(un))
        S = model.classes_for(k)
        if S.any():
            d = dijkstra(model.A, directed=False, indices=k, limit=model.D)
            model.dmat[S] = np.minimum(model.dmat[S], d[None, :])
        model._refresh()
        ns += int(S.sum())
        units.append((np.array([k]), S[None, :].copy()))
        cum.append(ns)
        P.append(model.lcc_frac)
        C.append(model.cov_frac)
    model.reset()
    return units, np.array(cum, float), np.array(P), np.array(C)


def measures_along_run(A, cd0, w, active, to_min, tau0, worst, units, counts):
    """The measures after the first n sites, for every n in counts (0 is the city as it is)."""
    cd = cd0.copy()
    done, res = 0, {}
    for n in sorted(set(counts)):
        if n > done:
            nodes = np.concatenate([u[0] for u in units[done:n]])
            S = np.vstack([u[1] for u in units[done:n]])
            for c in range(cd.shape[0]):
                src = np.unique(nodes[S[:, c]]) if len(nodes) else np.zeros(0, int)
                if src.size:
                    np.minimum(cd[c], dijkstra(A, directed=False, indices=src, min_only=True), out=cd[c])
            done = n
        res[n] = access_measures(A, cd, w, active, to_min, tau0, worst)
    return res


def replay_city(job):
    """The measures of one city along all its runs, at the budgets and at the target. Written to
    Results/extras/replay/."""
    place, rules, budgets, time_limit_s, seed = job
    path = os.path.join(REPLAY_ROOT, safe_name(place) + '.csv')
    try:
        done = set(pd.read_csv(path).rule) if os.path.exists(path) else set()
        todo = [r for r in rules if r not in done]
        if not todo:
            return dict(place=place, status='done earlier')
        t_all = time.time()
        city = mn.City(mn.npz_path(place, PROCESSED))
        cfg = dict(mn.MAIN)
        names, cd0 = city.class_dist(cfg['basket'])
        w, active, _ = city.weights(cfg['weight'], cfg['boundary'])
        to_min = 60.0 / (1000.0 * cfg['speed_kmh'])
        D = cfg['speed_kmh'] * 1000.0 / 60.0 * cfg['minutes']
        tau0, target = cfg['minutes'], cfg['target']
        f_idx, _ = city.basket_features(cfg['basket'])
        first = city.feat_nodes[city.feat_ptr[f_idx]] if f_idx.size else np.zeros(0, int)
        existing = int(active[first].sum()) if first.size else 0
        m0 = cd0.max(axis=0) * to_min
        k = active & (w > 0)
        worst = k & (m0 >= weighted_quantiles(m0[k], w[k], (0.8,))[0])
        sp = os.path.join(R, 'Interventions', place, 'strategy_steps.csv')
        steps = pd.read_csv(sp) if os.path.exists(sp) else None
        model = None
        status = []
        for rule in todo:
            t0 = time.time()
            if rule in ('connector', 'coverage', 'random', 'worst'):
                if steps is None or rule not in set(steps.strategy):
                    status.append(f'{rule}: no stored run')
                    continue
                units, cum, recP, recC = stored_sites(steps[steps.strategy == rule], names)
            else:
                if model is None:
                    model = cs.ConnectorModel(city.stub_graph(), cd0, w, D, 'bottleneck', active=active)
                    model.class_names = names
                if rule == 'cascade':
                    units, cum, recP, recC = cascade_sites(model, target)
                elif rule == 'proportional':
                    units, cum, recP, recC = proportional_sites(model, target, seed=seed, time_limit_s=time_limit_s)
                else:
                    raise ValueError(rule)
            reached = bool(len(recP) and recP[-1] >= target - 1e-12)
            cps = {}
            for b in budgets:
                lim = b * existing
                if len(cum) and cum[-1] < lim - 1e-9 and not reached:
                    continue                                  # the run ended before this budget
                cps[f'+{100 * b:g}%'] = int(np.searchsorted(cum, lim + 1e-9, side='right')) if len(cum) else 0
            if reached:
                cps['target'] = int(np.flatnonzero(recP >= target - 1e-12)[0]) + 1
            res = measures_along_run(city.A, cd0, w, active, to_min, tau0, worst, units, cps.values())
            rows = []
            for lab, n in cps.items():
                r = res[n]
                rows.append(dict(
                    place=place, rule=rule, checkpoint=lab, units=n, added=float(cum[n - 1]) if n else 0.0,
                    existing=existing,
                    added_share=(float(cum[n - 1]) if n else 0.0) / existing if existing else np.nan, reached=reached,
                    **r, check_P=abs(r['largest'] - recP[n - 1]) if n else np.nan,
                    check_C=abs(r['coverage'] - recC[n - 1]) if n and np.isfinite(recC[n - 1]) else np.nan,
                    seconds=round(time.time() - t0, 1)))
            pd.DataFrame(rows).to_csv(path, mode='a', header=not os.path.exists(path), index=False)
            status.append(f'{rule} ok')
        return dict(place=place, status='; '.join(status), minutes=round((time.time() - t_all) / 60, 1))
    except Exception as e:
        return dict(place=place, status=f'{type(e).__name__}: {str(e)[:200]}')


def replay(places=None, rules=REPLAY_RULES, budgets=REPLAY_BUDGETS, workers=4, time_limit_s=7200, seed=0):
    """replay_city() for the cities with all five rules. places='all' adds the connector of every other city with a
    run."""
    os.makedirs(REPLAY_ROOT, exist_ok=True)
    runs = stored_runs()
    k = {p: set(s.strategy) for p, (s, _) in runs.items()}
    comp = [p for p, st in k.items() if set(RULES) <= st]
    jobs = []
    if places == 'all':
        jobs += [(p, tuple(rules), budgets, time_limit_s, seed) for p in comp]
        jobs += [(p, ('connector',), budgets, time_limit_s, seed) for p in k if p not in set(comp)]
    else:
        jobs += [(p, tuple(rules), budgets, time_limit_s, seed) for p in (places or comp)]
    size = {j[0]: os.path.getsize(os.path.join(PROCESSED, f'{j[0]}.npz'))
            if os.path.exists(os.path.join(PROCESSED, f'{j[0]}.npz')) else -1 for j in jobs}
    jobs = sorted([j for j in jobs if size[j[0]] > 0], key=lambda j: size[j[0]])
    print(f'Replay: {len(jobs)} cities, rules {", ".join(rules)}, {workers} at a time', flush=True)
    log = extras_path('replay_log.csv')
    t0 = time.time()
    for i, r in enumerate(run_parallel(replay_city, jobs, workers), 1):
        r['utc'] = time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime())
        pd.DataFrame([r]).to_csv(log, mode='a', header=not os.path.exists(log), index=False)
        print(f"  [{i}/{len(jobs)}] {r['place']}: {r['status']} ({(time.time() - t0) / 60:.0f} min)", flush=True)
    return replay_summary()


def replay_summary():
    """Median city for every rule and budget, and how often the connector is better than each other rule."""
    say('', '## The rules in other measures')
    files = glob.glob(os.path.join(REPLAY_ROOT, '*.csv'))
    if not files:
        say('  no runs yet')
        return None
    X = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    X.to_csv(extras_path('replay_all.csv'), index=False)
    chk = X[['check_P', 'check_C']].max()
    say(f'  {X.place.nunique()} cities. Check against the stored runs: largest difference in P_inf '
        f'{chk.check_P:.1e}, in coverage {chk.check_C:.1e} (both should be ~0).')
    rules = [r for r in REPLAY_RULES if r in set(X.rule)]
    rows, H = [], []
    for cp, e in X.groupby('checkpoint', sort=False):
        for rule in rules:
            f = e[e.rule == rule]
            if len(f):
                rows.append(dict(checkpoint=cp, rule=rule, cities=len(f), added_share=f.added_share.median(),
                                 **{c: f[c].median() for c in REPLAY_MEASURES}))
        w = {c: e.pivot_table(index='place', columns='rule', values=c) for c in REPLAY_MEASURES}
        for other in rules:
            if other == 'connector':
                continue
            for c, hb in REPLAY_MEASURES.items():
                t = w[c]
                if not {'connector', other} <= set(t.columns):
                    continue
                t = t[['connector', other]].replace([np.inf, -np.inf], np.nan).dropna()
                if not len(t):
                    continue
                d = (t.connector - t[other]) * (1 if hb else -1)
                H.append(dict(checkpoint=cp, versus=other, measure=c, cities=len(t),
                              share_connector_better=float((d > 1e-9).mean()),
                              share_equal=float((d.abs() <= 1e-9).mean()),
                              median_difference=float((t.connector - t[other]).median())))
    S, H = pd.DataFrame(rows), pd.DataFrame(H)
    S.to_csv(extras_path('replay_by_rule.csv'), index=False)
    H.to_csv(extras_path('replay_rule_against_rule.csv'), index=False)
    order = [c for c in ['+0%', '+5%', '+10%', '+15%', '+20%', '+50%', 'target'] if c in set(S.checkpoint)]
    for cp in order:
        e = S[S.checkpoint == cp]
        say(f'  {cp:>7}: ' + ' | '.join(
            f'{r.rule} C {r.coverage:.2f} P {r.largest:.2f} med {r.median_min:.1f} p90 {r.p90_min:.1f} '
            f'worst {r.worst_reached:.2f}' for _, r in e.iterrows()))
    e = H[H.checkpoint == '+10%']
    for other in e.versus.unique():
        f = e[e.versus == other].set_index('measure')
        say(f'  +10%, connector better than {other} in: ' + ', '.join(
            f'{c} {f.loc[c, "share_connector_better"]:.0%}' for c in REPLAY_MEASURES if c in f.index))
    t = X[X.checkpoint == 'target'].pivot_table(index='place', columns='rule', values='added')
    if 'connector' in t:
        say('  Amenities to 95% relative to the connector (median ratio, cities where both reach it): ' + ', '.join(
            f'{c} {np.nanmedian(t[c] / t.connector):.2f}x (n={int((t[c].notna() & t.connector.notna()).sum())})'
            for c in t.columns if c != 'connector'))
    return S, H


LEFT_OUT = 'Culture & community'
SIX_NEEDS_ROOT = os.path.join(EXTRAS, 'six_needs')


def six_needs_city(job):
    """The connector in one city with one need left out."""
    place, need, time_limit_s = job
    root = os.path.join(SIX_NEEDS_ROOT, safe_name(need))
    try:
        if os.path.exists(os.path.join(root, place, 'strategy_summary.csv')):
            return dict(place=place, status='done earlier')
        t0 = time.time()
        mn.run_interventions(place, config=dict(basket=f'without:{need}'), strategies=('connector',), out_root=root,
                             time_limit_s=time_limit_s, verbose=False)
        return dict(place=place, status='ok', minutes=round((time.time() - t0) / 60, 1))
    except Exception as e:
        return dict(place=place, status=f'{type(e).__name__}: {str(e)[:200]}')


def six_needs(m, places=None, need=LEFT_OUT, workers=4, time_limit_s=7200):
    """The connector with six needs in every city of the main sample with a stored run."""
    runs = stored_runs()
    main = m[m.main & m.place.isin(set(runs))].sort_values('nodes_active')
    places = places or [p for p in main.place if os.path.exists(os.path.join(PROCESSED, f'{p}.npz'))]
    jobs = [(p, need, time_limit_s) for p in places]
    print(f'Connector without {need}: {len(jobs)} cities, {workers} at a time', flush=True)
    log = extras_path('six_needs_log.csv')
    t0 = time.time()
    for i, r in enumerate(run_parallel(six_needs_city, jobs, workers), 1):
        r['utc'] = time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime())
        pd.DataFrame([r]).to_csv(log, mode='a', header=not os.path.exists(log), index=False)
        print(f"  [{i}/{len(jobs)}] {r['place']}: {r['status']} ({(time.time() - t0) / 60:.0f} min)", flush=True)
    return six_needs_summary(m, need)


def six_needs_summary(m, need=LEFT_OUT, n_boot=N_BOOT):
    """D50, D80 and D95 with six and with seven needs."""
    say('', f'## New amenities without {need}')
    root = os.path.join(SIX_NEEDS_ROOT, safe_name(need))
    files = glob.glob(os.path.join(root, '*', 'strategy_steps.csv'))
    if not files:
        say('  no runs yet')
        return None
    runs = stored_runs()
    rows = []
    for f in files:
        place = os.path.basename(os.path.dirname(f))
        st = pd.read_csv(f)
        st = st[st.strategy == 'connector'].sort_values('step')
        ex = np.nan
        sp = os.path.join(root, place, 'strategy_summary.csv')
        if os.path.exists(sp):
            t = pd.read_csv(sp)
            if 'existing_amenities' in t and t.existing_amenities.notna().any():
                ex = float(t.existing_amenities.dropna().iloc[0])
        da = d_alpha(st, ex, ALPHAS)
        row = dict(place=place, existing_without=ex, P15_without=float(st.lcc_frac.iloc[0]),
                   **{f'D{label(a)}_without': da[a] for a in ALPHAS})
        if place in runs:
            s0, ex0 = runs[place]
            c0 = s0[s0.strategy == 'connector'].sort_values('step')
            d0 = d_alpha(c0, ex0, ALPHAS)
            row.update(existing=ex0, P15=float(c0.lcc_frac.iloc[0]), **{f'D{label(a)}': d0[a] for a in ALPHAS})
        rows.append(row)
    X = pd.DataFrame(rows).merge(m[['place', 'country', 'income', 'sdg_region', 'main', 'flagged']], on='place',
                                 how='left')
    X.to_csv(extras_path('six_needs_per_city.csv'), index=False)
    tab = group_table(X, [c for c in X if c.startswith('D')], {'main sample': to_bool(X['main']).to_numpy()}, n_boot)
    tab.to_csv(extras_path('six_needs_by_group.csv'), index=False)
    for a in ALPHAS:
        c = f'D{label(a)}'
        say(f'  {c} with all seven needs:   ' + group_line(tab, 'main sample', c, percent=True))
        say(f'  {c} without {need}: ' + group_line(tab, 'main sample', c + '_without', percent=True))
    e = X.replace([np.inf, -np.inf], np.nan).dropna(subset=['D95', 'D95_without'])
    if len(e) >= 10:
        say(f'  Rank correlation of D95 with and without {need}: {spearmanr(e.D95, e.D95_without)[0]:.2f} '
            f'({len(e)} cities); P_inf(15) before any addition: median {X.P15.median():.2f} with all needs, '
            f'{X.P15_without.median():.2f} without.')
    return X, tab


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('part', choices=['variants', 'replay', 'six-needs'])
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    if a.part == 'variants':
        run_variants(workers=a.workers)
    elif a.part == 'replay':
        replay(workers=a.workers)
    else:
        six_needs(city_table(), workers=a.workers)
