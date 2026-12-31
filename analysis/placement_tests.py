"""
placement_tests.py - does the lead of the connector depend on the assumptions? (Section II C, Appendix G, Table XIV)

    prices              every need has a price, and both rules get the same total budget
    missing-amenities   a part of the existing amenities is deleted before the sites are chosen
    exact               the best possible pair or triple of sites, in small cities
    bridges             the connector may also choose sites that join two areas without a new resident (Appendix H)
    update-check        checks the fast update of the connector against a full evaluation of every candidate (Methods)

    python analysis/placement_tests.py prices --workers 10                 # 2 hours on our server
    python analysis/placement_tests.py missing-amenities --workers 10      # 2 hours
    python analysis/placement_tests.py exact --workers 10                  # 15 minutes
    python analysis/placement_tests.py bridges --workers 10                # 30 minutes
    python analysis/placement_tests.py update-check --workers 10           # 10 minutes
    python analysis/placement_tests.py                                     # the summaries
"""
import copy
import glob
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from common import (
    INCOME_ORDER, MINUTES, N_BOOT, OUT, PROCESSED, SEED, TARGET, amenities_of, at_budget, bootstrap,
    city_job, city_seed, collect, command_line, comparison_cities, coverage_and_largest, distance_from,
    load_city, minutes_per_meter, out_path, pct, rule_steps, run_cities, run_parallel, say, stored_runs,
    to_bool
)
from distance import unfinished_runs
from placement import SMALL_BUDGETS, runs_of
import connector_sites as cs
import minuteness as mn

# ---------------------------------------------------------------------------------------------------------------
# Runs of the two rules from a given map
# ---------------------------------------------------------------------------------------------------------------
def connector_model(city, cd, w, active, cfg, names):
    """The model of the pipeline with the same candidate sites as in the stored runs."""
    D = cfg['speed_kmh'] * 1000.0 / 60.0 * cfg['minutes']
    model = cs.ConnectorModel(city.stub_graph(), cd.copy(), w, D, 'bottleneck', active=active)
    model.class_names = names
    a_km2 = (city.meta.get('area_km2') or {}).get(cfg['boundary'])
    area = a_km2 if a_km2 else np.prod(np.ptp(city.coords[active], axis=0)) / 1e6
    model.build_candidates(float(max(500.0, np.sqrt(area * 1e6 / 15000))), verbose=False)
    return model


class GreedyRunner:
    """Greedy runs from the same starting map. The candidate sites and their first evaluation are the same for
    every rule, so they are computed only once."""

    def __init__(self, city, cd, w, active, cfg, names):
        self.model = connector_model(city, cd, w, active, cfg, names)
        m = self.model
        self.start = (m.cand, m.ball_idx, m.ball_d, m.cand_r, m.cand_tree)
        self.first = cs._LazyEvaluations(m, 200)

    def run(self, key, stop, limit_s=2400):
        """key: gain of a candidate; stop(used, steps): is the budget spent?
        Returns the steps and False if the time limit ended the run."""
        m, t0 = self.model, time.time()
        (m.cand, m.ball_idx, m.ball_d, m.cand_r, m.cand_tree) = self.start
        m.reset()
        book = copy.copy(self.first)
        book.cache, book.n = [None if r is None else dict(r) for r in self.first.cache], 0
        recs, used = [], 0
        while m.lcc_frac < TARGET and not stop(used, recs):
            if time.time() - t0 > limit_s:
                return recs, False
            ev = book.results()
            if not ev:                             # every candidate is a 15-minute place by now: draw new ones
                m.build_candidates(m.grid_m, verbose=False)
                book = cs._LazyEvaluations(m, 200)
                ev = book.results()
                if not ev:
                    break
            b = max(ev, key=key)
            k, S = int(b['node']), np.asarray(b['classes'], bool).copy()
            n = m.add_site(k, S)
            book.update(k)
            used += n
            recs.append(dict(node=k, classes=S, n=n, used=used, P=m.lcc_frac, C=m.cov_frac))
        return recs, True


def processed_comparison_cities():
    """Cities of the comparison that have a processed file."""
    return [p for p in comparison_cities()[0] if os.path.exists(os.path.join(PROCESSED, f'{p}.npz'))]


def versus(q, a, b, country, col='P', n_boot=N_BOOT):
    """Cities in which rule a is ahead of rule b, and one vote per country. A city in which both hold 95% is a tie."""
    x, y = q[q.rule == a].set_index('place')[col], q[q.rule == b].set_index('place')[col]
    d = pd.DataFrame(dict(a=x, b=y)).dropna()
    if d.empty:
        return None
    both = (d.a >= TARGET) & (d.b >= TARGET) if col == 'P' else pd.Series(False, index=d.index)
    diff = (d.a - d.b).where(~both, 0.0)
    e = pd.DataFrame(dict(diff=diff, country=[country.get(p, '') for p in d.index]))
    v = np.sign(e.assign(w=np.sign(e['diff'].where(e['diff'].abs() > 1e-9, 0))).groupby('country').w.sum())
    lo, hi = bootstrap(lambda s: (s['diff'] > 1e-9).mean(), e, n_boot)
    win, lose = int((v > 0).sum()), int((v < 0).sum())
    return dict(cities=len(d), larger=int((diff > 1e-9).sum()), smaller=int((diff < -1e-9).sum()),
                ties=int((diff.abs() <= 1e-9).sum()), both95=int(both.sum()), median=float(diff.median()),
                countries=f'{win}:{lose}', p=float(binomtest(win, win + lose).pvalue) if win + lose else np.nan,
                lo=lo, hi=hi)


# ---------------------------------------------------------------------------------------------------------------
# Prices: the rules at equal total cost
# ---------------------------------------------------------------------------------------------------------------
# ---- 5b. the rules at equal total cost
# price of one amenity (the numbers are illustrative; only their ratios count)
PRICES = {'Healthcare': 10.0, 'Education & childcare': 10.0, 'Culture & community': 5.0, 'Green space': 5.0,
         'Food supply': 2.0, 'Everyday services': 2.0, 'Transit': 1.0}


@city_job
def prices_city(job):
    """Two sets of prices: 'tiered' is the table PRICES, and 'scarcity' is inversely proportional to the number of
    amenities of the need in the city. The rules maximize their gain per unit of price. For comparison they are
    also run as in the paper, with the gain per amenity, and stopped at the same total cost."""
    city, cfg, names, cd, w, active = load_city(job['place'])
    f_idx, lab, first, inside = amenities_of(city, active, cfg['basket'])
    per = np.bincount(lab[inside], minlength=len(names)).astype(float)
    k, W = minutes_per_meter(cfg), float(w.sum())
    C0, P0 = coverage_and_largest(city.A, np.where(active, cd.max(0) * k, np.inf) <= MINUTES, w, W)
    rows, top = [], max(job['budgets'])
    runner = GreedyRunner(city, cd, w, active, cfg, names)
    for cname in ('tiered', 'scarcity'):
        cost = np.array([PRICES.get(n, 1.0) for n in names]) if cname == 'tiered' else 1.0 / np.maximum(per, 1.0)
        cost = cost / cost.mean()
        total = float((per * cost).sum())                      # what the existing amenities would cost
        for rule in ('connector', 'coverage', 'connector per amenity', 'coverage per amenity'):
            aware, gain = 'per amenity' not in rule, rule.split()[0]

            def key(r):                                        # what the rule maximizes at a candidate site
                price = float(cost[np.asarray(r['classes'], bool)].sum()) if aware else float(r['n_services'])
                if gain == 'connector':
                    return r['lcc_gain'] / price, r['reconnected'] / price, r['cov_gain'] / price
                return r['cov_gain'] / price, r['lcc_gain'] / price
            recs, finished = runner.run(key, lambda used, rr: spent_total(rr, cost) >= top * total)
            c = np.cumsum([float(cost[r['classes']].sum()) for r in recs]) if recs else np.zeros(0)
            for b in job['budgets']:
                i = int(np.searchsorted(c, b * total + 1e-9, side='right')) - 1
                cut = not finished and i == len(recs) - 1          # stopped by the time limit before this budget
                rows.append(dict(place=city.place, costs=cname, rule=rule, budget=b, existing=int(inside.sum()),
                                 C0=C0, P0=P0, P=np.nan if cut else (recs[i]['P'] if i >= 0 else P0),
                                 C=np.nan if cut else (recs[i]['C'] if i >= 0 else C0),
                                 added=recs[i]['used'] if i >= 0 else 0))
    return pd.DataFrame(rows)


def spent_total(recs, cost):
    """Cost of all additions so far. The sum is stored with the last step, so it is not computed again and again."""
    if not recs:
        return 0.0
    if 'spent' not in recs[-1]:
        recs[-1]['spent'] = (recs[-2]['spent'] if len(recs) > 1 else 0.0) + float(cost[recs[-1]['classes']].sum())
    return recs[-1]['spent']


def prices(m, workers=4, places=None, budgets=(0.02, 0.05, 0.10)):
    """prices_city() for all cities of the comparison."""
    places = places or processed_comparison_cities()
    run_cities('prices', prices_city, places, workers, m, extra=dict(budgets=budgets), tasks=2)
    prices_summary(m)


def prices_summary(m):
    """Connector against the coverage rule at the same total price."""
    T = collect('prices')
    if T.empty:
        return
    country = dict(zip(m.place, m.country))
    T.to_csv(out_path('prices_per_city.csv'), index=False)
    say('', f'## The rules at equal total cost ({T.place.nunique()} comparison cities)',
        '  Prices, tiered: ' + ', '.join(f'{k} {v:g}' for k, v in PRICES.items())
        + '; scarcity: inverse to the number of amenities in the city.',
        '  Budget: a share of what the existing amenities would cost at the same prices.')
    rows = []
    for (cn, b), q in T.groupby(['costs', 'budget']):
        for tag, a, z in (('both rules count costs', 'connector', 'coverage'),
                          ('both rules count amenities', 'connector per amenity', 'coverage per amenity')):
            v = versus(q, a, z, country)
            vc = versus(q, a, z, country, col='C')
            rows.append(dict(costs=cn, budget=b, comparison=tag, P_connector=q[q.rule == a].P.median(),
                             P_coverage=q[q.rule == z].P.median(), **v, C_lower=vc['smaller'], C_higher=vc['larger'],
                             C_median=vc['median']))
            say(f'  {cn}, +{b:.0%}, {tag}: P_inf {q[q.rule == a].P.median():.2f} vs {q[q.rule == z].P.median():.2f}; '
                f'connector ahead in {v["larger"]}, behind in {v["smaller"]}, {v["ties"]} ties; median lead '
                f'{100 * v["median"]:.1f} points; countries {v["countries"]} (p={v["p"]:.2g}); coverage lower in '
                f'{vc["smaller"]}, higher in {vc["larger"]}')
    pd.DataFrame(rows).to_csv(out_path('prices_summary.csv'), index=False)


# ---------------------------------------------------------------------------------------------------------------
# Missing amenities: sites chosen on a thinned map and evaluated on the full map
# ---------------------------------------------------------------------------------------------------------------
# ---- 5a. a plan chosen on an incomplete map, judged on the full map
@city_job
def missing_amenities_city(job):
    """Deletes a share of the amenities at random, lets both rules choose their sites on this map, and then adds
    the sites to the full map."""
    city, cfg, names, cd, w, active = load_city(job['place'])
    f_idx, lab, first, inside = amenities_of(city, active, cfg['basket'])
    ex, k, W = int(inside.sum()), minutes_per_meter(cfg), float(w.sum())
    C0, P0 = coverage_and_largest(city.A, np.where(active, cd.max(0) * k, np.inf) <= MINUTES, w, W)
    rows = []

    def judge(recs, finished, budget):
        """Coverage and largest area when the chosen sites are added to the full map."""
        use = [r for r in recs if r['used'] <= budget * ex + 1e-9]
        if not finished and len(use) == len(recs):
            return np.nan, np.nan, np.nan                          # stopped by the time limit before this budget
        d = cd.copy()
        for c in range(len(names)):
            src = [r['node'] for r in use if r['classes'][c]]
            if src:
                d[c] = np.minimum(d[c], distance_from(city.A, src))
        C, P = coverage_and_largest(city.A, np.where(active, d.max(0) * k, np.inf) <= MINUTES, w, W)
        return C, P, use[-1]['used'] if use else 0
    top = max(job['budgets'])
    for frac, reps in job['fracs']:
        for rep in range(1, reps + 1):
            rng = np.random.default_rng([city_seed(city.place), int(1000 * frac), rep])
            keep = rng.random(f_idx.size) >= frac
            if frac == 0:
                cdt = cd
            else:
                cdt = np.array([
                    distance_from(
                        city.A,
                        np.concatenate([mn._entry_nodes(city, f)
                                        for f in f_idx[keep & (lab == c)]] or [np.zeros(0, int)]))
                    for c in range(len(names))
                ])
            runner = GreedyRunner(city, cdt, w, active, cfg, names)
            for rule in ('connector', 'coverage'):
                recs, finished = runner.run(cs._key(rule), lambda used, r: used >= top * ex)
                for b in job['budgets']:
                    C, P, n = judge(recs, finished, b)
                    rows.append(dict(place=city.place, deleted=frac, rep=rep, rule=rule, budget=b, existing=ex,
                                     used=n, C0=C0, P0=P0, C=C, P=P))
    return pd.DataFrame(rows)


def missing_amenities(m, workers=4, places=None, fracs=((0.0, 1), (0.1, 1), (0.2, 1), (0.3, 1)),
                      budgets=(0.02, 0.05, 0.10)):
    """missing_amenities_city() for all cities of the comparison."""
    places = places or processed_comparison_cities()
    run_cities('missing_amenities', missing_amenities_city, places, workers, m,
               extra=dict(fracs=fracs, budgets=budgets), tasks=2)
    missing_amenities_summary(m)


def missing_amenities_summary(m):
    """How much of the gain is lost when the sites are chosen on a map with missing amenities, and which rule is
    ahead."""
    T = collect('missing_amenities')
    if T.empty:
        return
    country = dict(zip(m.place, m.country))
    say('', f'## Sites chosen on a map with missing amenities ({T.place.nunique()} comparison cities)')
    T.to_csv(out_path('missing_amenities_per_city.csv'), index=False)
    # with 0% deleted, the runs must repeat the stored runs of the pipeline
    runs, dev = stored_runs(), []
    for r in T[T.deleted == 0].itertuples():
        s, ex = runs.get(r.place, (None, np.nan))
        s = s[s.strategy == r.rule].sort_values('step') if s is not None else None
        if s is not None and len(s) and np.isfinite(ex):
            dev.append(abs(at_budget(s, ex, r.budget)[0] - r.P))
    dev = np.array(dev)[np.isfinite(dev)] if dev else np.zeros(0)
    if len(dev):
        say(f'  Check: without deletions the stored runs are repeated (largest difference in P_inf {dev.max():.1e}, '
            f'{len(dev)} comparisons)')
    G = T.groupby(['place', 'deleted', 'rule', 'budget'], as_index=False)[['P0', 'C0', 'P', 'C']].mean()
    rows = []
    for (b, fr), q in G.groupby(['budget', 'deleted']):
        full = G[(G.budget == b) & (G.deleted == 0)]
        r = dict(budget=b, deleted=fr)
        for rule in ('connector', 'coverage'):
            a, z = q[q.rule == rule].set_index('place'), full[full.rule == rule].set_index('place')
            r.update({f'P_{rule}': a.P.median(), f'C_{rule}': a.C.median(),
                      f'gain_kept_{rule}': ((a.P - a.P0) / (z.P - z.P0).where((z.P - z.P0) > 0.01)).median()})
        v = versus(q, 'connector', 'coverage', country)
        r.update(v or {})
        rows.append(r)
        say(f'  +{b:.0%}, {fr:.0%} deleted: P_inf connector {r["P_connector"]:.2f}, coverage rule '
            f'{r["P_coverage"]:.2f}; gain kept against the plan from the full map {pct(r["gain_kept_connector"])} / '
            f'{pct(r["gain_kept_coverage"])}; connector ahead in {v["larger"]}, behind in {v["smaller"]}, '
            f'{v["ties"]} ties ({v["both95"]} at 95%), median lead {100 * v["median"]:.1f} points; countries '
            f'{v["countries"]} (p={v["p"]:.2g})')
    pd.DataFrame(rows).to_csv(out_path('missing_amenities_summary.csv'), index=False)


# ---------------------------------------------------------------------------------------------------------------
# Exact solutions in small cities
# ---------------------------------------------------------------------------------------------------------------
# ---- 5c. exact solutions in small cities
@city_job
def exact_city(job):
    """Tries every ordered pair of candidate sites, and every triple if there are at most n3 candidates. The order
    counts because a site only receives the needs that are still missing there. Each greedy rule is compared with
    the best choice that uses no more amenities than the rule."""
    t0 = time.time()
    city, cfg, names, cd, w, active = load_city(job['place'])
    model = connector_model(city, cd, w, active, cfg, names)
    n, W = model.cand.size, model.W
    P0, C0 = model.lcc_frac, model.cov_frac
    depth = 3 if n <= job['n3'] else 2
    base = dict(place=city.place, candidates=int(n), nodes=int(active.sum()), P0=P0, C0=C0)
    greedy = {}
    for rule in ('connector', 'coverage'):
        model.reset()
        used, path = 0, []
        for _ in range(depth):
            ev = [r for r in model.evaluate_all() if r['cov_gain'] > 0]
            if not ev:
                break
            for r in ev:                       # the gain as in connector_sites._LazyEvaluations
                r['lcc_gain'] = max(0.0, r['new_cluster'] - model.L)
            b = max(ev, key=cs._key(rule))
            used += model.add_site(int(b['node']), b['classes'])
            path.append((used, model.lcc_frac, model.cov_frac))
        greedy[rule] = path
    best = {}  # best[number of sites][number of amenities] = best P with its C, best C with its P

    def add(dep, cost, P, C):
        d = best.setdefault(dep, {})
        a = d.get(cost)
        if a is None:
            d[cost] = [P, C, C, P]
            return
        if P > a[0] + 1e-15 or (abs(P - a[0]) <= 1e-15 and C > a[1]):
            a[0], a[1] = P, C
        if C > a[2] + 1e-15 or (abs(C - a[2]) <= 1e-15 and P > a[3]):
            a[2], a[3] = C, P

    def search(level, used):
        L, cov = model.L, model.cov_frac
        stop = time.time() - t0 > job['limit_s']
        for ci in range(n):
            r = model.evaluate(ci)
            if r is None:
                continue
            add(level, used + r['n_services'], max(L, r['new_cluster']) / W, cov + r['cov_gain'] / W)
        if level == depth or stop:
            return not stop
        # try every site at this place of the sequence, and take it back before the next one
        keep = (model.dmat.copy(), model.maxd.copy(), model.occ.copy(), model.labels.copy(), model.comp_w.copy(),
                model.L)
        for ci in range(n):
            if model.occ[model.cand[ci]]:
                continue
            c = model.add_site(int(model.cand[ci]))
            if c and not search(level + 1, used + c):
                return False
            model.dmat, model.maxd, model.occ, model.labels, model.comp_w, model.L = (
                x.copy() if hasattr(x, 'copy') else x for x in keep)
        return True
    model.reset()
    done = search(1, 0)
    rows = []
    for rule, path in greedy.items():
        for dep in range(2, depth + 1):
            if len(path) < dep or dep not in best:
                continue
            used, P, C = path[dep - 1]
            front = [v for d in range(1, dep + 1) for c, v in best.get(d, {}).items() if c <= used]
            bP, bC = max(front, key=lambda v: (v[0], v[1])), max(front, key=lambda v: (v[2], v[3]))
            rows.append(dict(base, rule=rule, sites=dep, complete=bool(done), amenities=used, P_greedy=P, C_greedy=C,
                             P_best=max(bP[0], P0), C_of_P_best=bP[1], C_best=bC[2], P_of_C_best=bC[3],
                             seconds=round(time.time() - t0, 1)))
    return pd.DataFrame(rows)


def exact(m, workers=4, places=None, n_cities=80, n3=60, n2=300, limit_s=2400):
    """80 random small cities in which less than 90% of the residents are connected. The number of candidate sites is
    estimated from the area that is not covered yet: n3 is the largest number for triples, n2 the one for pairs."""
    if places is None:
        d = m[m.main & (m.largest_cluster < 0.9) & (m.coverage > 0.02)].copy()
        area = pd.to_numeric(d.get('area_km2', d.get('ghsl_area_km2')), errors='coerce')
        d['cells'] = area * 4 * (1 - d.coverage)                       # 500 m cells
        rng, places = np.random.default_rng(SEED), []
        for inc in INCOME_ORDER:
            q = d[(d.income == inc)]
            for lo, hi, want in ((8, n3, n_cities // 8), (n3, n2, n_cities // 8)):
                z = sorted(q[(q.cells >= lo) & (q.cells < hi)].place)
                places += [str(x) for x in rng.permutation(z)[:want]]
        places = [p for p in places if os.path.exists(os.path.join(PROCESSED, f'{p}.npz'))]
    run_cities('exact', exact_city, places, workers, m, extra=dict(n3=n3, limit_s=limit_s), tasks=1)
    exact_summary(m)


def exact_summary(m):
    """How close the greedy rules come to the best possible choice."""
    T = collect('exact')
    if T.empty:
        return
    T = T[to_bool(T.complete)]
    T.to_csv(out_path('exact_per_city.csv'), index=False)
    say('', f'## The greedy rules against the best possible choice in {T.place.nunique()} small cities')
    for dep in sorted(T.sites.unique()):
        a, b = (T[(T.sites == dep) & (T.rule == 'connector')].copy(),
                T[(T.sites == dep) & (T.rule == 'coverage')].copy())
        a['kept'] = (a.P_greedy - a.P0) / (a.P_best - a.P0).where(a.P_best - a.P0 > 1e-9)
        b['kept'] = (b.C_greedy - b.C0) / (b.C_best - b.C0).where(b.C_best - b.C0 > 1e-9)
        say(f'  {dep} sites, {len(a)} cities (candidates: median {a.candidates.median():.0f}, largest '
            f'{a.candidates.max():.0f}):')
        say(f'    connector: {pct(a.kept.median())} of the best possible gain in P_inf in the median city (10th '
            f'percentile {pct(a.kept.quantile(.1))}); the best choice itself in {int((a.kept > 1 - 1e-6).sum())} of '
            f'{len(a)}')
        say(f'    coverage rule: {pct(b.kept.median())} of the best possible gain in C (10th percentile '
            f'{pct(b.kept.quantile(.1))}); the best choice in {int((b.kept > 1 - 1e-6).sum())} of {len(b)}')
        # do the two goals still differ when both are solved exactly?
        j = a.set_index('place')
        d1 = j.P_best - j.P_of_C_best
        say('    solved exactly with the same number of amenities, the choice for connectivity holds more residents '
            f'in one area than the choice for coverage in {int((d1 > 1e-9).sum())} of {len(j)} cities (median '
            f'{100 * d1.median():.1f}, mean {100 * d1.mean():.1f} points) and covers '
            f'{100 * (j.C_best - j.C_of_P_best).median():.1f} points fewer (median)')


# ---------------------------------------------------------------------------------------------------------------
# The connector with sites that join two areas without a new resident
# ---------------------------------------------------------------------------------------------------------------
BRIDGE_ROOT = os.path.join(OUT, 'bridges', 'runs')
BRIDGE_HOURS = 1.0                    # time limit per city, as in the stored runs


def bridges_city(place):
    """The connector with bridge sites in one city."""
    t0 = time.time()
    cs.ALLOW_BRIDGES = True
    try:
        mn.run_interventions(place, strategies=('connector',), time_limit_s=BRIDGE_HOURS * 3600, out_root=BRIDGE_ROOT,
                             verbose=False)
        return dict(place=place, status='ok', minutes=round((time.time() - t0) / 60, 1))
    except Exception as e:
        return dict(place=place, status=f'{type(e).__name__}: {e}', minutes=round((time.time() - t0) / 60, 1))


def bridges(m, workers=4, places=None):
    """Repeats the connector runs of the comparison cities, and of the cities whose stored run stopped because no site
    brought a new resident (Santos)."""
    comp, _ = comparison_cities()
    extra = []
    f = out_path('connector_runs.csv')
    if not os.path.exists(f):
        unfinished_runs(m, workers)
    if os.path.exists(f):
        u = pd.read_csv(f)
        extra = u[u.why.str.startswith('stalled')].place.tolist()
    places = places or sorted(set(comp) | set(extra))
    runs = stored_runs()
    est = sum(float(runs[p][0].query('strategy == "connector"').seconds.max()) for p in places
              if p in runs and 'seconds' in runs[p][0])
    size = dict(zip(m.place, m.nodes_active))
    places = sorted(places, key=lambda p: -float(size.get(p, 0) or 0))          # the largest first
    done = [p for p in places if os.path.exists(os.path.join(BRIDGE_ROOT, p, 'strategy_summary.csv'))]
    print(f'{len(places)} cities ({len(done)} done earlier). Their stored runs took {est / 3600:.1f} h, so expect '
          f'about {est / 3600 / max(workers, 1):.1f} h with {workers} workers.', flush=True)
    log = out_path('log.csv', 'bridges')
    for r in run_parallel(bridges_city, [p for p in places if p not in done], workers, tasks_per_worker=1):
        pd.DataFrame([r]).to_csv(log, mode='a', header=not os.path.exists(log), index=False)
        print(f"  {r['place']}: {r['status']} ({r.get('minutes', '?')} min)", flush=True)
    return bridges_summary(m)


def bridges_summary(m):
    """The runs with bridge sites against the stored runs."""
    if not os.path.isdir(BRIDGE_ROOT):
        return None
    say('', '## The connector with sites that join areas without a new resident')
    rows = []
    for d in sorted(glob.glob(os.path.join(BRIDGE_ROOT, '*', 'strategy_steps.csv'))):
        p = os.path.basename(os.path.dirname(d))
        new = pd.read_csv(d)
        new = new[new.strategy == 'connector'].sort_values('step')
        old, ex = rule_steps(p, 'connector')
        if old is None or not len(new):
            continue
        a = old[old.step > 0].node.dropna().astype(int).tolist()          # step 0 is the start (no site)
        b = new[new.step > 0].node.dropna().astype(int).tolist()
        k = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), None)
        nb = int(((new.coverage_frac.diff() <= 1e-12) & (new.lcc_frac.diff() > 1e-12)).sum()) \
            if 'coverage_frac' in new else np.nan

        def d95(df):
            h = np.flatnonzero(df.lcc_frac.to_numpy() >= TARGET)
            return float(df.services_cum.iloc[h[0]] / ex) if h.size and ex > 0 else np.inf

        r = dict(
            place=p, existing=ex, bridge_steps=nb, same_sites=(k is None and len(a) == len(b)),
            first_different_step=((k + 1) if k is not None
                                  else (min(len(a), len(b)) + 1 if len(a) != len(b) else np.nan)),
            D95_old=d95(old), D95_new=d95(new),
            P_end_old=float(old.lcc_frac.iloc[-1]), P_end_new=float(new.lcc_frac.iloc[-1]),
            stopped_new=(str(new['stopped'].dropna().iloc[0])
                         if 'stopped' in new and new['stopped'].notna().any() else ''))
        for bud in SMALL_BUDGETS:
            r[f'P_old_{int(bud * 100)}'] = at_budget(old, ex, bud)[0]
            r[f'P_new_{int(bud * 100)}'] = at_budget(new, ex, bud)[0]
        rows.append(r)
    T = pd.DataFrame(rows)
    if T.empty:
        say('  no finished runs yet')
        return None
    T.to_csv(out_path('bridges_per_city.csv'), index=False)
    ch = T[~T.same_sites]
    say(f'  {len(T)} cities. Same sites as in the stored run in {int(T.same_sites.sum())}; at least one such site in '
        f'{int((T.bridge_steps > 0).sum())}.')
    fin = np.isfinite(T.D95_old) & np.isfinite(T.D95_new)
    if fin.any():
        rel = (T.D95_new[fin] / T.D95_old[fin] - 1)
        say(f'  D95 where both reach 95% ({int(fin.sum())} cities): median change {rel.median():+.1%}, largest '
            f'decrease {rel.min():+.1%}, largest increase {rel.max():+.1%}.')
    say(f'  Reach 95% only with bridges: {list(T.place[~np.isfinite(T.D95_old) & np.isfinite(T.D95_new)])}; '
        f'only without: {list(T.place[np.isfinite(T.D95_old) & ~np.isfinite(T.D95_new)])}')
    for bud in SMALL_BUDGETS:
        k = f'{int(bud * 100)}'
        dd = (T[f'P_new_{k}'] - T[f'P_old_{k}']).dropna()
        say(f'    +{k}%: P_inf changes in {int((dd.abs() > 1e-9).sum())} of {len(dd)} cities; median '
            f'{dd.median():+.4f}, range {dd.min():+.3f} to {dd.max():+.3f}')
    if len(ch):
        say('  Cities whose sites change: ' + '; '.join(
            f'{r.place} (from step {r.first_different_step:.0f}; D95 {r.D95_old:.3f} -> {r.D95_new:.3f})'
            for _, r in ch.iterrows()))
    return T


# ---------------------------------------------------------------------------------------------------------------
# Check of the fast update
# ---------------------------------------------------------------------------------------------------------------
FIELDS = ('cov_gain', 'new_cluster', 'reconnected', 'n_services')      # what is stored for every candidate


def update_check_city(job):
    """After every addition, all stored candidates are compared with a new evaluation from scratch."""
    place, rules, max_steps, max_min = job['place'], job['rules'], job['max_steps'], job['max_minutes']
    out = []
    try:
        city = mn.City(mn.npz_path(place, PROCESSED))
        cfg = dict(mn.MAIN)
        names, cd = city.class_dist(cfg['basket'])
        w, active, _ = city.weights(cfg['weight'], cfg['boundary'])
        D = cfg['speed_kmh'] * 1000.0 / 60.0 * cfg['minutes']
        s, _ex = runs_of(place)
        grid_m = float(
            s.grid_m.dropna().iloc[0]) if s is not None and 'grid_m' in s and s.grid_m.notna().any() else None
        if grid_m is None:
            a_km2 = (city.meta.get('area_km2') or {}).get(cfg['boundary'])
            area = a_km2 if a_km2 else np.prod(np.ptp(city.coords[active], axis=0)) / 1e6
            grid_m = float(max(500.0, np.sqrt(area * 1e6 / 15000)))
        for rule in rules:
            t0 = time.time()
            model = cs.ConnectorModel(city.stub_graph(), cd.copy(), w, D, 'bottleneck', active=active)
            model.build_candidates(grid_m, verbose=False)
            book = cs._LazyEvaluations(model, verify_every=0)
            nodes, checks, bad, refreshed, changed = [], 0, 0, 0, 0
            while model.lcc_frac < TARGET and len(nodes) < max_steps and time.time() - t0 < max_min * 60:
                evals = book.results()
                if not evals:
                    break
                best = max(evals, key=cs._key(rule))
                k = int(best['node'])
                before = [None if r is None else (r['new_cluster'], r['reconnected']) for r in book.cache]
                # candidates near the new site are evaluated again in full by the update, the others are only
                # refreshed
                margin = 1.01 * model.D + 50.0
                near = set(
                    ci for ci in model.cand_tree.query_ball_point(model.g.coords[k],
                                                                  float(model.cand_r.max()) + margin)
                    if np.hypot(*(model.g.coords[model.cand[ci]] - model.g.coords[k])) <= model.cand_r[ci] + margin)
                model.add_site(k, best['classes'])
                book.update(k)
                nodes.append(k)
                for ci in range(len(book.cache)):
                    full, c = model.evaluate(ci), book.cache[ci]
                    checks += 1
                    same = (full is None and c is None) or (
                        full is not None and c is not None and all(full[f] == c[f] for f in FIELDS))
                    if not same:
                        bad += 1
                        book.cache[ci] = full
                    if ci not in near and c is not None and before[ci] is not None:
                        refreshed += 1
                        changed += (c['new_cluster'], c['reconnected']) != before[ci]
            old, _e = rule_steps(place, rule)
            ref = old[old.step > 0].node.dropna().astype(int).tolist() if old is not None else []   # step 0: no site
            k = min(len(ref), len(nodes))
            out.append(dict(place=place, rule=rule, candidates=int(model.cand.size), steps=len(nodes),
                            comparisons=checks, mismatches=bad, distant_refreshed=int(refreshed),
                            cached_numbers_changed=int(changed),
                            same_as_published_run=(ref[:k] == nodes[:k]) if k else np.nan, compared_steps=k,
                            minutes=round((time.time() - t0) / 60, 1)))
    except Exception as e:
        out.append(dict(place=place, rule='error', error=f'{type(e).__name__}: {e}'))
    return out


def update_check(m, workers=4, places=None, n=8, max_steps=300, max_minutes=40, rules=('connector', 'coverage')):
    """Eight comparison cities of the smaller half, because the full evaluation is slow."""
    comp, _ = comparison_cities()
    size = m.set_index('place').nodes_active
    c = sorted([p for p in comp if p in size.index], key=lambda p: size[p])
    pick = [c[int(i)] for i in np.unique(np.linspace(0, max(len(c) // 2, 1) - 1, n).round())] if c else []
    pick = places or pick
    print(f'Cities: {pick}', flush=True)
    out = []
    for res in run_parallel(update_check_city,
                            [dict(place=p, rules=rules, max_steps=max_steps, max_minutes=max_minutes) for p in pick],
                            workers, tasks_per_worker=1):
        out += res
        for r in res:
            print(f"  {r}", flush=True)
    T = pd.DataFrame(out)
    T.to_csv(out_path('update_check.csv'), index=False)
    return update_check_summary()


def update_check_summary(m=None):
    """Number of comparisons and of differences."""
    f = out_path('update_check.csv')
    if not os.path.exists(f):
        return None
    T = pd.read_csv(f)
    ok = T[T.rule != 'error']
    say('', '## The fast update against a full evaluation of every candidate after every addition')
    say(f'  {ok.place.nunique()} cities, {len(ok)} runs, {int(ok.steps.sum()):,} steps, '
        f'{int(ok.comparisons.sum()):,} comparisons: {int(ok.mismatches.sum())} mismatches. Distant candidates '
        f'refreshed without a full evaluation: {int(ok.distant_refreshed.sum()):,}, of which '
        f'{int(ok.cached_numbers_changed.sum()):,} changed their numbers (areas that grew or a new largest area). '
        f'Same sites as in the stored runs: {int((ok.same_as_published_run == True).sum())} of '
        f'{int(ok.same_as_published_run.notna().sum())} runs.')
    if (T.rule == 'error').any():
        say('  errors: ' + '; '.join(f'{r.place}: {r.error}' for _, r in T[T.rule == 'error'].iterrows()))
    return T


if __name__ == '__main__':
    command_line(
        'placement_tests', __doc__,
        [prices_summary, missing_amenities_summary, exact_summary, bridges_summary, update_check_summary], {
            'prices': prices, 'missing-amenities': missing_amenities, 'exact': exact, 'bridges': bridges,
            'update-check': update_check
        })
