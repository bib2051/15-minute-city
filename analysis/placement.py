"""
placement.py - the five placement rules compared (Section II C, Appendix G, Fig. 5, Tables XII and XIII).

The runs themselves are made by the pipeline (run_pipeline.py interventions) and are read from Results/Interventions/.

    compare_rules               amenities that each rule needs for 95% of the residents, and small budgets, with
                                tests that treat the cities of one country as related
    crossing_one_half           which cities reach P_inf(15) = 0.5 with 1, 2, 5 and 10% more amenities under each rule
    well_mapped_cities          the comparison in the cities without a quality flag
    critical_time_and_lead      does the critical time predict the lead of the connector over the coverage rule?
    gains_by_budget             largest area and coverage with 5 to 20% more amenities, and the needs that are added
    savings_of_the_connector    how many amenities the connector saves

    python analysis/placement.py
"""
import os

import numpy as np
import pandas as pd

from common import (
    INCOME_ORDER, INCOME_SHORT, MINUTES, N_BOOT, NEEDS, R, RULES, TARGET, at_budget, bootstrap,
    command_line, comparison_cities, country_sign_test, median_interval, out_path, pct, rank_partial,
    rule_steps, safe_name, say, share_interval, sign_test, stored_runs, to_bool
)
from distance import largest_piece

def whole(x):
    """A number as text without decimals."""
    return 'n/a' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{int(x)}'


def country_of(m):
    """Country of a city."""
    return dict(zip(m.place, m.country))


def runs_of(place):
    """Steps of all rules in one city, and the number of existing amenities."""
    return stored_runs().get(place, (None, np.nan))


def budget_table(places, budgets, rules=RULES):
    """Largest area P and coverage C of every city, rule and budget (P0 and C0 before any addition)."""
    rows = []
    for p in places:
        s, ex = runs_of(p)
        if s is None:
            continue
        for rule in rules:
            df = s[s.strategy == rule].sort_values('step')
            if not len(df):
                continue
            P0 = float(df.lcc_frac.iloc[0])
            C0 = float(df.coverage_frac.iloc[0]) if 'coverage_frac' in df else np.nan
            for b in budgets:
                P, C, used = at_budget(df, ex, b)
                rows.append(dict(place=p, rule=rule, budget=b, existing=ex, P0=P0, C0=C0, P=P, C=C, used=used))
    return pd.DataFrame(rows)


def head_to_head(B, a, b, budget, countries, n_boot=N_BOOT):
    """Rule a against rule b at one budget. A run stops at 95%, so a city in which both rules have reached 95% is a
    tie."""
    x = B[(B.rule == a) & (B.budget == budget)].set_index('place')
    y = B[(B.rule == b) & (B.budget == budget)].set_index('place')
    idx = x.P.dropna().index.intersection(y.P.dropna().index)
    if not len(idx):
        return {}
    X, Y = x.loc[idx], y.loc[idx]
    done = (X.P >= TARGET - 1e-9) & (Y.P >= TARGET - 1e-9)
    dP = (X.P - Y.P).where(~done, 0.0)
    dC = (X.C - Y.C).where(~done, 0.0)
    cs_ = [countries.get(p, p) for p in idx]
    share, lo, hi = share_interval((dP > 1e-12).to_numpy(), cs_, n_boot)
    cw, cl, ct, cp = country_sign_test(dP.to_numpy(), cs_)
    win, lose = int((dP > 1e-12).sum()), int((dP < -1e-12).sum())
    nd = ~done
    return dict(rule=a, versus=b, budget=budget, cities=len(idx), both_at_target=int(done.sum()),
                larger_P=win, equal_P=int(len(idx) - win - lose), smaller_P=lose, share_larger=share,
                share_larger_lo=lo, share_larger_hi=hi, sign_test_p=sign_test(win, lose),
                countries_win=cw, countries_lose=cl, countries_tie=ct, country_sign_test_p=cp,
                median_dP_not_at_target=float(dP[nd].median()) if nd.any() else np.nan,
                lower_C=int((dC < -1e-12).sum()), equal_C=int((dC.abs() <= 1e-12).sum()),
                higher_C=int((dC > 1e-12).sum()),
                median_dC_not_at_target=float(dC[nd].median()) if nd.any() else np.nan)


def compare_rules(m, n_boot=N_BOOT):
    """Every pair of rules in the cities where all rules reach 95%, and the connector against the coverage rule
    with small budgets. The tests give one vote to every country or draw whole countries."""
    say('', '## The placement rules in the comparison cities')
    comp, tab = comparison_cities()
    if not comp:
        say('  no Results/strategy_measures.csv with all rules')
        return None
    countries = country_of(m)
    T = tab[tab.place.isin(comp)].drop_duplicates(['place', 'strategy'])
    rules = [r for r in RULES if r in set(T.strategy)]
    eff = T.pivot(index='place', columns='strategy', values='effort_to_target').reindex(comp)
    auc = T.pivot(index='place', columns='strategy', values='auc_to_doubling').reindex(comp)
    income = m[m.place.isin(comp)].income.value_counts()
    say(f'  {len(comp)} comparison cities in {len(set(countries.get(p, p) for p in comp))} countries (' + ', '.join(
        f'{g} {income.get(g, 0)}' for g in INCOME_ORDER) + ').')
    for r in rules:
        say(f'    {r:<10} reaches 95% in {int(eff[r].notna().sum())} of them')
    sets = {}
    rows = []
    for a in rules:
        for b in rules:
            if a == b:
                continue
            both = eff[a].notna() & eff[b].notna()
            sets[(a, b)] = frozenset(eff.index[both])
            ea, eb = eff.loc[both, a], eff.loc[both, b]
            ok = auc[a].notna() & auc[b].notna()
            ua, ub = auc.loc[ok, a], auc.loc[ok, b]
            rows.append(dict(rule=a, versus=b, cities_both_reached=int(both.sum()), fewer=int((ea < eb).sum()),
                             equal=int((ea == eb).sum()), more=int((ea > eb).sum()),
                             median_effort_ratio=float((ea / eb).median()) if both.any() else np.nan,
                             cities_auc=int(ok.sum()), auc_higher=int((ua > ub).sum()),
                             auc_equal=int((ua == ub).sum()), auc_lower=int((ua < ub).sum())))
    P = pd.DataFrame(rows)
    P.to_csv(out_path('rules_counts.csv'), index=False)
    same = len(set(sets.values())) == 1
    allr = eff.notna().all(axis=1)
    none = eff.index[~eff.notna().any(axis=1)].tolist()
    say(f'  Cities where every rule reaches 95%: {int(allr.sum())}. The cities where both rules of a pair reach it '
        f'are {"the same" if same else "not the same"} for every pair.')
    say(f'  No rule reaches 95% in: {none}')
    for p in none:
        s = largest_piece(p)['piece1_share']
        say(f'    {p}: the largest piece of the street network inside the center holds {pct(s, 1)} of residents')
    for _, r in P[P.rule == 'connector'].iterrows():
        say(f'  connector vs {r.versus:<9}: fewer amenities to 95% in {r.fewer} of {r.cities_both_reached} '
            f'({pct(r.fewer / r.cities_both_reached)}), equal {r.equal}, more {r.more}; median ratio '
            f'{r.median_effort_ratio:.3f}; larger area under the curve in {r.auc_higher} of {r.cities_auc} '
            f'({pct(r.auc_higher / r.cities_auc)})')
    # the same with the cities of one country treated as related
    out = []
    for what, M, better in (('fewer amenities to 95%', eff, lambda a, b: b - a),
                            ('larger area under the curve', auc, lambda a, b: a - b)):
        for b in rules[1:]:
            ok = M['connector'].notna() & M[b].notna()
            dd = better(M.loc[ok, 'connector'], M.loc[ok, b])
            cs_ = [countries.get(p, p) for p in dd.index]
            share, lo, hi = share_interval((dd > 0).to_numpy(), cs_, n_boot)
            cw, cl, ct, cp = country_sign_test(dd.to_numpy(), cs_)
            win, lose = int((dd > 0).sum()), int((dd < 0).sum())
            out.append(dict(measure=what, versus=b, cities=int(ok.sum()), countries=len(set(cs_)), wins=win,
                            losses=lose, share=share, lo=lo, hi=hi, sign_test_p=sign_test(win, lose),
                            countries_win=cw, countries_lose=cl, countries_tie=ct, country_sign_test_p=cp))
    Q = pd.DataFrame(out)
    Q.to_csv(out_path('rules_country_tests.csv'), index=False)
    say('  Connector against each rule: share of cities [95% interval over countries], and one vote per country:')
    for _, r in Q.iterrows():
        say(f'    {r.measure:<28} vs {r.versus:<9}: {r.wins}/{r.cities} = {pct(r.share)} [{pct(r.lo)}, {pct(r.hi)}]; '
            f'city sign test p={r.sign_test_p:.2g}; countries {r.countries_win} win, {r.countries_lose} lose, '
            f'{r.countries_tie} tied, p={r.country_sign_test_p:.2g}')
    # small budgets
    B = budget_table(comp, (0.05, 0.10))
    H = pd.DataFrame([head_to_head(B, 'connector', b, bud, countries, n_boot) for bud in (0.05, 0.10)
                      for b in rules[1:]])
    H.to_csv(out_path('rules_at_small_budgets.csv'), index=False)
    for bud in (0.05, 0.10):
        lead = B[B.budget == bud].pivot(index='place', columns='rule', values='P').eval('connector - coverage')
        say(f'  +{bud:.0%}: the connector leads the coverage rule by more than 10 points in '
            f'{int((lead > 0.1).sum())} cities (at most {100 * lead.max():.0f} points, {lead.idxmax()}); the '
            f'coverage rule leads by at most {-100 * lead.min():.1f} points')
    say('  Small budgets, connector against each rule (cities where both rules already hold 95% count as ties):')
    for _, r in H.iterrows():
        say(f'    +{r.budget:.0%} vs {r.versus:<9}: larger P_inf in {r.larger_P}, equal {r.equal_P}, smaller '
            f'{r.smaller_P} (both at 95%: {r.both_at_target}); share larger {pct(r.share_larger)} '
            f'[{pct(r.share_larger_lo)}, {pct(r.share_larger_hi)}]; countries {r.countries_win}:{r.countries_lose} '
            f'(p={r.country_sign_test_p:.2g}); median dP {r.median_dP_not_at_target:+.3f}; coverage '
            f'lower/equal/higher {r.lower_C}/{r.equal_C}/{r.higher_C}, median dC {r.median_dC_not_at_target:+.3f}')
    return P, Q, H


SMALL_BUDGETS = (0.01, 0.02, 0.05, 0.10)


def crossing_one_half(m, budgets=SMALL_BUDGETS, n_boot=N_BOOT):
    """With a small budget, every city falls in one of four groups: it reaches P_inf(15) = 0.5 under both rules,
    under one of them, or under none."""
    say('', '## Which cities reach P_inf(15) = 0.5 with the same number of new amenities?')
    comp, _ = comparison_cities()
    countries = country_of(m)
    B = budget_table(comp, budgets, rules=('connector', 'coverage'))
    if B.empty:
        say('  no stored runs')
        return None
    rows = []
    for b in budgets:
        x = B[(B.rule == 'connector') & (B.budget == b)].set_index('place')
        y = B[(B.rule == 'coverage') & (B.budget == b)].set_index('place')
        idx = x.index.intersection(y.index)
        X, Y = x.loc[idx], y.loc[idx]
        below = X.P0 < 0.5
        known = X.P.notna() & Y.P.notna()
        c1, c2 = X.P >= 0.5, Y.P >= 0.5
        h = head_to_head(B, 'connector', 'coverage', b, countries, n_boot)
        dP = (X.P - Y.P).where(~((X.P >= TARGET - 1e-9) & (Y.P >= TARGET - 1e-9)), 0.0)[known]
        rows.append(dict(budget=b, cities=len(idx), start_below_half=int(below.sum()),
                         unknown=int((below & ~known).sum()), both=int((below & known & c1 & c2).sum()),
                         only_connector=int((below & known & c1 & ~c2).sum()),
                         only_coverage=int((below & known & ~c1 & c2).sum()),
                         neither=int((below & known & ~c1 & ~c2).sum()), median_dP=float(dP.median()),
                         q25_dP=float(dP.quantile(.25)), q75_dP=float(dP.quantile(.75)), larger=h.get('larger_P'),
                         equal=h.get('equal_P'), smaller=h.get('smaller_P'), share_larger_lo=h.get('share_larger_lo'),
                         share_larger_hi=h.get('share_larger_hi'), countries_win=h.get('countries_win'),
                         countries_lose=h.get('countries_lose'), country_p=h.get('country_sign_test_p')))
    F = pd.DataFrame(rows)
    F.to_csv(out_path('crossing_one_half.csv'), index=False)
    say(f'  {F.cities.iloc[0]} comparison cities; {F.start_below_half.iloc[0]} start below one half.')
    for _, r in F.iterrows():
        say(f'    +{r.budget:.0%}: both reach 0.5 in {whole(r.both)}, only the connector {whole(r.only_connector)}, '
            f'only coverage {whole(r.only_coverage)}, neither {whole(r.neither)}' +
            (f' (unknown {whole(r.unknown)})' if r.unknown else '') +
            f'; within-city difference in P_inf median {r.median_dP:+.3f} (IQR {r.q25_dP:+.3f} to {r.q75_dP:+.3f}); '
            f'connector larger in {whole(r.larger)}, equal {whole(r.equal)}, smaller {whole(r.smaller)}; countries '
            f'{whole(r.countries_win)}:{whole(r.countries_lose)} (p={r.country_p:.2g})')
    # the connector alone, in the large cities of the main sample
    runs = stored_runs()
    big = [p for p in m.place[m.main] if p in runs]
    rows = []
    for b in budgets:
        for p in big:
            df, ex = rule_steps(p, 'connector')
            if df is None:
                continue
            P, C, _ = at_budget(df, ex, b)
            rows.append(dict(place=p, budget=b, P0=float(df.lcc_frac.iloc[0]), P=P))
    K = pd.DataFrame(rows)
    if len(K):
        say(f'  Connector alone, the {K.place.nunique()} large cities of the main sample (those below one half at '
            f'the start):')
        for b, e in K.groupby('budget'):
            e = e[e.P0 < 0.5]
            say(f'    +{b:.0%}: {int((e.P >= 0.5).sum())} of {len(e)} cross one half ({pct((e.P >= 0.5).mean())}); '
                f'median P_inf {e.P.median():.2f}')
        K.to_csv(out_path('connector_large_cities.csv'), index=False)
    return F


def rule_table(place, tab):
    """One row per rule for one city, as in Table XII."""
    rows = []
    for rule in RULES:
        df, ex = rule_steps(place, rule)
        t = tab[(tab.place == place) & (tab.strategy == rule)]
        P10, C10, _ = at_budget(df, ex, 0.10)
        P5, C5, _ = at_budget(df, ex, 0.05)
        rows.append(dict(place=place, rule=rule, existing=ex,
                         added_to_95=float(t.services.iloc[0]) if len(t) and 'services' in t else np.nan,
                         effort_to_95=float(t.effort_to_target.iloc[0]) if len(t) else np.nan,
                         P_start=float(df.lcc_frac.iloc[0]) if df is not None else np.nan,
                         P_plus5=P5, P_plus10=P10,
                         auc=float(t.auc_to_doubling.iloc[0]) if len(t) else np.nan))
    return rows


def well_mapped_cities(m):
    """Connector against the coverage rule in the main-sample cities without a quality flag, and two example cities
    that are chosen by a rule and not by hand."""
    say('', '## Cities without a quality flag')
    comp, tab = comparison_cities()
    if not comp:
        say('  no comparison cities')
        return None
    mm = m.set_index('place')
    u = [p for p in comp if p in mm.index and bool(mm.loc[p, 'main']) and not bool(mm.loc[p, 'flagged'])]
    B = budget_table(u, (0.05, 0.10), rules=('connector', 'coverage'))
    rows = []
    for p in u:
        r = dict(place=p, income=mm.loc[p, 'income'], pop=mm.loc[p, 'pop'])
        for b in (0.05, 0.10):
            x = B[(B.place == p) & (B.budget == b)].set_index('rule').P
            con, cov = x.get('connector', np.nan), x.get('coverage', np.nan)
            done = con >= TARGET - 1e-9 and cov >= TARGET - 1e-9
            r[f'd{int(b * 100)}'] = 0.0 if done else con - cov
        s, _ = runs_of(p)
        r['P0'] = float(
            s[s.strategy == 'connector'].sort_values('step').lcc_frac.iloc[0]) if s is not None else np.nan
        rows.append(r)
    U = pd.DataFrame(rows)
    U.to_csv(out_path('well_mapped_cities.csv'), index=False)
    say(f'  {len(U)} comparison cities are in the main sample and have no quality flag.')
    for b in (5, 10):
        v = U[f'd{b}'].dropna()
        say(f'    +{b}%: connector larger P_inf in {int((v > 1e-12).sum())}, equal {int((v.abs() <= 1e-12).sum())}, '
            f'smaller {int((v < -1e-12).sum())}; median difference {v.median():+.3f}')
    picks = []
    v = U.dropna(subset=['d10']).copy()
    if len(v):
        v['dist'] = (v.d10 - v.d10.median()).abs()
        a = v.sort_values(['dist', 'pop'], ascending=[True, False]).iloc[0]
        picks.append(('A: difference at +10% closest to the median of these cities', a.place))
    h = U[U.income == 'High income'].dropna(subset=['P0'])
    if len(h):
        picks.append(('B: high-income city that starts with the smallest largest area (like Dallas)',
                      h.sort_values('P0').iloc[0].place))
    rows = []
    for rule_text, p in picks:
        say(f'  Rule {rule_text}: {p}')
        for r in rule_table(p, tab):
            rows.append(dict(rule_of_choice=rule_text, **r))
            say(f'    {r["rule"]:<10} added to 95%: {r["added_to_95"]:,.0f}  effort f {r["effort_to_95"]:.3f}  P_inf '
                f'start {r["P_start"]:.2f}  +5%: {r["P_plus5"]:.2f}  +10%: {r["P_plus10"]:.2f}  AUC {r["auc"]:.2f}')
        plot_rules(p, out_path(f'rules_{safe_name(p)}.png'))
    if rows:
        pd.DataFrame(rows).to_csv(out_path('well_mapped_examples.csv'), index=False)
    return U


def plot_rules(place, png):
    """Largest area against the effort for all rules in one city."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        s, ex = runs_of(place)
        if s is None:
            return
        fig, ax = plt.subplots(figsize=(4.0, 2.8))
        for rule, col in zip(RULES, ('#d95f02', '#1b9e77', '#7570b3', '#e7298a', '#666666')):
            df = s[s.strategy == rule].sort_values('step')
            if len(df) and 'effort' in df:
                ax.plot(df.effort, df.lcc_frac, color=col, lw=1.1, label=rule)
        ax.axvline(0.1 / 1.1, color='0.6', ls=':', lw=0.8)
        ax.axhline(TARGET, color='0.6', ls='--', lw=0.6)
        ax.set_xlim(0, 0.5)
        ax.set_ylim(0, 1)
        ax.set_xlabel('Effort $f$')
        ax.set_ylabel(r'$P_\infty(15)$')
        ax.set_title(place, fontsize=8)
        ax.legend(fontsize=6, frameon=False)
        fig.tight_layout()
        fig.savefig(png, dpi=200)
        plt.close(fig)
    except Exception as e:
        say(f'  (figure skipped: {type(e).__name__}: {e})')


BUDGETS = (0.05, 0.10, 0.15, 0.20)      # new amenities per existing amenity


def paired(B, a, b, col, higher_better=True):
    """Cities where rule a beats rule b on col (both known): share better, share equal, median difference a - b."""
    x = B[B.strategy == a].set_index('place')[col]
    y = B[B.strategy == b].set_index('place')[col]
    idx = x.dropna().index.intersection(y.dropna().index)
    if not len(idx):
        return dict(cities=0, share_better=np.nan, share_equal=np.nan, median_diff=np.nan)
    dx = (x[idx] - y[idx]) * (1 if higher_better else -1)
    return dict(cities=len(idx), share_better=float((dx > 1e-12).mean()),
                share_equal=float((dx.abs() <= 1e-12).mean()), median_diff=float((x[idx] - y[idx]).median()))


def gains_by_budget(m, budgets=BUDGETS, n_boot=N_BOOT):
    """Largest area and coverage with 5, 10, 15 and 20% more amenities: every rule in the comparison cities (Table
    XIII), and the connector in all large cities, by income group and by critical time. Also which needs the
    connector adds."""
    say('', '## Gains with 5 to 20% more amenities')
    runs = stored_runs()
    if not runs:
        say('  no stored runs in Results/Interventions')
        return None
    rows = []
    for place, (s, ex) in runs.items():
        if not (np.isfinite(ex) and ex > 0):
            continue
        for strat, df in s.groupby('strategy', sort=False):
            df = df.sort_values('step')
            P0 = float(df.lcc_frac.iloc[0])
            C0 = float(df.coverage_frac.iloc[0]) if 'coverage_frac' in df else np.nan
            for b in budgets:
                P, C, used = at_budget(df, ex, b)
                rows.append(dict(place=place, strategy=strat, budget=b, existing=ex, P0=P0, C0=C0, P=P, C=C,
                                 used=used))
    B = pd.DataFrame(rows)
    B['dP'], B['dC'] = B.P - B.P0, B.C - B.C0
    B['crossed_50'] = np.where(B.P.isna(), np.nan, ((B.P >= 0.5) & (B.P0 < 0.5)).astype(float))
    B['leverage'] = (B.dP / B.dC).where(B.dC > 0.005)
    keep = ['place', 'country', 'income', 'sdg_region', 'main', 'flagged', 'osm_completeness', 'tau_c_min', 'pop']
    B = B.merge(m[[c for c in keep if c in m]], on='place', how='left')
    B['main'] = to_bool(B['main']).to_numpy()
    B['flagged'] = to_bool(B['flagged']).to_numpy()
    B.to_csv(out_path('budgets_per_city.csv'), index=False)
    k = B.groupby('place').strategy.nunique()
    comp = set(k[k >= len(RULES)].index)
    rows = []
    # all rules in the comparison cities
    for b in budgets:
        e = B[B.place.isin(comp) & (B.budget == b)]
        for st in [x for x in RULES if x in set(e.strategy)]:
            f = e[e.strategy == st]
            rows.append(dict(table='rules, comparison cities', budget=b, group=st, cities=int(f.P.notna().sum()),
                             P=f.P.median(), C=f.C.median(), dP=f.dP.median(), dC=f.dC.median(),
                             crossed_50=f.crossed_50.mean(), leverage=f.leverage.median()))
    # the connector by income group
    con = B[B.strategy == 'connector']
    for sname, mask in (('connector, main sample', con.main),
                        ('connector, main sample, not flagged', con.main & ~con.flagged)):
        for b in budgets:
            e = con[mask & (con.budget == b)]
            for g, f in [('all', e)] + [(i, e[e.income == i]) for i in INCOME_ORDER]:
                if not len(f):
                    continue
                v = f.P.dropna()
                lo, hi = median_interval(v.to_numpy(), f.loc[v.index, 'country'].to_numpy(), n_boot)
                below = f[f.P0 < 0.5]
                rows.append(dict(table=sname, budget=b, group=g, cities=int(len(v)), P=v.median(), P_lo=lo,
                                 P_hi=hi, P0=f.P0.median(), C=f.C.median(), dP=f.dP.median(), dC=f.dC.median(),
                                 crossed_50=below.crossed_50.mean() if len(below) else np.nan,
                                 below_50=int(len(below)), leverage=f.leverage.median()))
    # the connector by the critical time of the city
    e = con[con.main & (con.budget == 0.10)].copy()
    e['x'] = e.tau_c_min / MINUTES
    bins = [0, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, np.inf]
    e['bin'] = pd.cut(e.x, bins, right=False)
    for bn, f in e.groupby('bin', observed=True):
        rows.append(dict(table='connector +10% by tau_c / 15 min', budget=0.10, group=str(bn), cities=len(f),
                         P0=f.P0.median(), P=f.P.median(), dP=f.dP.median(), dC=f.dC.median(),
                         leverage=f.leverage.median()))
    T = pd.DataFrame(rows)
    T.to_csv(out_path('budgets_summary.csv'), index=False)
    # the connector against every other rule at the same budget
    H = []
    for b in budgets:
        e = B[B.place.isin(comp) & (B.budget == b)]
        for other in [x for x in RULES[1:] if x in set(e.strategy)]:
            H.append(dict(budget=b, versus=other, measure='P_inf(15)', **paired(e, 'connector', other, 'P')))
            H.append(dict(budget=b, versus=other, measure='coverage C(15)', **paired(e, 'connector', other, 'C')))
    H = pd.DataFrame(H)
    H.to_csv(out_path('budgets_by_rule.csv'), index=False)
    # the needs that the connector adds
    mix = []
    names = list(NEEDS)
    for place, (s, ex) in runs.items():
        df = s[(s.strategy == 'connector') & (s.step > 0)].sort_values('step')
        if df.empty or not ex:
            continue
        inc = m.loc[m.place == place, 'income']
        for lab, sub in (('up to +10%', df[df.services_cum <= 0.10 * ex]), ('up to the target', df)):
            cnt = {n: 0 for n in names}
            for cl in sub.classes_added.fillna('').astype(str):
                for c in cl.split('+'):
                    if c in cnt:
                        cnt[c] += 1
            tot = sum(cnt.values())
            if tot:
                mix.append(dict(place=place, income=inc.iloc[0] if len(inc) else '', window=lab, added=tot,
                                **{n: cnt[n] / tot for n in names}))
    M = pd.DataFrame(mix)
    rel = pd.DataFrame()
    if len(M):
        M.to_csv(out_path('added_needs_per_city.csv'), index=False)
        mm = M.groupby(['window', 'income'])[names].median()
        mm.to_csv(out_path('added_needs_by_income.csv'))
        # the same additions compared with what the city already has of each need
        if all(f'need:{n}' in m for n in names):
            X = M.merge(m[['place', 'main'] + [f'need:{n}' for n in names]], on='place', how='left')
            X = X[to_bool(X['main']).to_numpy()]
            rows = []
            for (win, g), e in [((w_, 'all'), f) for w_, f in X.groupby('window')] + \
                               [((w_, g_), f) for (w_, g_), f in X.groupby(['window', 'income'])]:
                for n in names:
                    ex_n = pd.to_numeric(e[f'need:{n}'], errors='coerce')
                    r = (e[n] * e.added) / ex_n.where(ex_n > 0)
                    rows.append(dict(window=win, income=g, need=n, cities=int(r.notna().sum()),
                                     median_share_of_added=float(e[n].median()),
                                     median_added_per_existing_of_need=float(r.median()),
                                     q75=float(r.quantile(0.75))))
            rel = pd.DataFrame(rows)
            rel.to_csv(out_path('added_per_existing_need.csv'), index=False)
    for b in budgets:
        e = T[(T.table == 'rules, comparison cities') & (T.budget == b)]
        if len(e):
            say(f'  +{b:.0%} amenities, comparison cities (median P_inf(15) / coverage C(15)): ' + '; '.join(
                f'{r.group} {r.P:.2f} / {r.C:.2f}' for _, r in e.iterrows()) + f'  (n={int(e.cities.max())})')
    e = T[(T.table == 'rules, comparison cities') & (T.budget == budgets[0])]
    if len(e):
        say(f'  Start (no additions): P_inf(15) '
            f'{B[B.place.isin(comp) & (B.strategy == "connector")].P0.median():.2f}, '
            f'coverage {B[B.place.isin(comp) & (B.strategy == "connector")].C0.median():.2f}')
    for _, r in H[H.budget == 0.10].iterrows():
        say(f'    +10%, connector vs {r.versus:<8} on {r.measure:<15}: better in {r.share_better:.0%} of {r.cities} '
            f'cities, median difference {r.median_diff:+.3f}')
    for b in (0.05, 0.10):
        e = T[(T.table == 'connector, main sample') & (T.budget == b)]
        if len(e):
            say(f'  Connector, main sample, +{b:.0%}: median P_inf(15) before -> after ' + '; '.join(
                f'{INCOME_SHORT.get(r.group, r.group)} {r.P0:.2f} -> {r.P:.2f} (n={int(r.cities)}; '
                + (f'{r.crossed_50:.0%} of the {int(r.below_50)} below 0.5 cross it)' if r.below_50 > 0
                   else 'none starts below 0.5)') for _, r in e.iterrows()))
    e = T[T.table == 'connector +10% by tau_c / 15 min']
    if len(e):
        say('  Gain in P_inf(15) with +10% (connector) by distance to the transition tau_c / 15 min: ' + '; '.join(
            f'{r.group} {r.dP:+.2f} (coverage {r.dC:+.2f}, n={r.cities})' for _, r in e.iterrows()))
    if len(M):
        say('  Needs the connector adds up to +10% (median share over cities, all incomes): ' + ', '.join(
            f'{n} {M[M.window == "up to +10%"][n].median():.0%}' for n in names))
    if len(rel):
        for win in ('up to +10%', 'up to the target'):
            e = rel[(rel.window == win) & (rel.income == 'all')]
            say(f'  Added {win}, as a share of what the city already has of each need (median, main sample): ' +
                ', '.join(f'{r.need} +{r.median_added_per_existing_of_need:.0%}' for _, r in e.iterrows()))
    return B, T, H


def savings_of_the_connector(m):
    """Amenities that the other rules need for 95% of the residents, compared with the connector."""
    say('', '## Amenities needed for 95% of the residents')
    rows = []
    sm = os.path.join(R, 'strategy_measures.csv')
    if os.path.exists(sm):
        t = pd.read_csv(sm)
        k = t.groupby('place').strategy.nunique()
        full = set(k[k == k.max()].index)
        t = t[t.place.isin(full)]
        con = t[t.strategy == 'connector'].set_index('place')
        say(f'  Strategy comparison: {len(full)} cities with all {k.max()} rules.')
        for other in ('random', 'worst', 'cascade', 'coverage'):
            o = t[t.strategy == other].set_index('place')
            idx = con.index.intersection(o.index)
            a, b = con.loc[idx], o.loc[idx]
            ok = a.reached.astype(bool) & b.reached.astype(bool)
            a, b = a[ok], b[ok]
            if not len(a):
                continue
            save = 1 - a.services / b.services
            eff = a.effort_to_target / b.effort_to_target
            rows.append(dict(versus=other, cities=len(a),
                             share_connector_fewer=float((a.services < b.services).mean()),
                             median_amenity_saving=float(save.median()),
                             median_other_over_connector=float((b.services / a.services).median()),
                             median_effort_ratio=float(eff.median())))
            say(f'    vs {other:<8} ({len(a)} cities, both reach 95%): connector needs fewer amenities in '
                f'{(a.services < b.services).mean():.0%}; median saving {save.median():.0%} of the other rule\'s '
                f'amenities (it needs {(b.services / a.services).median():.2f}x); effort ratio f {eff.median():.2f}')
    T = pd.DataFrame(rows)
    T.to_csv(out_path('savings_of_the_connector.csv'), index=False)
    return T


def critical_time_and_lead(m):
    """Rank correlation of the critical time with the lead of the connector over the coverage rule, alone and when the
    initial state of the city is held fixed (largest area, coverage, islands, amenities, residents, completeness)."""
    say('', '## Does the critical time predict the lead of the connector?')
    comp, _ = comparison_cities()
    B = budget_table(comp, (0.05, 0.10), rules=('connector', 'coverage'))
    if B.empty:
        say('  no stored runs')
        return
    mm = m.set_index('place')
    rows = []
    for (p, b), e in B.groupby(['place', 'budget']):
        x = e.set_index('rule')
        if not {'connector', 'coverage'} <= set(x.index) or p not in mm.index:
            continue
        con, cov = x.loc['connector', 'P'], x.loc['coverage', 'P']
        if not (np.isfinite(con) and np.isfinite(cov)):
            continue
        lead = 0.0 if (con >= TARGET - 1e-9 and cov >= TARGET - 1e-9) else con - cov
        rows.append(dict(place=p, budget=b, lead=lead, tau_c=mm.loc[p, 'tau_c_min'], P0=x.loc['connector', 'P0'],
                         C0=x.loc['connector', 'C0'], existing=x.loc['connector', 'existing'],
                         residents=mm.loc[p, 'weight_total'], completeness=mm.loc[p, 'osm_completeness'],
                         country=mm.loc[p, 'country']))
    G = pd.DataFrame(rows)
    G['I0'] = G.C0 - G.P0
    G['log_existing'] = np.log(G.existing)
    G['log_residents'] = np.log(G.residents)
    G.to_csv(out_path('critical_time_and_lead.csv'), index=False)
    start = ['P0', 'C0', 'I0', 'log_existing', 'log_residents', 'completeness']
    for b, e in G.groupby('budget'):
        e = e.replace([np.inf, -np.inf], np.nan).dropna(subset=['lead', 'tau_c'] + start)
        if len(e) < 15:
            continue
        raw = rank_partial(e.tau_c, e.lead)
        fixed = rank_partial(e.tau_c, e.lead, e[start].to_numpy())
        lo, hi = bootstrap(lambda q: rank_partial(q.tau_c, q.lead, q[start].to_numpy()), e)
        bands = e.groupby(pd.cut(e.tau_c, [0, 19, 30, 1e9], right=False), observed=True).lead.agg(['size', 'median'])
        say(f'  +{b:.0%} ({len(e)} cities): rank correlation {raw:+.2f}, with the initial state fixed {fixed:+.2f} '
            f'[{lo:+.2f}, {hi:+.2f}]; median lead by critical time: ' + ', '.join(
                f'{k} min {r["median"]:+.3f} ({int(r["size"])} cities)' for k, r in bands.iterrows()))


if __name__ == '__main__':
    command_line('placement', __doc__, [compare_rules, crossing_one_half, well_mapped_cities, critical_time_and_lead,
                                        gains_by_budget, savings_of_the_connector])
