"""
paper_numbers.py - numbers of the text that are read directly from the city table (Section II A, Methods, Appendix A).

    samples                 how many urban centers there are, how many were measured, and the main sample
    median_city             the median city by world region and income group
    selected_cities         Table XVI, and the example cities of the text
    same_coverage           pairs of large cities with the same coverage and different largest areas

    python analysis/paper_numbers.py
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import (INCOME_ORDER, INCOME_SHORT, INDICATORS, MIN_POP, MINUTES, command_line, drop_missing, ghsl_table,
                    median, out_path, pct, say, to_bool)

SELECTED = ['Paris, France', 'Berlin, Germany', 'London, United Kingdom', 'Tokyo, Japan', 'Seoul, South Korea',
            'New York', 'Bogot', 'Kathmandu', 'Mumbai', 'São Paulo', 'Nairobi', 'Dallas', 'Las Vegas', 'Lusaka',
            'Medell', 'Essen, Germany', 'Amsterdam', 'Rotterdam']


def samples(m):
    """Sizes of the samples, the urban centers that are missing, and some facts about the main sample."""
    say('', '## Samples')
    main, scope = m[m.main], m[m.in_scope]
    try:
        g = ghsl_table()
    except (FileNotFoundError, OSError):
        g = None                                   # without the GHSL files the missing centers cannot be listed
    if g is not None:
        big = g[pd.to_numeric(g.pop_2025, errors='coerce') >= MIN_POP]
        measured = set(m.uc_id.dropna().astype(int))
        missing = big[~big.uc_id.astype(int).isin(measured)].sort_values('pop_2025', ascending=False)
        missing[['uc_id', 'ucdb_name', 'ucdb_country', 'pop_2025']].to_csv(
            out_path('centers_not_measured.csv'), index=False)
        say(f'  Urban centers with at least 100,000 inhabitants in 2025: {len(big):,} in '
            f'{big.ucdb_country.nunique()} countries, {big.pop_2025.sum() / 1e9:.2f} billion people',
            f'  not measured: {len(missing)} ({missing.pop_2025.sum() / 1e6:.1f} million people), by country: '
            + ', '.join(f'{k} {v}' for k, v in missing.ucdb_country.value_counts().head(8).items()))
    complete = scope[to_bool(scope.complete)]
    say(f'  measured: {len(scope):,} in {scope.country.nunique()} countries, {scope["pop"].sum() / 1e9:.2f} billion '
        f'people; {len(scope) - len(complete):,} have no amenity of some need; {len(complete):,} are complete',
        f'  main sample: {len(main):,} in {main.country.nunique()} countries, {main["pop"].sum() / 1e9:.2f} billion '
        f'people in 2025, {main.weight_total.sum() / 1e9:.2f} billion residents of 2020 on the street network')
    has_income = main.income.isin(INCOME_ORDER)
    say(f'  with an income group: {int(has_income.sum()):,} in {main[has_income].country.nunique()} countries; '
        'without: ' + ', '.join(main.place[~has_income]))
    say('  cities with a value of ' + ', '.join(f'{k} {int(main[k].notna().sum()):,}'
                                                for k in INDICATORS if k in main))
    say('  median completeness by income group: main sample ' + ', '.join(
        f'{INCOME_SHORT[i]} {main.osm_completeness[main.income == i].median():.2f}' for i in INCOME_ORDER)
        + '; all measured centers ' + ', '.join(
        f'{INCOME_SHORT[i]} {scope.osm_completeness[scope.income == i].median():.2f}' for i in INCOME_ORDER))
    large = main[main['pop'] >= 1e6]
    say(f'  quality flags: {int(main.flagged.sum())} cities of the main sample; {len(large)} cities have more than '
        f'one million inhabitants, {int(large.flagged.sum())} of them with a flag')
    share = (m.weight_total / pd.to_numeric(m.pop_2020, errors='coerce')).where(m.weight_kind == 'residents')[m.main]
    share = share.replace([np.inf, -np.inf], np.nan).dropna()
    say(f'  residents that are assigned to an intersection: {pct(share.median(), 1)} in the median city, '
        f'{pct(share.quantile(.1), 1)} at the 10th percentile')
    if 'ghsl_area_km2' in m:
        wide = scope[scope.ghsl_area_km2 > 3750]
        say('  urban centers larger than 3,750 km2 (coarser grid of candidate sites): ' +
            ', '.join(sorted(wide.place)))
    if 'osm_snapshot' in m:
        days = pd.to_datetime(m.osm_snapshot, errors='coerce', utc=True).dt.date.value_counts().sort_index()
        say('  dates of the OpenStreetMap files: ' + ', '.join(f'{k} ({v:,} cities)' for k, v in days.items()))


def median_city(m):
    """Median walk, gap, coverage, largest area, critical time and t95 by world region and income group."""
    say('', '## The median city')
    d = m[m.main]

    def line(e):
        return (
            f'median walk {e.median_min.median():.1f} min, E {np.log(e.median_min.median() / MINUTES):+.2f}, C(15) '
            f'{e.coverage.median():.2f}, P_inf(15) {e.largest_cluster.median():.2f}, tau_c '
            f'{e.tau_c_min.median():.2f} min, t95 {median(e.t_target_min.fillna(np.inf)):.1f} min ({len(e)} cities)')
    say('  main sample: ' + line(d))
    for g, e in d.groupby('sdg_region'):
        say(f'    {g}: {line(e)}')
    for g in INCOME_ORDER:
        say(f'    {g}: {line(d[d.income == g])}')
    e = drop_missing(d, ['pop', 'tau_c_min', 'largest_cluster'])
    say(f'  rank correlation with the population: tau_c {spearmanr(e["pop"], e.tau_c_min)[0]:+.2f}, P_inf(15) '
        f'{spearmanr(e["pop"], e.largest_cluster)[0]:+.2f}')


def selected_cities(m):
    """Table XVI. If a name fits several cities, the largest one is taken."""
    say('', '## Selected cities')
    rows = []
    for name in SELECTED:
        q = m[m.in_scope & m.place.str.contains(name, regex=False)].sort_values('pop', ascending=False)
        if len(q):
            r = q.iloc[0]
            rows.append(dict(city=r.place, income=r.income, residents_million=r.weight_total / 1e6,
                             median_walk=r.median_min, E=np.log(r.median_min / MINUTES), C15=r.coverage,
                             P15=r.largest_cluster, tau_c=r.tau_c_min, t95=r.t_target_min,
                             E95=np.log(r.t_target_min / MINUTES), completeness=r.osm_completeness,
                             quality_flag=bool(r.flagged)))
    if not rows:
        say('  none of them is in the table')
        return
    T = pd.DataFrame(rows)
    T.to_csv(out_path('selected_cities.csv'), index=False)
    say('  ' + T.round(3).to_string(index=False).replace('\n', '\n  '))


def same_coverage(m):
    """Pairs of large cities whose coverage differs by at most two points while their largest areas differ the
    most. Only cities without a quality flag, and only pairs of a similar size (at most a factor of two)."""
    say('', '## Large cities with the same coverage and different largest areas')
    s = m[m.main & (m['pop'] >= 1e6) & ~m.flagged & (m.country != 'Nigeria')]
    s = s[['place', 'country', 'pop', 'coverage', 'largest_cluster']].reset_index(drop=True)
    rows = []
    for i in range(len(s)):
        for j in range(i + 1, len(s)):
            a, b = s.iloc[i], s.iloc[j]
            if abs(a.coverage - b.coverage) <= 0.02 and 0.5 <= a['pop'] / b['pop'] <= 2:
                rows.append(dict(city_a=a.place, city_b=b.place, same_country=a.country == b.country,
                                 coverage_a=a.coverage, coverage_b=b.coverage, largest_a=a.largest_cluster,
                                 largest_b=b.largest_cluster, gap=abs(a.largest_cluster - b.largest_cluster)))
    if not rows:
        say('  no such pair')
        return
    T = pd.DataFrame(rows).sort_values('gap', ascending=False)
    T.to_csv(out_path('pairs_with_same_coverage.csv'), index=False)
    for text, e in (('all pairs', T), ('same country', T[T.same_country])):
        for r in e.head(5).itertuples():
            say(f'  {text}: {r.city_a} and {r.city_b}: C {r.coverage_a:.2f} and {r.coverage_b:.2f}, P_inf '
                f'{r.largest_a:.2f} and {r.largest_b:.2f}')


if __name__ == '__main__':
    command_line('paper_numbers', __doc__, [samples, median_city, selected_cities, same_coverage])
