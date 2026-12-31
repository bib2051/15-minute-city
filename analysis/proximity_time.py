"""
proximity_time.py - the proximity time of Bruno et al. (2024) for the same cities (Section II B, Appendix C).

Their measure averages the walking times to the 20 nearest services in each of nine categories. We compute it with
our groups of OpenStreetMap tags, so that the two ways of counting 15-minute cities can be compared.

    python analysis/proximity_time.py all --workers 10     # 15 minutes for all cities on our server
    python analysis/proximity_time.py                      # the comparison
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import (
    MINUTES, add_gap_and_islands, city_job, collect, command_line, coverage_and_largest, distance_from,
    load_city, main_cities, minutes_per_meter, out_path, pct, run_cities, say
)
from fast_routines import knn_sum, routines
import minuteness as mn

@city_job
def proximity_time_city(job):
    """City means of the proximity time with the k nearest services (pt20) and with the nearest one only (pt1), the
    share of residents within 15 min by each of them, and our own measures for comparison."""
    city, cfg, names, cd, w, active = load_city(job['place'])
    A, W, k = city.A, float(w.sum()), minutes_per_meter(cfg)
    f_idx, cls = city.basket_features('bruno9')
    cats = list(mn.BASKETS['bruno9'])
    mean20, near, few = [], [], []
    for c in range(len(cats)):
        fs = f_idx[np.asarray(cls) == c]
        if not len(fs):
            mean20.append(np.full(len(w), np.inf))
            near.append(np.full(len(w), np.inf))
            few.append(0)
            continue
        cnt = np.diff(city.feat_ptr)[fs]
        nodes = np.concatenate([mn._entry_nodes(city, f) for f in fs])
        s, n = knn_sum(A, nodes, np.repeat(np.arange(len(fs)), cnt), job['k'])
        mean20.append(np.where(n > 0, s / np.maximum(n, 1), np.inf) * k)
        near.append(distance_from(A, nodes) * k)
        few.append(len(fs))
    s20, s1 = np.mean(mean20, axis=0), np.mean(near, axis=0)            # average over the nine categories
    r = dict(place=city.place, residents=W, categories_missing=int(sum(n == 0 for n in few)),
             categories_below_k=int(sum(0 < n < job['k'] for n in few)))
    for lab, s in (('pt20', s20), ('pt1', s1)):
        a = np.where(active, s, np.inf)
        ok = np.isfinite(a) & active
        r[f'{lab}_mean'] = float((w[ok] * a[ok]).sum() / w[ok].sum()) if w[ok].sum() > 0 else np.inf
        r[f'{lab}_F15'], r[f'{lab}_P15'] = coverage_and_largest(A, a <= MINUTES, w, W)
    m7 = np.where(active, cd.max(axis=0) * k, np.inf)
    r['C15'], r['P15'] = coverage_and_largest(A, m7 <= MINUTES, w, W)
    return pd.DataFrame([r])


def proximity_time(m, workers=4, places=None, k=20):
    """proximity_time_city() for all cities of the main sample."""
    if routines() is None:
        print('  no C compiler (cc, gcc, clang) found: only cities below 100,000 intersections are computed',
              flush=True)
    places = places or main_cities(m)
    run_cities('proximity_time', proximity_time_city, places, workers, m, extra=dict(k=k), tasks=5)
    proximity_time_summary(m)


def proximity_time_summary(m):
    """The proximity time against the measures of the paper, and the cities that both ways call a 15-minute city."""
    T = collect('proximity_time')
    if T.empty:
        return
    d = add_gap_and_islands(m[m.main]).merge(T.drop(columns=['residents']), on='place', suffixes=('', '_b'))
    d.to_csv(out_path('proximity_time_per_city.csv'), index=False)
    ok = d[(d.categories_missing == 0) & np.isfinite(d.pt20_mean)].copy()
    say('', '## The proximity time of Bruno et al. (2024) in the same cities',
        f'  {len(d)} cities; {len(ok)} have at least one amenity of all nine categories '
        f'({int((ok.categories_below_k > 0).sum())} of them have fewer than 20 amenities in some category; then all '
        'of them are used).')
    say('  City proximity time (mean over residents, categories and the 20 nearest amenities): median '
        f'{ok.pt20_mean.median():.1f} min; with only the nearest amenity {ok.pt1_mean.median():.1f} min; median walk '
        f'to the farthest need {ok.median_min.median():.1f} min')
    say(f"  Rank correlation of the proximity time with E {spearmanr(ok.pt20_mean, ok.E)[0]:+.2f}, C(15) "
        f"{spearmanr(ok.pt20_mean, ok.coverage)[0]:+.2f}, "
        f"P_inf(15) {spearmanr(ok.pt20_mean, ok.largest_cluster)[0]:+.2f}, island share "
        f"{spearmanr(ok.pt20_mean, ok.I)[0]:+.2f}, "
        f"density {spearmanr(ok.pt20_mean, ok.log_density)[0]:+.2f}" +
        (f", HDI {spearmanr(ok.pt20_mean, ok.HDI, nan_policy='omit')[0]:+.2f}" if 'HDI' in ok else ''))
    say(f'  At most 15 min: proximity time {int((ok.pt20_mean <= MINUTES).sum())} cities; only the nearest amenity '
        f'of every category {int((ok.pt1_mean <= MINUTES).sum())}; median walk to the farthest need '
        f'{int((ok.median_min <= MINUTES).sum())}')
    # three ways to call a city a 15-minute city
    A, B, D = ok.pt20_mean <= MINUTES, ok.coverage >= 0.5, ok.largest_cluster >= 0.5
    say(f'  "15-minute city" by the proximity time (city mean <= 15 min): {int(A.sum())} ({pct(A.mean())}); by all '
        f'seven needs (C(15) >= 0.5): {int(B.sum())} ({pct(B.mean())}); connected (P_inf(15) >= 0.5): {int(D.sum())} '
        f'({pct(D.mean())})')
    say(f'  Of the {int(A.sum())} cities within 15 min by the proximity time, {int((A & ~B).sum())} fail the '
        f'seven-need rule and {int((A & B & ~D).sum())} more pass it but are not connected. {int((~A & B).sum())} '
        'cities pass the seven-need rule only.')
    F = ok.pt20_F15 >= 0.5
    say(f'  With "half of the residents have a proximity time of at most 15 min": {int(F.sum())} cities; '
        f'{int((F & ~B).sum())} of them fail the seven-need rule, {int((F & B & ~D).sum())} more are not connected.')
    g = pd.crosstab(ok.income, [
        A.map({True: 'PT<=15', False: 'PT>15'}),
        B.map({True: 'C>=.5', False: 'C<.5'}),
        D.map({True: 'P>=.5', False: 'P<.5'})
    ])
    g.to_csv(out_path('proximity_time_classes.csv'))
    say('  ' + g.to_string().replace('\n', '\n  '))
    big = ok[A & ~D].sort_values('pop', ascending=False).head(15)
    say(f'  Within 15 min by the proximity time and connected: {int((A & D).sum())} cities. Within 15 min but not '
        'connected: '
        + ', '.join(f'{r.place.split(" ", 1)[1]} (PT {r.pt20_mean:.0f}, C {r.coverage:.2f}, '
                    f'P {r.largest_cluster:.2f})' for r in big.itertuples()))


if __name__ == '__main__':
    command_line('proximity_time', __doc__, [proximity_time_summary], {'all': proximity_time})
