"""
simulated_city.py - a city without structure (Appendix F of the paper).

What does the measure give when nothing is planned? The city is a square grid with 100 m between intersections on
average, its residents are spread evenly, and every need has the same expected number of amenities at random
intersections. The simulation itself is in simulated_city.c.

    python analysis/simulated_city.py simulate --workers 10     # 1 minute (needs a C compiler)
    python analysis/simulated_city.py                           # the table and the numbers in the text
"""
import ctypes
import os
import zlib

import numpy as np
import pandas as pd

from common import command_line, out_path, run_parallel, save_csv, say
from fast_routines import compile_c, pointer

# what model_city() returns; F_5 ... F_95 is the share of the covered residents on islands at 5%, ..., 95% coverage
COLUMNS = ['per_need', 'tau_c', 'C_c', 'P_c', 'C15', 'P15', 'median_walk'] + [f'F_{5 * i}' for i in range(1, 20)]
MAIN_SUPPLIES = (0.1, 0.3, 1.0, 3.0)      # amenities of every need per km2, for every size of the city
MORE_SUPPLIES = (0.05, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 1.5, 2.0)      # more values for the city of 100 km2


def simulate(job):
    """Some runs with the same size and supply. Every run has its own random numbers."""
    lib = compile_c('simulated_city')
    if lib is None:
        return dict(rows=[])
    lib.model_city.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_double)
    ]
    rows = []
    for i in job['reps']:
        out = np.full(len(COLUMNS), np.nan)
        seed = zlib.crc32(f"{job['side']},{job['needs']},{job['per_km2']},{i}".encode())
        if lib.model_city(job['side'], job['needs'], job['per_km2'] * 0.01, seed, pointer(out, ctypes.c_double)) == 0:
            rows.append(dict(area_km2=round(job['side']**2 * 0.01), needs=job['needs'], per_km2=job['per_km2'], run=i,
                             **dict(zip(COLUMNS, out))))
    return dict(rows=rows)


def simulated_city(m, workers=4, places=None, sides=(50, 71, 100, 141, 200, 283), n_runs=400):
    """Square cities of 25 to 800 km2 with 0.1 to 3 amenities of every need per km2, once with seven needs and once
    with a single need. sides: intersections along one side of the city."""
    if compile_c('simulated_city') is None:
        print('  the simulated city needs a C compiler (cc, gcc or clang)', flush=True)
        return
    jobs = [
        dict(side=L, needs=K, per_km2=q, reps=list(range(i, min(i + 25, n)))) for L in sorted(sides, reverse=True)
        for K in (7, 1) for q in MAIN_SUPPLIES + (MORE_SUPPLIES if L == 100 and K == 7 else ())
        for n in [n_runs if L < 200 else max(1, 3 * n_runs // 8)] for i in range(0, n, 25)
    ]
    print(f'{len(jobs)} batches of simulated cities, {workers} at a time', flush=True)
    rows = [r for x in run_parallel(simulate, jobs, workers, tasks_per_worker=200) for r in x['rows']]
    save_csv(pd.DataFrame(rows).sort_values(['needs', 'area_km2', 'per_km2', 'run']), out_path('simulated_city.csv'))
    simulated_city_summary(m)


def island_curves(area=100, needs=7):
    """Mean share of the covered residents on islands at the coverages 0.05, ..., 0.95, for three supplies.
    The key is the number of amenities of every need in the city."""
    f = out_path('simulated_city.csv')
    if not os.path.exists(f):
        return {}
    d = pd.read_csv(f)
    d = d[(d.area_km2 == area) & (d.needs == needs) & d.per_km2.isin(MAIN_SUPPLIES[:3])]
    return {
        int(round(q * area)): z[[f'F_{5 * i}' for i in range(1, 20)]].mean().to_numpy()
        for q, z in d.groupby('per_km2')
    }


def simulated_city_summary(m):
    """Medians for every size and supply, and the numbers in the text."""
    f = out_path('simulated_city.csv')
    if not os.path.exists(f):
        return
    d = pd.read_csv(f)
    say('', f'## A simulated city without structure ({len(d)} runs)')
    d['ratio'] = d.tau_c / d.median_walk
    d['n'] = (d.per_km2 * d.area_km2).round()
    rows = []
    for (K, a, q), z in d.groupby(['needs', 'area_km2', 'per_km2']):
        rows.append(dict(
            needs=K, area_km2=a, per_km2=q, amenities_per_need=z.n.iloc[0], runs=len(z),
            median_walk=z.median_walk.median(), tau_c=z.tau_c.median(), ratio=z.ratio.median(),
            C_c=z.C_c.median(), C_c_q25=z.C_c.quantile(.25), C_c_q75=z.C_c.quantile(.75), C15=z.C15.median(),
            P15=z.P15.median(), **{f'F_{10 * i}': z[f'F_{10 * i}'].mean() for i in range(1, 10)}))
    S = pd.DataFrame(rows)
    S.to_csv(out_path('simulated_city_summary.csv'), index=False)
    for K in (7, 1):
        z, s = d[d.needs == K], S[S.needs == K]
        if len(z):
            say(f'  {K} need(s): median coverage at the critical time {s.C_c.min():.2f} to {s.C_c.max():.2f} over '
                f'the {len(s)} combinations of area and density (all runs: median {z.C_c.median():.2f}, quartiles '
                f'{z.C_c.quantile(.25):.2f} and {z.C_c.quantile(.75):.2f}); critical time divided by the median walk '
                f'{s.ratio.min():.2f} to {s.ratio.max():.2f}')
    z = S[(S.needs == 7) & (S.area_km2 == 100)]
    if len(z):
        say('  Seven needs, 100 km2: amenities of every need per km2 -> median C(15), P_inf(15): ' +
            ', '.join(f'{r.per_km2:g}: {r.C15:.2f}, {r.P15:.2f}' for r in z.itertuples()))
    say('  Seven needs, 100 km2: mean share of the covered residents on islands at coverage 0.1, 0.2, ..., 0.9')
    for n, F in island_curves().items():
        say(f'    {n:>4} amenities of every need: ' + ' '.join(f'{x:.2f}' for x in F[1::2]))


if __name__ == '__main__':
    command_line('simulated_city', __doc__, [simulated_city_summary], {'simulate': simulated_city})
