"""
resident_assignment.py - does the way residents are put on intersections change the results? (Appendix B, Table IV)

In the paper, the residents of a populated cell of 100 m go to the nearest intersection within 300 m. Here the
residents of 100 random cities are assigned in other ways, and the measures are computed again. The walking
distances stay the same, so this is fast.

    nearest_150, nearest_300, nearest_500    nearest intersection within this distance (300 m is the paper)
    split_300                                the residents of a cell are shared by the intersections inside the
                                             cell; a cell without an intersection goes to the nearest one within
                                             300 m
    nodes                                    every intersection counts the same

    python analysis/resident_assignment.py --pop GHS_POP_E2020_GLOBE_R2023A_54009_100_V1_0.tif
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from common import PROCESSED, out_path, say, write_summary
import minuteness as mn

MEASURES = ('coverage', 'largest_cluster', 'median_min', 't_target_min')
CELL_M = 100.0                      # size of a cell of the population grid


def nearest_within(cell_xy, cell_pop, node_xy, max_m):
    """Every cell goes to the nearest intersection within max_m."""
    w, _ = mn.assign_cells_to_nodes(cell_xy, cell_pop, node_xy, max_m)
    return w


def split_in_cell(cell_xy, cell_pop, node_xy, max_m=300.0):
    """Residents of a cell are shared equally by the intersections inside its square."""
    w = np.zeros(len(node_xy))
    half = CELL_M / 2.0
    near = cKDTree(node_xy).query_ball_point(cell_xy, r=half * np.sqrt(2))
    rest = []                       # cells without an intersection
    for i, ks in enumerate(near):
        ks = [
            k for k in ks if abs(node_xy[k, 0] - cell_xy[i, 0]) <= half and abs(node_xy[k, 1] - cell_xy[i, 1]) <= half
        ]
        if ks:
            w[ks] += cell_pop[i] / len(ks)
        else:
            rest.append(i)
    if rest:
        rest = np.asarray(rest)
        w += nearest_within(cell_xy[rest], cell_pop[rest], node_xy, max_m)
    return w


def one_city(path, raster):
    """The measures of one city for every way of assigning its residents."""
    city = mn.City(path)
    xy = city.coords
    _, _, cell_xy, cell_pop = mn.node_population(xy, city.crs, raster, 500.0, return_cells=True)
    ways = {'nearest_150': nearest_within(cell_xy, cell_pop, xy, 150.0),
            'nearest_300': nearest_within(cell_xy, cell_pop, xy, 300.0),
            'nearest_500': nearest_within(cell_xy, cell_pop, xy, 500.0),
            'split_300': split_in_cell(cell_xy, cell_pop, xy)}
    rows = []
    for name, w in ways.items():
        city.pop = w
        r = mn.evaluate(city, dict(weight='pop'))
        rows.append(dict(place=city.place, variant=name, residents_assigned=float((w * city.inside['main']).sum()),
                         **{k: r.get(k, np.nan) for k in MEASURES}))
    r = mn.evaluate(city, dict(weight='nodes'))
    rows.append(dict(place=city.place, variant='nodes', residents_assigned=np.nan,
                     **{k: r.get(k, np.nan) for k in MEASURES}))
    return rows


def compare(df, main='nearest_300'):
    """Rank correlation of every way with the main one, and the median change of the measures."""
    out = []
    base = df[df.variant == main].set_index('place')
    for v, d in df.groupby('variant'):
        d = d.set_index('place')
        places = base.index.intersection(d.index)
        row = dict(variant=v, cities=len(places))
        for k in MEASURES:
            a, b = base.loc[places, k], d.loc[places, k]
            ok = np.isfinite(a) & np.isfinite(b)
            row[f'rank_corr_{k}'] = spearmanr(a[ok], b[ok])[0] if ok.sum() >= 8 else np.nan
            row[f'median_change_{k}'] = float(np.median(b[ok] - a[ok])) if ok.any() else np.nan
        if v != 'nodes':
            row['residents_vs_main'] = float(
                np.median(d.loc[places, 'residents_assigned'] / base.loc[places, 'residents_assigned']))
        out.append(row)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pop', required=True, help='the GHS-POP raster (or a folder with its tiles)')
    ap.add_argument('--cities', type=int, default=100, help='number of random cities')
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(PROCESSED, '*.npz')))
    files = list(np.random.default_rng(0).choice(files, size=min(a.cities, len(files)), replace=False))
    rows = []
    for i, f in enumerate(files, 1):
        try:
            rows.extend(one_city(f, a.pop))
            print(f'{i}/{len(files)} {os.path.basename(f)}', flush=True)
        except Exception as e:                  # one bad city should not stop the others
            print(f'{i}/{len(files)} {os.path.basename(f)} skipped: {e}', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_path('resident_assignment.csv'), index=False)
    s = compare(df)
    s.to_csv(out_path('resident_assignment_summary.csv'), index=False)
    say(s.round(4).to_string(index=False))
    write_summary('resident_assignment')


if __name__ == '__main__':
    main()
