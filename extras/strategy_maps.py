"""
strategy_maps.py - maps of a city before and after new amenities, with a dark background.

Blue places have access already, gold places get access, red places are still too far away, and green stars are the
new amenities. The map belongs to a run of connector_sites.py for a single city (folder Connector_Analysis). The
recorded sites are applied to the city again, and the result is compared with the numbers of the run.

    python extras/strategy_maps.py --city Dallas --strategy connector --compare cascade
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.sparse import triu
from scipy.sparse.csgraph import dijkstra

import extras_common            # noqa: F401  (sets the path to the other folders)
import connector_sites as cs

BG, STREET = '#1a1a1a', '#3b3b3b'
BEFORE, AFTER, STILL, SITE = 'royalblue', 'gold', 'crimson', 'lime'
LABELS = {'connector': 'Connector', 'coverage': 'Coverage', 'worst': 'Worst-first', 'random': 'Random',
          'cascade': 'Cascade (2000 → 1000 → 500 m)'}


# ---------------------------------------------------------------------------
# Reading a finished run
# ---------------------------------------------------------------------------
def load_run(city, out='Connector_Analysis', street_dir='Street', spatial_dir='Spatial', mode='bottleneck',
             speed_kmh=5.0, minutes_target=15.0, weight='nodes', max_snap_m=200.0, run_dir=None):
    """The street graph, the walking distances at the start, the residents, and the recorded steps of a run."""
    tag = f"{city.split(',')[0].strip().replace(' ', '_')}_{mode}_{speed_kmh:g}kmh_{minutes_target:g}min_{weight}"
    run_dir = run_dir or os.path.join(out, tag)
    if not os.path.isdir(run_dir):
        raise FileNotFoundError(f"No run folder {run_dir}. Run connector_sites.run_city('{city}') first, "
                                f"or pass run_dir=...")
    summary = json.load(open(os.path.join(run_dir, 'summary.json')))
    steps = pd.read_csv(os.path.join(run_dir, 'strategy_steps.csv'))
    f = np.load(os.path.join(run_dir, 'node_fields.npz'), allow_pickle=False)
    street, spatial = cs.find_city_files(city, street_dir, spatial_dir)
    crs, u, v, length = cs.load_street_edges(street, verbose=False)
    g = cs.build_graph(u, v, length)
    if g.coords.shape != f['coords'].shape or not np.allclose(g.coords, f['coords']):
        raise ValueError("The street file no longer matches the run (different nodes). Rerun run_city first.")
    poi_xy, poi_cls = cs.load_pois(spatial, crs)
    sources, _ = cs.snap_pois(g, poi_xy, poi_cls, len(cs.CLASS_NAMES), max_snap_m)
    dmat0 = cs.class_distances(g, sources)
    return dict(city=city.split(',')[0].strip(), dir=run_dir, g=g, crs=crs, dmat0=dmat0, w=f['weight'],
                D=float(summary['D_m']), speed=float(summary['speed_kmh']), steps=steps, summary=summary,
                classes=[str(c) for c in f['classes']], target=0.95)


def _apply(A, dmat, sites, S):
    """New walking distances after adding the needs S[i] at the intersections sites[i]."""
    dmat = dmat.copy()
    for c in range(dmat.shape[0]):
        src = sites[S[:, c]]
        if src.size:
            dmat[c] = np.minimum(dmat[c], dijkstra(A, directed=False, indices=src, min_only=True))
    return dmat


def replay_strategy(run, strategy):
    """Applies the recorded sites of a rule that adds one site at a time."""
    df = run['steps'][(run['steps'].strategy == strategy) & (run['steps'].step > 0) & (run['steps'].node >= 0)]
    if df.empty:
        have = sorted(run['steps'].strategy.unique())
        raise ValueError(f"No recorded sites for '{strategy}' in {run['dir']} (strategies there: {have})")
    idx = {c: i for i, c in enumerate(run['classes'])}
    S = np.zeros((len(df), len(idx)), bool)
    for i, cl in enumerate(df.classes_added.fillna('')):
        for name in filter(None, str(cl).split('+')):
            S[i, idx[name]] = True
    sites = df.node.to_numpy(np.int64)
    return _apply(run['g'].A, run['dmat0'], sites, S), sites, S, df.iloc[-1]


def replay_cascade(run, spacings=(2000.0, 1000.0, 500.0)):
    """The sites of the cascading grid are not recorded, so the rule runs again. It always gives the same sites."""
    A, coords, w, D = run['g'].A, run['g'].coords, run['w'], run['D']
    dmat, hubs_xy, sites, S_all = run['dmat0'].copy(), [], [], []
    for s in spacings:
        maxd = dmat.max(0)
        if cs.largest_cluster(A, maxd <= D, w) / w.sum() >= run['target']:
            break
        des = np.flatnonzero(maxd > D)
        des = des[np.argsort(-maxd[des], kind='stable')]
        grid = {}
        for hx, hy in hubs_xy:
            grid.setdefault((int(hx // s), int(hy // s)), []).append((hx, hy))
        chosen = []
        for k in des:
            x, y = coords[k]
            cx, cy = int(x // s), int(y // s)
            if any((hx - x) ** 2 + (hy - y) ** 2 < s * s
                   for dx in (-1, 0, 1) for dy in (-1, 0, 1) for hx, hy in grid.get((cx + dx, cy + dy), ())):
                continue
            chosen.append(k)
            grid.setdefault((cx, cy), []).append((x, y))
            hubs_xy.append((x, y))
        chosen = np.array(chosen, np.int64)
        S = (dmat[:, chosen] > D).T
        dmat = _apply(A, dmat, chosen, S)
        sites.append(chosen)
        S_all.append(S)
    return dmat, np.concatenate(sites), np.vstack(S_all)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def _state(run, dmat):
    """Distance to the farthest need, largest area and t95 for the walking distances dmat."""
    A, w, D = run['g'].A, run['w'], run['D']
    maxd = dmat.max(0)
    lcc = cs.largest_cluster(A, maxd <= D, w) / w.sum()
    t95 = cs.exact_t_target(A, maxd / 1000.0 / run['speed'] * 60.0, w, run['target'])
    return maxd, lcc, t95


def _panel(ax, run, dmat_after, sites, S, title, streets, size):
    """One map with its legend."""
    from matplotlib.lines import Line2D
    xy, D = run['g'].coords, run['D']
    m0, lcc0, t0 = _state(run, run['dmat0'])
    m1, lcc1, t1 = _state(run, dmat_after)
    before, newly, still = m0 <= D, (m0 > D) & (m1 <= D), m1 > D
    ax.set_facecolor(BG)
    if streets is not None:
        ax.add_collection(streets)
    ax.scatter(xy[before, 0], xy[before, 1], s=size, c=BEFORE, alpha=0.35, lw=0, rasterized=True, zorder=1)
    ax.scatter(xy[still, 0], xy[still, 1], s=size, c=STILL, alpha=0.3, lw=0, rasterized=True, zorder=1)
    ax.scatter(xy[newly, 0], xy[newly, 1], s=size * 2.5, c=AFTER, alpha=0.85, lw=0, rasterized=True, zorder=2)
    n_cls = S.sum(1)
    ax.scatter(xy[sites, 0], xy[sites, 1], s=30 + 22 * n_cls, marker='*', c=SITE, edgecolors='black',
               linewidths=0.6, zorder=4)
    handles = [
        Line2D([], [], ls='None', marker='o', ms=9, mfc=BEFORE, mec='none', alpha=0.7,
               label=f'15-minute already ({before.sum():,} nodes)'),
        Line2D([], [], ls='None', marker='o', ms=9, mfc=AFTER, mec='none',
               label=f'Newly 15-minute ({newly.sum():,} nodes)'),
        Line2D([], [], ls='None', marker='o', ms=9, mfc=STILL, mec='none', alpha=0.7,
               label=f'Still beyond 15 minutes ({still.sum():,} nodes)'),
        Line2D([], [], ls='None', marker='*', ms=15, mfc=SITE, mec='black',
               label=f'Sites: {len(sites):,}, amenities added: {int(S.sum()):,}\n(bigger star = more types added)')]
    leg = ax.legend(handles=handles, loc='upper right', fontsize=11, facecolor='#2a2a2a', edgecolor='white',
                    framealpha=0.9, labelcolor='white', borderpad=0.8)
    leg.set_zorder(10)
    ax.set_title(f"{title}\nLargest connected 15-minute area {lcc0:.0%} → {lcc1:.0%} of nodes;  "
                 f"t95 {t0:.1f} → {t1:.1f} min", color='white', fontsize=15, loc='left', pad=12)
    ax.set_aspect('equal')
    ax.set_axis_off()
    return dict(lcc_before=lcc0, lcc_after=lcc1, t95_before=t0, t95_after=t1, sites=len(sites),
                services=int(S.sum()), newly=int(newly.sum()))


def _streets(run, lw):
    """The streets as line segments."""
    from matplotlib.collections import LineCollection
    Au = triu(run['g'].A).tocoo()
    xy = run['g'].coords
    return LineCollection(np.stack([xy[Au.row], xy[Au.col]], axis=1), colors=STREET, linewidths=lw, zorder=0,
                          rasterized=True)


def plot_strategy_map(city, strategy='connector', compare=None, run=None, basemap=None, path=None,
                      show=True, **load_kw):
    """Map of one rule, or of two rules side by side. basemap: None draws the streets, and 'dark' adds a map from the
    internet."""
    import matplotlib
    if not show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    run = run or load_run(city, **load_kw)
    names = [strategy] + ([compare] if compare else [])
    fig, axes = plt.subplots(1, len(names), figsize=(13 * len(names), 13), squeeze=False)
    fig.patch.set_facecolor(BG)
    n = len(run['g'].coords)
    size = float(np.clip(4e5 / n, 1.0, 25.0))
    lw = float(np.clip(2e4 / n, 0.15, 0.8))
    results = {}
    for ax, name in zip(axes[0], names):
        if name == 'cascade':
            dmat, sites, S = replay_cascade(run)
            rec = run['steps'][run['steps'].strategy == 'cascade']
            run_services = int(rec.services_cum.iloc[-1]) if len(rec) else None
        else:
            dmat, sites, S, last = replay_strategy(run, name)
            run_services = int(last.services_cum)
        r = _panel(ax, run, dmat, sites, S, f"{run['city']}: {LABELS.get(name, name)}", _streets(run, lw), size)
        if run_services is not None and run_services != r['services']:
            print(f"  WARNING {name}: replay added {r['services']} amenities, the run recorded {run_services}")
        print(f"  {name:9s}: {r['sites']:,} sites, {r['services']:,} amenities; largest 15-min area "
              f"{r['lcc_before']:.1%} -> {r['lcc_after']:.1%}; t95 {r['t95_before']:.1f} -> {r['t95_after']:.1f} min")
        results[name] = r
    if basemap:
        try:
            import contextily as cx
            src = cx.providers.CartoDB.DarkMatter if basemap == 'dark' else basemap
            for ax in axes[0]:
                cx.add_basemap(ax, crs=run['crs'], source=src, alpha=0.6, zorder=-1)
        except Exception as e:
            print(f"  basemap skipped: {e}")
    if compare:                                   # the same area in both maps
        x0 = min(a.get_xlim()[0] for a in axes[0]); x1 = max(a.get_xlim()[1] for a in axes[0])
        y0 = min(a.get_ylim()[0] for a in axes[0]); y1 = max(a.get_ylim()[1] for a in axes[0])
        for a in axes[0]:
            a.set_xlim(x0, x1); a.set_ylim(y0, y1)
    fig.tight_layout()
    path = path or os.path.join(run['dir'], f"map_{'_vs_'.join(names)}.png")
    fig.savefig(path, dpi=300, facecolor=BG, bbox_inches='tight')
    print(f"  saved {path}")
    if show:
        plt.show()
    plt.close(fig)
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--city', required=True)
    ap.add_argument('--strategy', default='connector')
    ap.add_argument('--compare', default=None, help='second strategy shown beside the first, e.g. cascade')
    ap.add_argument('--out', default='Connector_Analysis')
    ap.add_argument('--mode', default='bottleneck')
    ap.add_argument('--basemap', choices=['none', 'dark'], default='none')
    a = ap.parse_args(argv)
    plot_strategy_map(a.city, a.strategy, a.compare, basemap=None if a.basemap == 'none' else a.basemap,
                      show=False, out=a.out, mode=a.mode)


if __name__ == '__main__':
    if 'ipykernel' in sys.modules:
        print("strategy_maps loaded. Run: plot_strategy_map('Dallas')  or  "
              "plot_strategy_map('Dallas', compare='cascade')")
    else:
        main()
