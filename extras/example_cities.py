"""
example_cities.py - maps and percolation curves of single cities for talks.

    python extras/example_cities.py Dallas Paris       # writes Results/presentation/example_<city>_*.png
"""
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import extras_common            # noqa: F401  (sets the path to the other folders)
import connector_sites as cs
import minuteness as mn

OUT = os.path.join('Results', 'presentation')
BG, BLUE, ORANGE, GRAY, INK, MUT = '#F7F6F2', '#2A6FDB', '#E8762C', '#C5CBD5', '#14213D', '#4A5568'


def find_place(name, processed=mn.PROCESSED):
    """Processed file of a city. If a name fits several cities, the largest one is taken."""
    hits = [p for p in glob.glob(os.path.join(glob.escape(processed), '*.npz'))
            if name.lower() in os.path.basename(p).lower()]
    if not hits:
        raise FileNotFoundError(f'no processed city matching {name!r} in {processed}/')
    best, best_w = None, -1.0
    for h in hits:
        with np.load(h, allow_pickle=False) as f:
            w = float(f['pop'].sum()) if f['pop'].size else 0.0
        if w > best_w:
            best, best_w = h, w
    return best


def city_state(path, minutes=15.0):
    """Walking times, residents, 15-minute areas and measures of a city."""
    city = mn.City(path)
    cfg = dict(mn.MAIN)
    names, cd = city.class_dist(cfg['basket'])
    w, active, wkind = city.weights(cfg['weight'], cfg['boundary'])
    m_min = np.where(active, mn.aggregate(cd, cfg['agg']) * 60.0 / (1000.0 * cfg['speed_kmh']), np.inf)
    occ = (m_min <= minutes) & active
    labels, comp_w = cs._components(city.A, occ, w)
    big = int(np.argmax(comp_w)) if comp_w.size else -1
    res = mn.evaluate(city, curve=True)
    return city, m_min, w, active, occ, labels, big, res, wkind


def plot_maps(city, m_min, w, active, occ, labels, big, res, title, path):
    """Two maps: the walking time, and the 15-minute areas."""
    xy = city.coords[active]
    mm = m_min[active]
    ms = float(np.clip(3e5 / max(len(xy), 1), 0.3, 12))
    fig, axes = plt.subplots(1, 2, figsize=(18, 8.6))
    fig.patch.set_facecolor(BG)
    # left: walking time to the farthest need
    ax = axes[0]
    order = np.argsort(-np.nan_to_num(mm, posinf=1e9))
    sc = ax.scatter(xy[order, 0], xy[order, 1], c=np.clip(mm[order], 0, 45), cmap='viridis_r', vmin=0, vmax=45,
                    s=ms, lw=0, rasterized=True)
    cb = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.01)
    cb.set_label('Minutes to the farthest of the 7 needs', fontsize=15)
    ax.set_title('Minuteness of every street corner', fontsize=20, color=INK, loc='left')
    # right: 15-minute areas
    ax = axes[1]
    lab = labels[active]
    o = occ[active]
    col = np.where(~o, GRAY, np.where(lab == big, BLUE, ORANGE))
    for c, z in ((GRAY, 0), (ORANGE, 1), (BLUE, 2)):
        k = col == c
        ax.scatter(xy[k, 0], xy[k, 1], c=c, s=ms, lw=0, rasterized=True, zorder=z)
    ax.set_title('15-minute areas: blue = largest, orange = islands', fontsize=20, color=INK, loc='left')
    for ax in axes:
        ax.set_aspect('equal'); ax.axis('off'); ax.set_facecolor(BG)
    fig.suptitle(f"{title}: {res['coverage']:.0%} of residents within 15 min, "
                 f"{res['largest_cluster']:.0%} in the largest connected area", fontsize=22, color=INK, x=0.01,
                 ha='left')
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=BG)
    plt.close(fig)


def plot_curve(res, title, path, tau_max=None):
    """The percolation curve."""
    c = res['_curve']
    tc, t95 = res.get('tau_c_min', np.nan), res.get('t_target_min', np.nan)
    hi = tau_max or float(min(c.tau_min.max(), max(60.0, 1.3 * (t95 if np.isfinite(t95) else 60.0))))
    fig, ax = plt.subplots(figsize=(12, 7.5))
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    ax.plot(c.tau_min, c.coverage, color=ORANGE, lw=4, label='Residents within τ (coverage)')
    ax.plot(c.tau_min, c.P_inf, color=BLUE, lw=4, label='Residents in the largest connected area')
    a2 = ax.twinx()
    a2.fill_between(c.tau_min, c.chi, color='#8A94A6', alpha=0.25, lw=0)
    a2.plot(c.tau_min, c.chi, color='#8A94A6', lw=2.5, label='Susceptibility χ (own scale)')
    a2.set_yticks([]); a2.set_ylim(0, max(c.chi.max(), 1e-9) * 2.2)
    for (x, ls, lb), ytxt in zip(
        ((15.0, ':', '15 min'), (tc, '--', f'τc = {tc:.1f}'), (t95, '-', f't95 = {t95:.1f}')), (1.17, 1.09, 1.01)):
        if np.isfinite(x) and x <= hi:
            ax.axvline(x, color=INK, ls=ls, lw=1.8)
            ax.text(x + 0.4, ytxt, lb, fontsize=17, color=INK)
    ax.set_xlim(0, hi); ax.set_ylim(0, 1.25); ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xlabel('Walking-time threshold τ (min)', fontsize=20, color=INK)
    ax.set_ylabel('Share of residents', fontsize=20, color=INK)
    ax.tick_params(labelsize=16, colors=MUT)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False); a2.spines[s].set_visible(False)
    a2.spines['left'].set_visible(False)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=16, loc='upper left', bbox_to_anchor=(0, 0.93))
    ax.set_title(title, fontsize=22, color=INK, loc='left')
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=BG)
    plt.close(fig)


def make(names=('Dallas', 'Paris'), processed=mn.PROCESSED, out_dir=OUT):
    """All figures for a list of cities."""
    os.makedirs(out_dir, exist_ok=True)
    summary = {}
    for name in names:
        try:
            path = find_place(name, processed)
        except FileNotFoundError as e:
            print(e)
            continue
        city, m_min, w, active, occ, labels, big, res, wkind = city_state(path)
        slug = name.lower().replace(' ', '_')
        plot_maps(city, m_min, w, active, occ, labels, big, res, city.place,
                  os.path.join(out_dir, f'example_{slug}_maps.png'))
        plot_curve(res, city.place, os.path.join(out_dir, f'example_{slug}_curve.png'))
        summary[name] = dict(place=city.place, weight=wkind, residents=float(w.sum()),
                             **{k: (None if not np.isfinite(res.get(k, np.nan)) else round(float(res[k]), 3))
                                for k in ('coverage', 'largest_cluster', 'median_min', 'tau_c_min', 't_target_min')})
        print(name, summary[name])
    with open(os.path.join(out_dir, 'example_cities.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    return summary


if __name__ == '__main__':
    make(sys.argv[1:] or ('Dallas', 'Paris'))
