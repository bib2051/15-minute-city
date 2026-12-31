"""
paper_figures.py - the ten figures of the paper.

    Fig. 1    proximity gap: how it is measured, two maps, and its distribution over the residents
    Fig. 2    percolation of 15-minute places: a toy lattice, two maps, and the curves of two cities
    Fig. 3    the gap by region, the curves by income group, and the correlations with development
    Fig. 4    robustness of the correlations, the null models, and two cities with the same coverage
    Fig. 5    the placement rules
    Fig. 6    distance to the 15-minute goal
    Fig. 7    quality of the map: completeness, health facilities, other definitions
    Fig. 8    density, supply, and the gap
    Fig. 9    islands in the data and in the null models
    Fig. 10   shape of the transition

    python analysis/paper_figures.py                     # all figures
    python analysis/paper_figures.py --only 3 6          # some of them
    python analysis/paper_figures.py --cities Dallas Paris --pair Amsterdam Rotterdam

The figures are written to Results/paper_figures/ as Fig1.pdf ... Fig10.pdf, with a PNG of each. They read the results
of the pipeline and the tables of the other analysis scripts, so run those first. If the input of a panel is missing,
the panel stays empty and names the file, and the other panels are still drawn.

All figures use Times New Roman (or the closest font that is installed), 7 to 9 pt text at the printed size, and
colors that color-blind readers can tell apart. The maps are stored as images inside the PDF, so the files stay small.
"""
import argparse
import glob
import os
import traceback

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator
from scipy import ndimage
from scipy.sparse.csgraph import dijkstra
from scipy.stats import spearmanr

from common import INCOME_ORDER, MINUTES, OUT as TABLES, PROCESSED, R, city_table
import connector_sites as cs
import minuteness as mn

FIG_DIR = os.path.join(R, 'paper_figures')
WIDTH = 6.5                     # inches, the text width of the paper

# colors (Okabe and Ito)
INK, MUTED, GRAY, LIGHT = '#222222', '#6B6B6B', '#BDBDBD', '#E9E9E9'
BLUE, ORANGE, RED, GREEN, SKY = '#0072B2', '#E69F00', '#D55E00', '#009E73', '#56B4E9'
INCOME = list(zip(INCOME_ORDER, ('High', 'Upper-middle', 'Lower-middle', 'Low'), (BLUE, SKY, ORANGE, RED)))
STRATEGIES = [('connector', 'Connector', BLUE), ('coverage', 'Coverage', ORANGE), ('random', 'Random', '#8C8C8C'),
              ('worst', 'Worst-first', RED), ('cascade', 'Cascading grid', GREEN)]
REGION_SHORT = {
    'Australia and New Zealand': 'Australia & NZ', 'Central and Southern Asia': 'Central & S Asia',
    'Eastern and South-Eastern Asia': 'East & SE Asia', 'Latin America and the Caribbean': 'Latin America',
    'Northern Africa and Western Asia': 'N Africa & W Asia', 'Northern America': 'North America',
    'Sub-Saharan Africa': 'Sub-Saharan Africa', 'Europe': 'Europe', 'Oceania': 'Oceania'
}

# the script that writes a table, for the message in an empty panel
WRITTEN_BY = {
    'base_table.csv': 'sample.py', 'health_facilities.csv': 'sample.py --health-list',
    'measures_and_development.csv': 'development.py', 'completeness_cutoffs.csv': 'development.py',
    'other_definitions.csv': 'robustness.py', 'density_supply_per_city.csv': 'supply.py',
    'scaling_fit.csv': 'supply.py', 'supply_per_city.csv': 'supply.py',
    'simulated_city.csv': 'simulated_city.py simulate', 'islands_per_city.csv': 'islands.py null-models',
    'islands_and_development.csv': 'islands.py null-models', 'strategy_steps.csv': 'run_pipeline.py interventions',
    'strategy_measures.csv': 'run_pipeline.py interventions', 'correlations.csv': 'run_pipeline.py summaries',
    'correlations_null-relocate.csv': 'run_pipeline.py summaries'
}
_CACHE = {}
_EMPTY = []                     # inputs that were missing


# ---------------------------------------------------------------------------------------------------------------
# Style and small helpers
# ---------------------------------------------------------------------------------------------------------------
def setup_style():
    """Fonts, sizes and lines of all figures."""
    have = {f.name for f in font_manager.fontManager.ttflist}
    serif = [f for f in ('Times New Roman', 'Times', 'Liberation Serif', 'Nimbus Roman', 'Nimbus Roman No9 L',
                         'TeX Gyre Termes', 'STIXGeneral') if f in have]
    if 'Times New Roman' not in have:
        print(f"Times New Roman is not installed here; using {serif[0] if serif else 'the default serif font'}.")
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': serif + ['DejaVu Serif'], 'mathtext.fontset': 'stix',
        'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
        'legend.fontsize': 7, 'axes.linewidth': 0.6, 'axes.edgecolor': INK, 'axes.labelcolor': INK,
        'xtick.color': INK, 'ytick.color': INK, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.major.pad': 2, 'ytick.major.pad': 2,
        'axes.labelpad': 3, 'lines.linewidth': 1.2, 'axes.spines.top': False, 'axes.spines.right': False,
        'legend.frameon': False, 'legend.handlelength': 1.5, 'legend.handletextpad': 0.5,
        'legend.borderaxespad': 0.3, 'legend.labelspacing': 0.3, 'figure.dpi': 100, 'savefig.dpi': 300,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.unicode_minus': True})


def head(ax, letter, title=None, x=-24):
    """Letter of the panel and an optional short title, just above the upper left corner."""
    ax.annotate(f'({letter})', xy=(0, 1), xycoords='axes fraction', xytext=(x, 5), textcoords='offset points',
                fontsize=9, fontweight='bold', ha='left', va='bottom', color=INK, annotation_clip=False)
    if title:
        ax.annotate(title, xy=(0, 1), xycoords='axes fraction', xytext=(x + 17, 5), textcoords='offset points',
                    fontsize=8, ha='left', va='bottom', color=INK, annotation_clip=False)


def missing(ax, what):
    """An empty panel that names the missing file and the script that writes it."""
    script = WRITTEN_BY.get(os.path.basename(what))
    what += f' (written by {script})' if script else ''
    ax.set_axis_off()
    ax.text(0.5, 0.5, f'missing input\n{what}', transform=ax.transAxes, ha='center', va='center',
            fontsize=6.5, color=MUTED, wrap=True)
    _EMPTY.append(what)
    print(f'    panel left empty: {what}')


def draw(fn, ax, *args, **kw):
    """Draws one panel. A missing file or an error leaves the panel empty and does not stop the figure."""
    try:
        return fn(ax, *args, **kw)
    except Exception as e:
        if isinstance(e, FileNotFoundError):
            what = str(e).split('\n')[0]
        else:
            traceback.print_exc()
            what = f'{type(e).__name__}: {e}'
        axs = ax if isinstance(ax, (list, tuple)) else [ax]
        missing(axs[0], what)
        for a in axs[1:]:
            a.set_axis_off()


def save(fig, name):
    """Writes a figure as PDF and PNG."""
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path + '.pdf', bbox_inches='tight', pad_inches=0.08)      # room for the panel letters at the edge
    fig.savefig(path + '.png', dpi=200, bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)
    print(f'  wrote {path}.pdf')


def need(path):
    """The path itself, or an error that ends up in the empty panel."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return path


def hbox(ax, data, **kw):
    """Horizontal box plot. The name of the option has changed in newer versions of matplotlib."""
    try:
        return ax.boxplot(data, orientation='horizontal', **kw)
    except TypeError:
        return ax.boxplot(data, vert=False, **kw)


def common_span(names):
    """Width and height in meters that fit both cities of a pair, so that the two maps have one scale."""
    spans = []
    for name in names:
        try:
            st = city_state(name)
            xy = st['city'].coords[st['active']]
            spans.append((np.ptp(xy[:, 0]), np.ptp(xy[:, 1])))
        except Exception:
            return None
    return (max(s[0] for s in spans), max(s[1] for s in spans)) if spans else None


def fix_span(ax, xy, span):
    """Centers a map on its city and sets the common width and height."""
    if span is None:
        return
    cx, cy = (xy[:, 0].min() + xy[:, 0].max()) / 2, (xy[:, 1].min() + xy[:, 1].max()) / 2
    w, h = span[0] * 1.03, span[1] * 1.10
    ax.set_xlim(cx - w / 2, cx + w / 2)
    ax.set_ylim(cy - h / 2, cy + h / 2)


def scalebar(ax, xy, span=None):
    """Scale bar in the lower left corner."""
    w, h = np.ptp(xy[:, 0]), np.ptp(xy[:, 1])
    ref = span[0] if span else w
    length = next((L for L in (1e3, 2e3, 5e3, 10e3, 20e3, 50e3) if L >= ref / 7), 50e3)
    x0, y0 = xy[:, 0].min(), xy[:, 1].min() - 0.04 * h
    ax.plot([x0, x0 + length], [y0, y0], color=INK, lw=1.2, solid_capstyle='butt', zorder=5)
    ax.text(x0 + length + 0.015 * w, y0, f'{length / 1000:g} km', ha='left', va='center', fontsize=6.5,
            color=INK, zorder=5)


def point_size(n, panel_in=3.0):
    """Size of the markers with which n intersections roughly fill a panel of this width."""
    return float(np.clip((panel_in * 72) ** 2 / max(n, 1), 0.03, 4.0))


# ---------------------------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------------------------
def table(name):
    """A table of Results/analysis."""
    return pd.read_csv(need(os.path.join(TABLES, name)), low_memory=False)


def cities(ghsl_csv=None):
    """The city table with the gap E of the median resident and E95."""
    if 'm' in _CACHE:
        return _CACHE['m']
    need(os.path.join(TABLES, 'base_table.csv'))
    m = city_table(ghsl_csv).copy()
    m['E'] = np.log(m.median_min / MINUTES)
    m['E95'] = np.log(m.t_target_min / MINUTES)
    m['region'] = m.sdg_region.map(lambda x: REGION_SHORT.get(x, x))
    _CACHE['m'] = m
    return m


def find_npz(name):
    """Processed file of a city. If a name fits several cities, the one with the most residents is taken."""
    hits = [p for p in glob.glob(os.path.join(glob.escape(PROCESSED), '*.npz'))
            if name.lower() in os.path.basename(p).lower()]
    if not hits:
        raise FileNotFoundError(f'{PROCESSED}/*{name}*.npz')
    if len(hits) > 1:
        def residents(p):
            with np.load(p, allow_pickle=False) as f:
                return float(f['pop'].sum()) if f['pop'].size else 0.0
        hits.sort(key=residents, reverse=True)
    return hits[0]


def city_state(name):
    """Minuteness, residents and 15-minute areas of one city, from its processed file."""
    if ('city', name) in _CACHE:
        return _CACHE[('city', name)]
    city = mn.City(find_npz(name))
    cfg = dict(mn.MAIN)
    names, cd = city.class_dist(cfg['basket'])
    w, active, _ = city.weights(cfg['weight'], cfg['boundary'])
    to_min = 60.0 / (1000.0 * cfg['speed_kmh'])
    m_min = np.where(active, mn.aggregate(cd, cfg['agg']) * to_min, np.inf)
    occ = (m_min <= cfg['minutes']) & active
    labels, comp_w = cs._components(city.A, occ, w)
    st = dict(name=name, city=city, place=city.place, names=names, cd=cd, w=w, active=active, m=m_min, occ=occ,
              labels=labels, big=int(np.argmax(comp_w)) if comp_w.size else -1, to_min=to_min, cfg=cfg)
    _CACHE[('city', name)] = st
    return st


def curve(st):
    """Percolation curve of a city, from Results/curves/ or computed if the file is missing."""
    f = os.path.join(R, 'curves', f"{st['place']}.csv")
    if os.path.exists(f):
        return pd.read_csv(f)
    print(f"    computing the curve of {st['place']} ({f} not found)")
    return mn.evaluate(st['city'], curve=True)['_curve']


def steps(place):
    """The stored placement runs of a city."""
    return pd.read_csv(need(os.path.join(R, 'Interventions', place, 'strategy_steps.csv')))


def t95_of(st, c):
    """t95 of a city, from the city table or from the curve."""
    m = _CACHE.get('m')
    if m is not None:
        r = m.loc[m.place == st['place'], 't_target_min']
        if len(r) and np.isfinite(r.iloc[0]):
            return float(r.iloc[0])
    hit = c.tau_min[c.P_inf >= 0.95]
    return float(hit.iloc[0]) if len(hit) else np.nan


# ---------------------------------------------------------------------------------------------------------------
# Maps and toy pictures. Every function whose name starts with p_ draws one panel.
# ---------------------------------------------------------------------------------------------------------------
def p_schematic_minuteness(ax):
    """A small street grid with the walk from intersection i to the nearest amenity of four needs."""
    n, block_min = 7, 3.0                                     # a block of 250 m takes 3 minutes at 5 km/h
    for k in range(n):
        ax.plot([0, n - 1], [k, k], color=LIGHT, lw=1.6, zorder=0, solid_capstyle='round')
        ax.plot([k, k], [0, n - 1], color=LIGHT, lw=1.6, zorder=0, solid_capstyle='round')
    home = (3, 3)
    needs = [('Food', (4, 3), [(3, 3), (4, 3)], (5, 4), 'left'),
             ('Park', (3, 5), [(3, 3), (3, 5)], (5, 2), 'left'),
             ('School', (1, 4), [(3, 3), (1, 3), (1, 4)], (0, 6), 'center'),
             ('Clinic', (6, 0), [(3, 3), (3, 0), (6, 0)], (0, 6), 'center')]
    times = [sum(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(p[:-1], p[1:])) * block_min
             for _, _, p, _, _ in needs]
    for (name, (x, y), path, off, ha), t in zip(needs, times):
        bind = t == max(times)
        col = RED if bind else MUTED
        px, py = zip(*path)
        ax.plot(px, py, color=col, lw=2.2 if bind else 1.3, zorder=2, solid_capstyle='round',
                solid_joinstyle='round')
        ax.scatter([x], [y], marker='s', s=38, color=col, zorder=3, edgecolors='white', linewidths=0.6)
        ax.annotate(f'{name}, {t:.0f} min', (x, y), xytext=off, textcoords='offset points', fontsize=7,
                    color=col, ha=ha, va='bottom')
    ax.scatter(*home, s=46, color=INK, zorder=4, edgecolors='white', linewidths=0.6)
    ax.annotate('$i$', home, xytext=(-9, -10), textcoords='offset points', fontsize=9, color=INK)
    t = max(times)
    ax.text(0.5, -0.04, rf'$m_i=\max_k\,d_k(i)/v={t:.0f}$ min,   $E_i=\ln({t:.0f}/15)={np.log(t / 15):+.2f}$',
            transform=ax.transAxes, ha='center', va='top', fontsize=7.5, color=INK)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(-0.5, n - 0.2)
    ax.set_aspect('equal')
    ax.set_axis_off()


def p_map_gap(ax, name, colorbar=True, span=None):
    """Map of the proximity gap E_i."""
    st = city_state(name)
    a = st['active']
    xy = st['city'].coords[a]
    E = np.log(st['m'][a] / MINUTES)
    E = np.where(np.isfinite(E), E, 1.5)
    order = np.argsort(np.abs(E))                             # extreme values drawn last
    sc = ax.scatter(xy[order, 0], xy[order, 1], c=np.clip(E[order], -1.5, 1.5), cmap='RdBu_r',
                    norm=TwoSlopeNorm(0, -1.5, 1.5), s=point_size(len(xy)), lw=0, rasterized=True)
    ax.set_aspect('equal')
    ax.set_axis_off()
    scalebar(ax, xy, span)
    fix_span(ax, xy, span)
    if colorbar:
        cax = ax.inset_axes([0.62, -0.035, 0.36, 0.022])
        cb = plt.colorbar(sc, cax=cax, orientation='horizontal')
        cb.set_ticks([-1, 0, 1])
        cb.ax.tick_params(labelsize=6, length=1.5, width=0.4, pad=1)
        cb.outline.set_linewidth(0.4)
        cax.text(-0.04, 0.5, '$E_i$', transform=cax.transAxes, ha='right', va='center', fontsize=7)


def p_map_clusters(ax, name, legend=False, span=None):
    """Map of the 15-minute places: the largest area and the islands."""
    st = city_state(name)
    a = st['active']
    xy, w = st['city'].coords[a], st['w'][a]
    occ, lab = st['occ'][a], st['labels'][a]
    cat = np.where(~occ, 0, np.where(lab == st['big'], 2, 1))
    s = point_size(len(xy))
    for k, col in ((0, LIGHT), (1, ORANGE), (2, BLUE)):
        sel = cat == k
        ax.scatter(xy[sel, 0], xy[sel, 1], s=s, c=col, lw=0, rasterized=True, zorder=k)
    ax.set_aspect('equal')
    ax.set_axis_off()
    scalebar(ax, xy, span)
    fix_span(ax, xy, span)
    W = w.sum()
    C, P = w[cat > 0].sum() / W, w[cat == 2].sum() / W
    c_text, p_text = (f'{v:.2f}' if v >= 0.1 else f'{v:.3f}' for v in (C, P))
    ax.text(1.0, 1.0, rf'$C={c_text}$, $P_\infty={p_text}$', transform=ax.transAxes, ha='right', va='bottom',
            fontsize=7, color=MUTED)
    if legend:
        ax.legend(
            handles=[
                Patch(color=BLUE, label='Largest 15-minute area'),
                Patch(color=ORANGE, label='Other islands'),
                Patch(color=LIGHT, label='Not a 15-minute place')
            ], loc='upper left', bbox_to_anchor=(0.0, -0.03), ncol=3, fontsize=6.5, handlelength=1.0,
            handleheight=0.8, columnspacing=1.0, borderaxespad=0)
    return C, P


def p_gap_distribution(ax, names, colors=(RED, BLUE)):
    """Distribution of the gap over the residents of two cities."""
    bins = np.linspace(-3, 3, 61)
    for name, col in zip(names, colors):
        st = city_state(name)
        a = st['active'] & np.isfinite(st['m']) & (st['w'] > 0)
        E, w = np.log(st['m'][a] / MINUTES), st['w'][a]
        h, _ = np.histogram(np.clip(E, bins[0], bins[-1] - 1e-9), bins, weights=w)
        h = h / h.sum() / np.diff(bins)
        ax.fill_between(bins[:-1], h, step='post', color=col, alpha=0.18, lw=0)
        ax.step(bins[:-1], h, where='post', color=col, lw=1.1, label=name)
    ax.axvline(0, color=INK, ls='--', lw=0.7)
    ax.set_xlim(bins[0], bins[-1])
    ax.set_ylim(0, None)
    ax.set_xlabel(r'Proximity gap $E_i=\ln(m_i/15\,\mathrm{min})$')
    ax.set_ylabel('Density over residents')
    ax.legend(loc='upper left')


def toy_field(n=30, seed=5, smooth=1.4, trend=0.8):
    """Random values on a lattice that are similar for neighbors and grow toward the edge, like the walking times."""
    rng = np.random.default_rng(seed)
    z = ndimage.gaussian_filter(rng.normal(size=(n, n)), smooth, mode='reflect')
    z = (z - z.mean()) / z.std()
    yy, xx = np.mgrid[0:n, 0:n]
    return z + trend * np.hypot(xx - (n - 1) / 2, yy - (n - 1) / 2) / ((n - 1) / 2)


def toy_clusters(occ, weight=None):
    """Connected areas of a lattice, the number of the largest one, and their sizes."""
    lab, k = ndimage.label(occ)
    if k == 0:
        return lab, 0, np.zeros(0)
    wt = np.ones(occ.shape) if weight is None else weight
    sizes = ndimage.sum(wt, lab, index=np.arange(1, k + 1))
    return lab, int(np.argmax(sizes)) + 1, sizes


def toy_draw(ax, occ, extra=None, weight=None):
    """Draws the lattice with the largest area, the islands and the other cells."""
    lab, big, _ = toy_clusters(occ, weight)
    cat = np.where(~occ, 0, np.where(lab == big, 2, 1)) if big else np.zeros(occ.shape, int)
    if extra is not None:
        cat = np.where((cat == 0) & extra, 3, cat)
    cmap = ListedColormap([LIGHT, ORANGE, BLUE, '#C9C9C9'])
    ax.pcolormesh(cat, cmap=cmap, vmin=-0.5, vmax=3.5, edgecolors='white', linewidth=0.3)
    ax.set_aspect('equal')
    ax.set_axis_off()


def p_toy_percolation(axs):
    """Percolation on a toy lattice at three walking times: before, near and after the critical time."""
    z = toy_field()
    levels = np.quantile(z, np.linspace(0.02, 0.98, 200))
    P, chi, frac = [], [], []
    for lev in levels:
        occ = z <= lev
        _, big, sizes = toy_clusters(occ)
        s_max = sizes.max() if sizes.size else 0
        P.append(s_max / z.size)
        chi.append(((sizes ** 2).sum() - s_max ** 2) / z.size if sizes.size else 0)
        frac.append(occ.mean())
    P, chi, frac = map(np.array, (P, chi, frac))
    ic = int(np.argmax(chi))
    i_lo = int(np.argmin(np.abs(frac - 0.55 * frac[ic])))
    i_hi = int(np.argmax(P >= 0.75)) if (P >= 0.75).any() else len(levels) - 1
    for ax, i, t in zip(axs, (i_lo, ic, i_hi), (r'small $\tau$', r'$\tau\approx\tau_c$', r'large $\tau$')):
        toy_draw(ax, z <= levels[i])
        ax.set_title(rf'{t}:  $P_\infty={P[i]:.2f}$', fontsize=7.5, loc='center', pad=2)


def p_toy_strategies(axs):
    """The coverage rule and the connector in a toy city with two islands and a dense area without amenities."""
    n = 30
    yy, xx = np.mgrid[0:n, 0:n]
    dense = np.hypot(xx - 7, yy - 23) <= 4.5
    w = np.where(dense, 2.5, 1.0)
    occ0 = (np.hypot(xx - 7, yy - 9) <= 5) | (np.hypot(xx - 21, yy - 9) <= 5)
    W = w.sum()
    c0 = w[occ0].sum() / W
    _, _, s0 = toy_clusters(occ0, w)
    p0 = s0.max() / W
    for ax, (title, site) in zip(axs, (('Coverage rule', (7, 23)), ('Connector rule', (14, 9)))):
        occ = occ0 | (np.hypot(xx - site[0], yy - site[1]) <= 3.6)
        toy_draw(ax, occ, extra=dense, weight=w)
        _, _, sizes = toy_clusters(occ, w)
        c1, p1 = w[occ].sum() / W, sizes.max() / W
        ax.add_patch(Circle((site[0] + 0.5, site[1] + 0.5), 3.6, fill=False, ls='--', lw=0.7, ec=INK))
        ax.scatter([site[0] + 0.5], [site[1] + 0.5], marker='*', s=60, color=INK, zorder=5, lw=0)
        ax.set_title(title, fontsize=7.5, loc='center', pad=2)
        ax.text(0.5, -0.03, f'covered {c0:.0%} → {c1:.0%}\nlargest area {p0:.0%} → {p1:.0%}',
                transform=ax.transAxes, ha='center', va='top', fontsize=6.5, color=INK, linespacing=1.2)


# ---------------------------------------------------------------------------------------------------------------
# Curves and statistics
# ---------------------------------------------------------------------------------------------------------------
def p_curves(ax, name, legend=False, xmax=80):
    """Coverage, largest area and susceptibility of a city against the walking time."""
    st = city_state(name)
    c = curve(st)
    tc = float(c.tau_min[c.chi.idxmax()]) if c.chi.max() > 0 else np.nan
    t95 = t95_of(st, c)
    ax.plot(c.tau_min, c.coverage, color=ORANGE, label='Coverage $C$')
    ax.plot(c.tau_min, c.P_inf, color=BLUE, label=r'Largest area $P_\infty$')
    a2 = ax.twinx()
    # chi is a number of residents and not a share, so it is drawn relative to its peak
    chi_n = c.chi / c.chi.max() if c.chi.max() > 0 else c.chi * 0
    a2.fill_between(c.tau_min, chi_n, color=GRAY, alpha=0.35, lw=0, label=r'Susceptibility $\chi/\chi_{\max}$')
    a2.set_ylim(0, 1.0)
    a2.set_yticks([])
    for s in ('top', 'right', 'left'):
        a2.spines[s].set_visible(False)
    ax.set_zorder(a2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.axvline(MINUTES, color=MUTED, ls=':', lw=0.8)
    trans = ax.get_xaxis_transform()
    for x, ls, lab, y in ((tc, '--', r'$\tau_c$', 1.01), (t95, '-', r'$t_{95}$', 1.09)):
        if np.isfinite(x) and x <= xmax:
            ax.axvline(x, color=INK, ls=ls, lw=0.7)
            ax.text(x, y, lab, transform=trans, ha='center', va='bottom', fontsize=7)
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, 1)
    ax.set_xlabel(r'Walking time $\tau$ (min)')
    ax.set_ylabel('Share of residents')
    if legend:
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = a2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc='lower right')
    return tc, t95


def p_regions(ax, m):
    """Gap of the median resident by world region."""
    d = m[m.main & np.isfinite(m.E)]
    n = d.region.value_counts()
    if (n < 5).any():
        print(f"    regions with fewer than 5 cities left out of the box plot: {dict(n[n < 5])}")
    d = d[d.region.isin(n[n >= 5].index)]
    order = d.groupby('region').E.median().sort_values(ascending=False).index.tolist()
    data = [d.E[d.region == r].values for r in order]
    hbox(ax, data, widths=0.55, showfliers=False, patch_artist=True,
               medianprops=dict(color=INK, lw=1.1), boxprops=dict(facecolor='#D6E4F0', edgecolor=MUTED, lw=0.6),
               whiskerprops=dict(color=MUTED, lw=0.6), capprops=dict(lw=0))
    ax.set_yticks(range(1, len(order) + 1))
    ax.set_yticklabels(order)
    ax.tick_params(axis='y', length=0)
    ax.axvline(0, color=INK, ls='--', lw=0.7)
    ax.set_xlabel('Median gap $E$ of the city')
    ax.spines['left'].set_visible(False)


def p_curves_income(ax, m):
    """Median curve of the largest area in every income group, with the quartiles."""
    d = m[m.main]
    files = {p: os.path.join(R, 'curves', f'{p}.csv') for p in d.place}
    if not any(os.path.exists(f) for f in files.values()):
        raise FileNotFoundError(os.path.join(R, 'curves', '<place>.csv'))
    grid = np.arange(0, 90.25, 0.25)
    for inc, lab, col in INCOME:
        Y = []
        for p in d.place[d.income == inc]:
            if os.path.exists(files[p]):
                c = pd.read_csv(files[p])
                Y.append(np.interp(grid, c.tau_min, c.P_inf, right=c.P_inf.iloc[-1]))
        if Y:
            Y = np.array(Y)
            ax.fill_between(grid, np.percentile(Y, 25, 0), np.percentile(Y, 75, 0), color=col, alpha=0.15, lw=0)
            ax.plot(grid, np.median(Y, 0), color=col, label=lab)
    ax.axvline(MINUTES, color=MUTED, ls=':', lw=0.8)
    ax.set_xlim(0, 90)
    ax.set_ylim(0, 1)
    ax.set_xlabel(r'Walking time $\tau$ (min)')
    ax.set_ylabel(r'Largest area $P_\infty(\tau)$')
    ax.legend(loc='lower right', title='Income group', title_fontsize=7)


def p_forest(axs):
    """Correlations of the five measures with HDI and GDP per capita: over all cities, with controls, within
    countries."""
    t = table('measures_and_development.csv')
    rows = ['median_min', 'coverage', 'largest_cluster', 'tau_c_min', 't_target_min']
    labels = ['$E$', '$C(15)$', r'$P_\infty(15)$', r'$\tau_c$', '$t_{95}$']
    y = np.arange(len(rows))[::-1].astype(float)
    kinds = [('raw', 'Pooled', 'o', INK, 0.22), ('partial', 'Partial', 'D', MUTED, 0.0),
             ('within', 'Within countries', '^', BLUE, -0.22)]
    for ax, ind, name in zip(axs, ('HDI', 'GDP per capita'), ('HDI', 'GDP per capita')):
        d = t[t.indicator == ind].set_index('measure').reindex(rows)
        for k, lab, mk, col, off in kinds:
            v = d[k].to_numpy()
            lo, hi = d.get(f'{k}_lo'), d.get(f'{k}_hi')
            err = None if lo is None else np.vstack([v - lo.to_numpy(), hi.to_numpy() - v])
            ax.errorbar(v, y + off, xerr=err, fmt=mk, ms=3.2, color=col, mfc=col if mk != 'D' else 'white',
                        mec=col, elinewidth=0.7, capsize=0, label=lab)
        ax.axvline(0, color=GRAY, lw=0.6, zorder=0)
        ax.set_xlim(-0.85, 0.85)
        ax.set_xticks([-0.5, 0, 0.5])
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_title(name, loc='center', fontsize=7.5, pad=2)
        ax.set_xlabel(r'Spearman $\rho$')
        ax.tick_params(axis='y', length=0)
        ax.spines['left'].set_visible(False)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels(labels)
    axs[1].set_yticks(y)
    axs[1].set_yticklabels([])
    axs[0].legend(loc='upper center', bbox_to_anchor=(1.04, -0.24), ncol=3, handletextpad=0.2, columnspacing=1.2)


def p_countries(ax, m):
    """Median city of every country with at least three cities: the gap against HDI."""
    if 'HDI' not in m:
        raise FileNotFoundError('GHSL socioeconomic file (HDI)')
    d = m[m.main]
    g = d.groupby('country').agg(median_min=('median_min', 'median'), HDI=('HDI', 'median'), n=('place', 'size'),
                                 income=('income', lambda s: s.mode().iloc[0] if s.notna().any() else np.nan))
    g['E'] = np.log(g.median_min / MINUTES)
    g = g[(g.n >= 3) & g.HDI.notna() & np.isfinite(g.E)]
    for inc, lab, col in INCOME:
        e = g[g.income == inc]
        ax.scatter(e.HDI, e.E, s=10, color=col, lw=0, alpha=0.9, label=lab)
    rho = spearmanr(g.HDI, g.E)[0]
    ax.text(0.97, 0.95, rf'$\rho={rho:.2f}$' + f'\n{len(g)} countries', transform=ax.transAxes, ha='right',
            va='top', fontsize=7, color=INK)
    ax.axhline(0, color=INK, ls='--', lw=0.7)
    ax.set_xlabel('HDI (median city of the country)')
    ax.set_ylabel('Median gap $E$')
    return rho, len(g)


def p_cutoffs(ax):
    """The correlations when the completeness cutoff of the main sample changes."""
    t = table('completeness_cutoffs.csv')
    x = t.min_completeness
    ax.axvspan(0.19, 0.21, color=LIGHT, lw=0, zorder=0)
    ax.plot(x, t.rho_hdi, '-o', color=INK, ms=3, label='HDI')
    ax.plot(x, t.rho_hdi_partial, '--o', color=INK, ms=3, mfc='white', label='HDI, partial')
    ax.plot(x, t.rho_aged65, '-s', color=ORANGE, ms=3, label='Share aged 65+')
    ax.set_xticks(list(x))
    ax.set_xticklabels([f'{v:g}' for v in x])
    ax.set_ylim(-0.8, -0.4)
    ax.set_yticks([-0.8, -0.7, -0.6, -0.5, -0.4])
    ax.set_xlabel('Minimum completeness score')
    ax.set_ylabel(r'Spearman $\rho$ with $E$')
    ax.legend(loc='upper right')


def p_nulls(ax):
    """Correlations of the median walk with the indicators, in the data and in the two null models."""
    pts = []
    for f, lab, mk, col, face, s in (
            (os.path.join(R, 'correlations_null-relocate.csv'), 'Relocation null', 's', RED, 'white', 18),
            (os.path.join(R, 'correlations.csv'), 'Label null', 'o', BLUE, BLUE, 7)):
        c = pd.read_csv(need(f))
        c = c[(c.measure == 'median_min') & (c.get('variant', 'main') == 'main')]
        if 'min_completeness' in c:
            c = c[np.isclose(c.min_completeness, 0.2)]
        if 'primary' in c:
            c = c[c.primary.astype(bool)]
        c = c[c.indicator.astype(str).str.startswith('GHSL')]      # the indicators of the paper
        ax.scatter(c.rho, c.rho_null_mean, marker=mk, s=s, facecolors=face, edgecolors=col, lw=0.7, label=lab,
                   zorder=3)
        pts.append(c)
    ax.plot([-0.85, 0.85], [-0.85, 0.85], color=GRAY, lw=0.7, zorder=0)
    ax.set_xlim(-0.85, 0.85)
    ax.set_ylim(-0.85, 0.85)
    ax.set_aspect('equal')
    ax.set_xlabel(r'Observed $\rho$')
    ax.set_ylabel(r'$\rho$ in the null model')
    ax.legend(loc='upper left')


def effort_grid(df, xs, target=0.95):
    """Largest area of a stored run at given efforts. After the target, the last value is kept."""
    df = df.sort_values('step')
    reached = bool((df.lcc_frac >= target).any())
    v = np.interp(xs, df.effort, df.lcc_frac)
    return np.where(xs <= df.effort.iloc[-1], v, df.lcc_frac.iloc[-1] if reached else np.nan)


def p_strategy_curves(ax, name):
    """Largest area against the effort for the five rules in one city."""
    st = city_state(name)
    s = steps(st['place'])
    for key, lab, col in STRATEGIES:
        df = s[s.strategy == key].sort_values('step')
        if len(df) >= 2:
            ax.plot(df.effort, df.lcc_frac, color=col, lw=2.4 if key == 'connector' else 1.0, label=lab,
                    zorder=2 if key == 'connector' else 3, alpha=0.85 if key == 'connector' else 1.0)
    ax.axhline(0.95, color=MUTED, ls=':', lw=0.8)
    ax.set_xlim(0, min(0.6, max(0.1, s.effort.max() * 1.02)))
    ax.set_ylim(0, 1)
    ax.set_xlabel('Effort $f$ (added / existing + added)')
    ax.set_ylabel(r'Largest area $P_\infty(15)$')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3, columnspacing=1.0)


def p_strategy_ratios(ax):
    """Amenities that the other rules need for 95% of the residents, relative to the connector."""
    t = pd.read_csv(need(os.path.join(R, 'strategy_measures.csv')))
    full = t.groupby('place').strategy.nunique()
    full = set(full[full == full.max()].index)
    t = t[t.place.isin(full)]
    piv = t[t.reached.astype(bool)].pivot_table(index='place', columns='strategy', values='services')
    rows = [(k, lab, col) for k, lab, col in STRATEGIES[1:] if k in piv]
    data = []
    for k, lab, col in rows:
        both = piv[['connector', k]].dropna()
        data.append((both[k] / both.connector).values)
    pos = np.arange(len(rows))[::-1] + 1
    hbox(ax, data, positions=pos, widths=0.5, showfliers=False, patch_artist=True,
               medianprops=dict(color=INK, lw=1.1), boxprops=dict(facecolor='white', edgecolor=MUTED, lw=0.6),
               whiskerprops=dict(color=MUTED, lw=0.6), capprops=dict(lw=0))
    rng = np.random.default_rng(0)
    for (k, lab, col), d, p in zip(rows, data, pos):
        ax.scatter(d, p + rng.uniform(-0.17, 0.17, len(d)), s=4, color=col, alpha=0.6, lw=0, zorder=3)
    ax.axvline(1, color=INK, ls='--', lw=0.7)
    ax.set_xscale('log')
    ax.xaxis.set_minor_locator(NullLocator())
    hi = max(float(np.nanmax(np.concatenate(data))), 2.0)
    ticks = [v for v in (0.5, 1, 2, 5, 10, 20, 50) if v <= hi * 1.2]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(0.8, hi * 1.25)
    ax.set_yticks(pos)
    ax.set_yticklabels([lab for _, lab, _ in rows])
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('Amenities needed relative to the connector')


def p_strategy_map(ax, name, strategy='connector'):
    """Sites that the connector has chosen, and the places that become 15-minute places. The walking times after the
    run are computed again from the recorded sites."""
    st = city_state(name)
    s = steps(st['place'])
    df = s[(s.strategy == strategy) & (s.step > 0) & (s.node >= 0)]
    if df.empty:
        raise FileNotFoundError(f"{strategy} sites in Interventions/{st['place']}/strategy_steps.csv")
    idx = {c: i for i, c in enumerate(st['names'])}
    S = np.zeros((len(df), len(idx)), bool)                    # which needs were added at which site
    for i, cl in enumerate(df.classes_added.fillna('')):
        for c in filter(None, str(cl).split('+')):
            S[i, idx[c]] = True
    sites = df.node.to_numpy(np.int64)
    cd = st['cd'].copy()
    for c in range(cd.shape[0]):
        src = sites[S[:, c]]
        if src.size:
            cd[c] = np.minimum(cd[c], dijkstra(st['city'].A, directed=False, indices=src, min_only=True))
    a, w = st['active'], st['w']
    m1 = np.where(a, mn.aggregate(cd, st['cfg']['agg']) * st['to_min'], np.inf)
    occ1 = (m1 <= MINUTES) & a
    p_after = cs.largest_cluster(st['city'].A, occ1, w) / w.sum()
    print(f"    {name} {strategy}: {len(sites):,} sites, {int(S.sum()):,} amenities; replayed largest area "
          f"{p_after:.3f} (the run recorded {df.lcc_frac.iloc[-1]:.3f})")
    xy = st['city'].coords
    before, newly, still = st['occ'] & a, occ1 & ~st['occ'] & a, a & ~occ1
    sz = point_size(int(a.sum()))
    for sel, col in ((still, LIGHT), (before, BLUE), (newly, ORANGE)):
        ax.scatter(xy[sel, 0], xy[sel, 1], s=sz, c=col, lw=0, rasterized=True)
    ax.scatter(xy[sites, 0], xy[sites, 1], s=1.2, c=INK, lw=0, rasterized=True, zorder=4)
    ax.set_aspect('equal')
    ax.set_axis_off()
    scalebar(ax, xy[a])
    ax.legend(handles=[Patch(color=BLUE, label='15-min before'), Patch(color=ORANGE, label='15-min after'),
                       Patch(color=LIGHT, label='Still beyond'),
                       Line2D([], [], ls='None', marker='o', ms=2, color=INK, label='New amenity site')],
              loc='upper left', bbox_to_anchor=(0.0, -0.03), ncol=2, fontsize=6.5, handlelength=1.0,
              handleheight=0.8, columnspacing=1.0, borderaxespad=0)


def p_E95(ax, m):
    """Distribution of E95 over the cities."""
    d = m[m.main]
    e = d.E95[np.isfinite(d.E95)]
    bins = np.arange(-0.3, 3.01, 0.1)
    ax.hist(np.clip(e, bins[0], bins[-1] - 1e-9), bins, color='#9DB4CF', lw=0)
    ax.axvline(0, color=INK, ls='--', lw=0.7)
    n_inf = int((~np.isfinite(d.E95)).sum())
    if n_inf:
        ax.text(0.98, 0.95, f'{n_inf} cities never\nreach 95%', transform=ax.transAxes, ha='right', va='top',
                fontsize=6.5, color=MUTED)
    ax.set_xlim(bins[0], bins[-1])
    ax.set_xlabel(r'$E_{95}=\ln(t_{95}/15\,\mathrm{min})$')
    ax.set_ylabel('Cities')


def p_targets(axs, m):
    """The largest area at 15 minutes and the critical time, with the targets that they have to reach."""
    d = m[m.main]
    a1, a2 = axs
    a1.hist(d.largest_cluster.dropna(), np.arange(0, 1.0001, 0.025), color='#9DB4CF', lw=0)
    for v in (0.5, 0.8, 0.95):
        a1.axvline(v, color=INK, ls='--', lw=0.6)
        a1.text(v, 1.0, f'{v:g}', transform=a1.get_xaxis_transform(), ha='center', va='bottom', fontsize=6.5)
    a1.set_xlim(0, 1)
    a1.set_xlabel(r'Largest area at 15 min, $P_\infty(15)$', labelpad=1)
    a1.set_ylabel('Cities')
    tc = d.tau_c_min.dropna()
    a2.hist(tc[tc <= 60], np.arange(0, 60.1, 1.5), color='#C9C9C9', lw=0)
    for v in (15, 20):
        a2.axvline(v, color=INK, ls='--', lw=0.6)
        a2.text(v, 1.0, f'{v}', transform=a2.get_xaxis_transform(), ha='center', va='bottom', fontsize=6.5)
    if (tc > 60).any():
        a2.text(0.99, 0.95, f'{int((tc > 60).sum())} cities above 60 min', transform=a2.transAxes, ha='right',
                va='top', fontsize=6.5, color=MUTED)
    a2.set_xlim(0, 60)
    a2.set_xlabel(r'Critical time $\tau_c$ (min)', labelpad=1)
    a2.set_ylabel('Cities')


def connector_curves():
    """{city: steps of the connector} for every city with a stored run."""
    files = glob.glob(os.path.join(R, 'Interventions', '*', 'strategy_steps.csv'))
    if not files:
        raise FileNotFoundError(os.path.join(R, 'Interventions', '<place>', 'strategy_steps.csv'))
    out = {}
    for f in files:
        s = pd.read_csv(f)
        df = s[s.strategy == 'connector'].sort_values('step')
        if len(df) >= 2 and df.effort.notna().any():
            out[os.path.basename(os.path.dirname(f))] = df
    return out


def p_effort_income(ax, m):
    """Largest area against the effort of the connector, for the large cities of every income group."""
    xs = np.linspace(0, 0.5, 201)
    inc = m[m.main.astype(bool)].drop_duplicates('place').set_index('place').income
    runs = connector_curves()
    for g, lab, col in INCOME:
        Y = np.array([effort_grid(df, xs) for p, df in runs.items() if inc.get(p) == g])
        if len(Y):
            ax.fill_between(xs, np.nanpercentile(Y, 25, 0), np.nanpercentile(Y, 75, 0), color=col, alpha=0.15, lw=0)
            ax.plot(xs, np.nanmedian(Y, 0), color=col, label=lab)
    ax.axhline(0.95, color=MUTED, ls=':', lw=0.8)
    ax.set_xlim(0, 0.5)
    ax.set_ylim(0, 1)
    ax.set_xlabel('Effort $f$ (added / existing + added)')
    ax.set_ylabel(r'Largest area $P_\infty(15)$')
    ax.legend(loc='lower right', title='Income group', title_fontsize=7)


def p_distance_region(ax, m):
    """D95 of the large cities by world region."""
    t = pd.read_csv(need(os.path.join(R, 'strategy_measures.csv')))
    keep = m[m.main.astype(bool)].drop_duplicates('place')[['place', 'region']]
    con = t[t.strategy == 'connector'].merge(keep, on='place', how='inner')
    con['D'] = 100 * con.added_per_existing
    con = con[np.isfinite(con.D) & con.region.notna()]
    n = con.region.value_counts()
    con = con[con.region.isin(n[n >= 5].index)]
    order = con.groupby('region').D.median().sort_values(ascending=False).index.tolist()
    data = [con.D[con.region == r].values for r in order]
    hbox(ax, data, widths=0.55, showfliers=False, patch_artist=True,
               medianprops=dict(color=INK, lw=1.1), boxprops=dict(facecolor='#F6D9A8', edgecolor=MUTED, lw=0.6),
               whiskerprops=dict(color=MUTED, lw=0.6), capprops=dict(lw=0))
    ax.set_yticks(range(1, len(order) + 1))
    ax.set_yticklabels(order)
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    ax.set_xlim(0, None)
    ax.set_xlabel(r'Distance to minuteness $D_{95}$ (% of existing amenities)')


def p_completeness(ax, m):
    """Completeness of the buildings in OpenStreetMap by income group."""
    d = m[m.in_scope & m.osm_completeness.notna()]
    data = [d.osm_completeness[d.income == g].clip(upper=1.2).values for g, _, _ in INCOME]
    bp = ax.boxplot(data, widths=0.55, showfliers=False, patch_artist=True,
                    medianprops=dict(color=INK, lw=1.1), whiskerprops=dict(color=MUTED, lw=0.6), capprops=dict(lw=0),
                    boxprops=dict(edgecolor=MUTED, lw=0.6))
    for b, (_, _, col) in zip(bp['boxes'], INCOME):
        b.set_facecolor(col)
        b.set_alpha(0.55)
    ax.axhline(0.2, color=INK, ls='--', lw=0.7)
    ax.set_xticks(range(1, 5))
    ax.set_xticklabels([lab.replace('-', '-\n') for _, lab, _ in INCOME])
    ax.tick_params(axis='x', length=0)
    ax.set_ylabel('Completeness score')
    ax.set_ylim(0, None)


def p_health_facilities(ax, m):
    """Health facilities in OpenStreetMap per facility of the public list, in sub-Saharan Africa."""
    d = table('health_facilities.csv')
    if 'place' not in d:
        d = d.rename(columns={d.columns[0]: 'place'})
    d = d.merge(m.drop_duplicates('place')[['place', 'country']], on='place', how='left')
    d = d[d.osm_per_external > 0]
    ng = d.country.astype(str).str.contains('Nigeria')
    ax.scatter(d.osm_completeness[~ng], d.osm_per_external[~ng], s=6, color=BLUE, alpha=0.6, lw=0,
               label='Other countries')
    ax.scatter(d.osm_completeness[ng], d.osm_per_external[ng], s=6, color=RED, alpha=0.8, lw=0, label='Nigeria')
    ax.set_yscale('log')
    ax.yaxis.set_major_locator(FixedLocator([0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.axhline(1, color=INK, lw=0.6)
    ax.axvline(0.2, color=INK, ls='--', lw=0.7)
    ax.set_xlabel('Completeness score')
    ax.set_ylabel('OSM / listed facilities')
    ax.legend(loc='lower right', handletextpad=0.1, markerscale=1.5)


def p_robustness(ax):
    """Rank correlation of the main measures with their values under every other definition."""
    s = table('other_definitions.csv')
    s = s[(s['sample'] == 'main')
          & ~s.variant.str.startswith('boundary=uc')].rename(columns={'rho': 'rank_correlation_with_main'})
    rows = [('median_min', 'Median walk'), ('largest_cluster', r'$P_\infty(15)$'), ('t_target_min', '$t_{95}$')]
    rng = np.random.default_rng(1)
    for i, (k, lab) in enumerate(rows):
        v = s.rank_correlation_with_main[s.measure == k].dropna()
        y = len(rows) - i + rng.uniform(-0.18, 0.18, len(v))
        ax.scatter(v, y, s=7, color=BLUE, alpha=0.7, lw=0)
    keys = [k for k, _ in rows]
    s3 = s[s.measure.isin(keys)]
    low = s3.loc[s3.rank_correlation_with_main.idxmin()]
    if low.rank_correlation_with_main < 0.9:
        v = str(low.variant)
        name = f"without {v.split(':', 1)[1].replace('_', ' ')}s" if v.startswith('basket=drop:') else v
        ax.annotate(name, (low.rank_correlation_with_main, len(rows) - keys.index(low.measure)), xytext=(0, -10),
                    textcoords='offset points', fontsize=6.5, color=MUTED, ha='left')
    ax.set_yticks([len(rows) - i for i in range(len(rows))])
    ax.set_yticklabels([lab for _, lab in rows])
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    ax.set_xlim(min(0.8,
                    float(s.rank_correlation_with_main[s.measure.isin([k for k, _ in rows])].min()) - 0.01), 1.005)
    ax.set_ylim(0.4, len(rows) + 0.6)
    ax.set_xlabel('Rank correlation\nwith the main ranking')


# ---------------------------------------------------------------------------------------------------------------
# Figures 1 to 7
# ---------------------------------------------------------------------------------------------------------------
def fig1(examples=('Dallas', 'Paris'), **_):
    fig = plt.figure(figsize=(WIDTH, 6.2))
    gs = GridSpec(2, 2, figure=fig, wspace=0.18, hspace=0.22, left=0.06, right=0.98, bottom=0.07, top=0.96)
    a, b, c, d = (fig.add_subplot(gs[i, j]) for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)))
    draw(p_schematic_minuteness, a)
    head(a, 'a', x=0)
    span = common_span(examples)
    for ax, name, letter in ((b, examples[0], 'b'), (c, examples[1], 'c')):
        draw(p_map_gap, ax, name, span=span)
        head(ax, letter, name, x=0)
    draw(p_gap_distribution, d, examples)
    head(d, 'd', x=-30)
    save(fig, 'Fig1')


def fig2(examples=('Dallas', 'Paris'), **_):
    fig = plt.figure(figsize=(WIDTH, 7.6))
    gs = GridSpec(3, 1, figure=fig, height_ratios=[1.05, 2.35, 1.55], hspace=0.36, left=0.08, right=0.98,
                  bottom=0.06, top=0.97)
    top = gs[0].subgridspec(1, 3, wspace=0.08)
    toy = [fig.add_subplot(top[0, i]) for i in range(3)]
    draw(p_toy_percolation, toy)
    head(toy[0], 'a', x=0)
    mid = gs[1].subgridspec(1, 2, wspace=0.06)
    bot = gs[2].subgridspec(1, 2, wspace=0.25)
    span = common_span(examples)
    for i, (name, l1, l2) in enumerate(zip(examples, 'bc', 'de')):
        ax = fig.add_subplot(mid[0, i])
        draw(p_map_clusters, ax, name, legend=(i == 0), span=span)
        head(ax, l1, name, x=0)
        ax = fig.add_subplot(bot[0, i])
        draw(p_curves, ax, name, legend=(i == 1))
        head(ax, l2, name, x=-30)
    save(fig, 'Fig2')


def fig3(**_):
    m = cities()
    fig = plt.figure(figsize=(WIDTH, 5.6))
    gs = GridSpec(2, 2, figure=fig, wspace=0.42, hspace=0.45, left=0.15, right=0.98, bottom=0.13, top=0.95)
    a = fig.add_subplot(gs[0, 0])
    draw(p_regions, a, m)
    head(a, 'a', x=-75)
    b = fig.add_subplot(gs[0, 1])
    draw(p_curves_income, b, m)
    head(b, 'b', x=-30)
    sub = gs[1, 0].subgridspec(1, 2, wspace=0.08)
    c = [fig.add_subplot(sub[0, 0]), fig.add_subplot(sub[0, 1])]
    draw(p_forest, c)
    head(c[0], 'c', x=-40)
    d = fig.add_subplot(gs[1, 1])
    draw(p_countries, d, m)
    head(d, 'd', x=-30)
    save(fig, 'Fig3')


def fig4(pair=('Amsterdam', 'Rotterdam'), **_):
    fig = plt.figure(figsize=(WIDTH, 5.9))
    gs = GridSpec(2, 1, figure=fig, height_ratios=[1.0, 1.45], hspace=0.32, left=0.09, right=0.98, bottom=0.06,
                  top=0.96)
    top = gs[0].subgridspec(1, 2, wspace=0.35)
    a = fig.add_subplot(top[0, 0])
    draw(p_cutoffs, a)
    head(a, 'a', x=-30)
    b = fig.add_subplot(top[0, 1])
    draw(p_nulls, b)
    head(b, 'b', x=-30)
    bot = gs[1].subgridspec(1, 2, wspace=0.06)
    span = common_span(pair)
    for i, name in enumerate(pair):
        ax = fig.add_subplot(bot[0, i])
        draw(p_map_clusters, ax, name, legend=(i == 0), span=span)
        if i == 0:
            head(ax, 'c', name, x=0)
        else:
            ax.annotate(name, xy=(0, 1), xycoords='axes fraction', xytext=(0, 5), textcoords='offset points',
                        fontsize=8, ha='left', va='bottom')
    save(fig, 'Fig4')


def fig5(examples=('Dallas', 'Paris'), **_):
    fig = plt.figure(figsize=(WIDTH, 6.3))
    gs = GridSpec(2, 2, figure=fig, wspace=0.32, hspace=0.50, left=0.09, right=0.98, bottom=0.07, top=0.95)
    sub = gs[0, 0].subgridspec(1, 2, wspace=0.08)
    a = [fig.add_subplot(sub[0, 0]), fig.add_subplot(sub[0, 1])]
    draw(p_toy_strategies, a)
    head(a[0], 'a', x=0)
    b = fig.add_subplot(gs[0, 1])
    draw(p_strategy_curves, b, examples[0])
    head(b, 'b', examples[0], x=-30)
    c = fig.add_subplot(gs[1, 0])
    draw(p_strategy_ratios, c)
    head(c, 'c', x=-62)
    d = fig.add_subplot(gs[1, 1])
    draw(p_strategy_map, d, examples[0])
    head(d, 'd', f'{examples[0]}: connector', x=0)
    save(fig, 'Fig5')


def fig6(**_):
    m = cities()
    fig = plt.figure(figsize=(WIDTH, 5.4))
    gs = GridSpec(2, 2, figure=fig, wspace=0.42, hspace=0.42, left=0.08, right=0.98, bottom=0.08, top=0.95)
    a = fig.add_subplot(gs[0, 0])
    draw(p_E95, a, m)
    head(a, 'a', x=-30)
    sub = gs[0, 1].subgridspec(2, 1, hspace=0.95)
    b = [fig.add_subplot(sub[0, 0]), fig.add_subplot(sub[1, 0])]
    draw(p_targets, b, m)
    head(b[0], 'b', x=-30)
    c = fig.add_subplot(gs[1, 0])
    draw(p_effort_income, c, m)
    head(c, 'c', x=-30)
    d = fig.add_subplot(gs[1, 1])
    draw(p_distance_region, d, m)
    head(d, 'd', x=-75)
    save(fig, 'Fig6')


def fig7(**_):
    m = cities()
    fig = plt.figure(figsize=(WIDTH, 2.3))
    gs = GridSpec(1, 3, figure=fig, wspace=0.55, left=0.08, right=0.98, bottom=0.25, top=0.88)
    a = fig.add_subplot(gs[0, 0])
    draw(p_completeness, a, m)
    head(a, 'a', x=-30)
    b = fig.add_subplot(gs[0, 1])
    draw(p_health_facilities, b, m)
    head(b, 'b', x=-30)
    c = fig.add_subplot(gs[0, 2])
    draw(p_robustness, c)
    head(c, 'c', x=-45)
    save(fig, 'Fig7')


# ---------------------------------------------------------------------------------------------------------------
# Figure 8: density, supply, and the gap
# ---------------------------------------------------------------------------------------------------------------
def fit_coefs(model):
    """Coefficients of one fit of supply.py."""
    F = table('scaling_fit.csv')
    F = F[F.model == model]
    if 'income' in F:
        F = F[F.income.isna()]
    return F.set_index('term').coef


def density_table():
    """Cities with a density and at least one amenity of every need."""
    d = table('density_supply_per_city.csv')
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=['pop_density_km2', 'scarce_10k', 'lam_min_km2', 'E'])
    return d[(d.scarce_10k > 0) & (d.lam_min_km2 > 0)]


def p_density_map(ax):
    """Every city by its density and the supply of its scarcest need. The color is E, and the lines are the fit of E
    at 0, 0.5 and 1. The gray lines are the two medians."""
    d = density_table()
    e = fit_coefs('E ~ ln density + ln supply of the scarcest need')
    order = np.argsort(np.abs(d.E.to_numpy()))
    x, y, E = d.pop_density_km2.to_numpy()[order], d.scarce_10k.to_numpy()[order], d.E.to_numpy()[order]
    sc = ax.scatter(x, y, c=np.clip(E, -1.5, 1.5), cmap='RdBu_r', norm=TwoSlopeNorm(0, -1.5, 1.5), s=3.5, lw=0,
                    rasterized=True)
    ax.set_xscale('log')
    ax.set_yscale('log')
    xs = np.exp(np.linspace(np.log(x.min() / 1.1), np.log(x.max() * 1.1), 50))
    ylo, yhi = y.min() / 1.4, y.max() * 1.4
    for E0, ls in ((0.0, '-'), (0.5, '--'), (1.0, ':')):
        ys = np.exp((E0 - e['intercept'] - e['ln_density'] * np.log(xs)) / e['ln_scarce'])
        ax.plot(xs, ys, color=INK, lw=0.8, ls=ls)
        k = np.flatnonzero((ys > ylo) & (ys < yhi))
        if k.size:
            j = k[-1]
            ax.text(xs[j] * 1.05, ys[j], f'$E={E0:g}$', fontsize=6.5, color=INK, va='center')
    mx, my = np.median(x), np.median(y)
    ax.axvline(mx, color=GRAY, lw=0.5, zorder=0)
    ax.axhline(my, color=GRAY, lw=0.5, zorder=0)
    ax.set_xlim(xs[0], xs[-1] * 3.4)
    ax.set_ylim(ylo, yhi)
    ax.set_xlabel('Residents per km$^2$')
    ax.set_ylabel('Scarcest need per 10,000 residents')
    cax = ax.inset_axes([1.05, 0.12, 0.04, 0.76])
    cb = plt.colorbar(sc, cax=cax)
    cb.set_ticks([-1, 0, 1])
    cb.ax.tick_params(labelsize=6, length=1.5, width=0.4, pad=1)
    cb.outline.set_linewidth(0.4)
    cb.set_label('Median gap $E$', fontsize=7, labelpad=2)


def p_density_fit(ax):
    """E against the number of amenities of the scarcest need per km2, with the fit and a slope of -1/2."""
    d = density_table()
    e = fit_coefs('E ~ ln amenity density of the scarcest need')
    x, E = d.lam_min_km2.to_numpy(), d.E.to_numpy()
    ax.scatter(x, E, s=3, lw=0, color=MUTED, alpha=0.45, rasterized=True)
    xs = np.exp(np.linspace(np.log(x.min()), np.log(x.max()), 50))
    x0 = np.median(x)
    y0 = e['intercept'] + e['ln_lam_min'] * np.log(x0)
    ax.plot(xs, e['intercept'] + e['ln_lam_min'] * np.log(xs), color=RED, lw=1.2,
            label=f"fit, slope ${e['ln_lam_min']:.2f}$")
    ax.plot(xs, y0 - 0.5 * (np.log(xs) - np.log(x0)), color=BLUE, lw=1.0, ls='--',
            label='slope $-1/2$')
    ax.axhline(0, color=GRAY, lw=0.6, ls=':', zorder=0)
    ax.set_xscale('log')
    ax.set_xlabel('Scarcest need per km$^2$')
    ax.set_ylabel('Median gap $E$')
    ax.legend(loc='upper right')


def p_supply_transition(ax):
    """Largest area against the number of amenities of the scarcest need per km2, in the data, in the relocation null
    and in the simulated city."""
    d = table('supply_per_city.csv')
    d = d[d.lam > 0]
    ax.scatter(d.lam, d.largest_cluster, s=3, lw=0, color=GRAY, alpha=0.55, rasterized=True)
    edges = [0, .03, .06, .12, .25, .35, .5, .7, 1, 1.4, 2, np.inf]
    g = d.groupby(pd.cut(d.lam, edges), observed=True)
    if 'P15_relocated' in d:
        ax.plot(g.lam.median(), g.P15_relocated.median(), color=RED, lw=0.9, marker='D', ms=3, mfc='white', mew=0.9,
                label='relocation null')
    f = os.path.join(TABLES, 'simulated_city.csv')
    if os.path.exists(f):
        t = pd.read_csv(f)
        t = t[(t.area_km2 == 100) & (t.needs == 7)].groupby('per_km2').P15.median()
        ax.plot(t.index, t.to_numpy(), color=BLUE, lw=1.0, ls='--', label='simulated city')
    ax.plot(g.lam.median(), g.largest_cluster.median(), color=INK, lw=1.2, marker='o', ms=3.2, label='data (median)')
    ax.axhline(0.5, color=INK, lw=0.6, ls=':', zorder=0)
    ax.set_xscale('log')
    ax.set_xlim(d.lam.min() / 1.2, d.lam.max() * 1.2)
    ax.set_ylim(0, 1)
    ax.set_xlabel('Scarcest need per km$^2$')
    ax.set_ylabel(r'Largest area $P_\infty(15)$')
    h, lab = ax.get_legend_handles_labels()                    # the data first in the legend
    k = [i for x in ('data (median)', 'relocation null', 'simulated city') for i, v in enumerate(lab) if v == x]
    ax.legend([h[i] for i in k], [lab[i] for i in k], loc='upper left', bbox_to_anchor=(-0.02, 1.02))


def fig8(**_):
    fig = plt.figure(figsize=(WIDTH, 2.35))
    y0, hgt = 0.18, 0.72
    a = fig.add_axes([0.07, y0, 0.225, hgt])
    draw(p_density_map, a)
    head(a, 'a', x=-34)
    b = fig.add_axes([0.475, y0, 0.205, hgt])
    draw(p_density_fit, b)
    head(b, 'b', x=-30)
    c = fig.add_axes([0.775, y0, 0.205, hgt])
    draw(p_supply_transition, c)
    head(c, 'c', x=-30)
    save(fig, 'Fig8')


# ---------------------------------------------------------------------------------------------------------------
# Figure 9: islands
# ---------------------------------------------------------------------------------------------------------------
def mean_band(q, cols, n=1000, seed=1):
    """Mean over cities with a 95% interval from a bootstrap over countries."""
    Y = q[cols].to_numpy(float)
    g = [np.flatnonzero(q.country.to_numpy() == c) for c in q.country.unique()]
    rng = np.random.default_rng(seed)
    B = np.array(
        [np.nanmean(Y[np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))])], 0) for _ in range(n)])
    return np.nanmean(Y, 0), np.percentile(B, 2.5, 0), np.percentile(B, 97.5, 0)


def p_islands_curves(ax, model, simulated=False):
    """Share of the covered residents on islands when every city is read at the same coverage."""
    d = table('islands_per_city.csv')
    C = np.arange(1, 10) / 10
    cols = [f'F_{round(100 * c)}' for c in C]
    d = d[d.model == model].dropna(subset=cols)
    for g, lab, col in INCOME:
        q = d[d.income == g]
        if len(q) >= 10:
            y, lo, hi = mean_band(q, cols)
            ax.fill_between(C, lo, hi, color=col, alpha=0.18, lw=0)
            ax.plot(C, y, color=col, label=lab, marker='o', ms=2.2)
    if simulated:
        t = table('simulated_city.csv')
        t = t[(t.area_km2 == 100) & (t.needs == 7) & t.per_km2.isin([0.1, 0.3, 1.0])]
        x = np.arange(1, 20) * 0.05
        for k, z in t.groupby('per_km2'):
            y = z[[f'F_{5 * i}' for i in range(1, 20)]].mean().to_numpy()
            ax.plot(x, y, color='#8C8C8C', lw=0.9, ls='--', zorder=1)
            ax.annotate(f'{round(k * 100)}', (x[2], y[2]), xytext=(0, 1), textcoords='offset points', fontsize=6.5,
                        color=MUTED, ha='center', va='bottom')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel('Coverage $C$')
    ax.set_ylabel('Covered residents on islands')


def p_islands_hdi(ax):
    """Correlation with HDI of the coverage and of the island share, in the data and in the two null models."""
    h = table('islands_and_development.csv')
    h = h[h.indicator == 'HDI']
    rows = [('coverage C(15)', 'nothing', 'Coverage'),
            ('coverage C(15)', 'the three controls', 'Coverage,\ncontrols'),
            ('island share', 'coverage', 'Island share,\nsame coverage'),
            ('island share', 'coverage and the three controls', 'Island share,\nsame coverage,\ncontrols')]
    looks = [('real', 'Data', dict(marker='o', color=INK, mfc=INK)),
             ('labels', 'Label null', dict(marker='s', color='#8C8C8C', mfc='#8C8C8C')),
             ('relocate', 'Relocation null', dict(marker='D', color=RED, mfc='white'))]
    for i, (ms, fx, _) in enumerate(rows):
        for j, (k, lab, st) in enumerate(looks):
            r = h[(h.measure == ms) & (h.fixed == fx) & (h.model == k)].iloc[0]
            y = len(rows) - i + 0.22 * (1 - j)
            ax.plot([r.lo, r.hi], [y, y], color=st['color'], lw=0.9, solid_capstyle='butt')
            ax.plot(r.rho, y, marker=st['marker'], ms=3.6, mfc=st['mfc'], mec=st['color'], mew=0.9, ls='',
                    label=lab if i == 0 else None)
    ax.axvline(0, color=INK, lw=0.6, ls=':')
    ax.axhline(2.5, color=LIGHT, lw=0.8, zorder=0)
    ax.set_yticks([len(rows) - i for i in range(len(rows))])
    ax.set_yticklabels([r[2] for r in rows])
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    ax.set_ylim(0.5, len(rows) + 0.5)
    ax.set_xlim(-0.1, 0.8)
    ax.set_xlabel('Rank correlation with HDI')


def fig9(**_):
    fig = plt.figure(figsize=(WIDTH, 2.65))
    gs = GridSpec(1, 3, figure=fig, wspace=0.0, left=0.07, right=0.99, bottom=0.27, top=0.92)
    a, b, c = (fig.add_subplot(gs[0, k]) for k in range(3))
    for ax, x0, w in ((a, 0.07, 0.235), (b, 0.385, 0.235), (c, 0.785, 0.205)):   # room for the row names of (c)
        q = ax.get_position()
        ax.set_position([x0, q.y0, w, q.height])
    draw(p_islands_curves, a, 'real')
    head(a, 'a', 'Data', x=-30)
    draw(p_islands_curves, b, 'relocate', simulated=True)
    head(b, 'b', 'Relocation null', x=-30)
    draw(p_islands_hdi, c)
    head(c, 'c', x=-66)
    h, lab = a.get_legend_handles_labels()
    if h:
        h, lab = h + [Line2D([], [], color='#8C8C8C', lw=0.9, ls='--')], lab + ['Simulated city']
        fig.legend(h, lab, loc='lower center', ncol=len(h), bbox_to_anchor=(0.345, 0.0), columnspacing=1.1)
    h, lab = c.get_legend_handles_labels()
    if h:
        fig.legend(h, lab, loc='lower center', ncol=3, bbox_to_anchor=(0.84, 0.0), columnspacing=0.8,
                   handletextpad=0.1)
    save(fig, 'Fig9')


# ---------------------------------------------------------------------------------------------------------------
# Figure 10: shape of the transition
# ---------------------------------------------------------------------------------------------------------------
def transition_data(m):
    """For every city of the main sample: the largest area on a grid of tau/tau_c and on a grid of the coverage, and
    the width in coverage of the range around the peak where chi stays above half of its maximum."""
    if 'transition' in _CACHE:
        return _CACHE['transition']
    main = m[m.main.astype(bool)].drop_duplicates('place')
    grid, Cg = np.linspace(0, 3, 121), np.linspace(0, 1, 101)
    inc, Yt, Yc, width, N = [], [], [], [], []
    for _, r in main.iterrows():
        f = os.path.join(R, 'curves', f'{r.place}.csv')
        if not os.path.exists(f):
            continue
        c = pd.read_csv(f)
        if not {'tau_min', 'P_inf', 'coverage', 'chi'} <= set(c.columns):
            continue
        tau, P, C, chi = (c[k].to_numpy(float) for k in ('tau_min', 'P_inf', 'coverage', 'chi'))
        if not len(tau) or chi.max() <= 0:
            continue
        i = int(np.argmax(chi))
        if tau[i] <= 0:
            continue
        lo = hi = i
        while lo > 0 and chi[lo - 1] >= chi[i] / 2:
            lo -= 1
        while hi < len(chi) - 1 and chi[hi + 1] >= chi[i] / 2:
            hi += 1
        inc.append(r.income)
        Yt.append(np.interp(grid * tau[i], tau, P, right=P[-1]))
        Yc.append(np.interp(Cg, C, P))
        width.append(C[hi] - C[lo])
        N.append(float(r.nodes_active))
    if not inc:
        raise FileNotFoundError(os.path.join(R, 'curves', '<place>.csv'))
    out = dict(inc=np.array(inc), Yt=np.array(Yt), Yc=np.array(Yc), grid=grid, Cg=Cg, width=np.array(width),
               N=np.array(N))
    _CACHE['transition'] = out
    return out


def income_bands(ax, x, Y, inc):
    """Median and quartiles of the curves of every income group."""
    for g, lab, col in INCOME:
        k = inc == g
        if k.sum() >= 5:
            ax.fill_between(x, np.percentile(Y[k], 25, 0), np.percentile(Y[k], 75, 0), color=col, alpha=0.15, lw=0)
            ax.plot(x, np.median(Y[k], 0), color=col, label=lab)


def p_transition_tc(ax, m):
    """Largest area against the walking time divided by the critical time."""
    t = transition_data(m)
    income_bands(ax, t['grid'], t['Yt'], t['inc'])
    ax.axvline(1, color=INK, lw=0.7, ls=':')
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 1)
    ax.set_xlabel(r'$\tau/\tau_c$')
    ax.set_ylabel(r'Largest area $P_\infty$')


def p_transition_coverage(ax, m):
    """Largest area against the coverage."""
    t = transition_data(m)
    ax.plot([0, 1], [0, 1], color=GRAY, lw=0.7, ls='--', zorder=0)
    income_bands(ax, t['Cg'], t['Yc'], t['inc'])
    ax.text(0.40, 0.47, r'$P_\infty=C$', rotation=40, fontsize=6.5, color=MUTED, ha='center')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel('Coverage $C$')
    ax.set_ylabel(r'Largest area $P_\infty$')


def p_transition_width(ax, m):
    """Width of the transition against the number of intersections. Random percolation would give a slope of -3/8."""
    t = transition_data(m)
    ok = (t['width'] > 0) & (t['N'] > 0)
    x, y = t['N'][ok], t['width'][ok]
    ax.scatter(x, y, s=2.5, lw=0, color=GRAY, alpha=0.6, rasterized=True)
    lx = np.log(x)
    edges = np.quantile(lx, np.linspace(0, 1, 9))
    idx = np.clip(np.digitize(lx, edges[1:-1]), 0, 7)
    bx = [np.exp(np.median(lx[idx == b])) for b in range(8) if (idx == b).any()]
    by = [np.median(y[idx == b]) for b in range(8) if (idx == b).any()]
    ax.plot(bx, by, color=INK, marker='o', ms=3, lw=1.0, label='median per size bin')
    xs = np.exp(np.linspace(lx.min(), lx.max(), 20))
    x0, y0 = np.exp(np.median(lx)), np.median(y)
    ax.plot(xs, y0 * (xs / x0) ** (-3 / 8), color=RED, lw=0.9, ls='--', label='$N^{-3/8}$ (random percolation)')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_ylim(np.percentile(y, 0.5) / 1.5, np.percentile(y, 99.5) * 2)
    ax.set_xlabel('Intersections in the urban center $N$')
    ax.set_ylabel(r'Width of the $\chi$ peak (in $C$)')


def fig10(**_):
    m = cities()
    fig = plt.figure(figsize=(WIDTH, 2.75))
    gs = GridSpec(1, 3, figure=fig, wspace=0.5, left=0.07, right=0.99, bottom=0.30, top=0.92)
    axs = []
    for k, (fn, lab) in enumerate(((p_transition_tc, 'a'), (p_transition_coverage, 'b'), (p_transition_width, 'c'))):
        ax = fig.add_subplot(gs[0, k])
        draw(fn, ax, m)
        head(ax, lab, x=-30)
        axs.append(ax)
    # the legends are below the panels, where they do not cover the data
    h, lab = axs[0].get_legend_handles_labels()
    if h:
        fig.legend(h, lab, loc='lower center', ncol=len(h), bbox_to_anchor=((axs[0].get_position().x0 +
                   axs[1].get_position().x1) / 2, 0.0), title='Income group', title_fontsize=7)
    h, lab = axs[2].get_legend_handles_labels()
    if h:
        fig.legend(h, lab, loc='lower center', ncol=1, bbox_to_anchor=((axs[2].get_position().x0 +
                   axs[2].get_position().x1) / 2, 0.0))
    save(fig, 'Fig10')


# ---------------------------------------------------------------------------------------------------------------
# All figures
# ---------------------------------------------------------------------------------------------------------------
FIGURES = {1: fig1, 2: fig2, 3: fig3, 4: fig4, 5: fig5, 6: fig6, 7: fig7, 8: fig8, 9: fig9, 10: fig10}


def make_all(only=None, examples=('Dallas', 'Paris'), pair=('Amsterdam', 'Rotterdam'), ghsl_csv=None):
    """Draws the figures. only: list of figure numbers (default: all)."""
    setup_style()
    _EMPTY.clear()
    if ghsl_csv:
        cities(ghsl_csv)
    for k in sorted(only or FIGURES):
        print(f'Figure {k}', flush=True)
        FIGURES[k](examples=tuple(examples), pair=tuple(pair))
    if _EMPTY:
        print('\nPanels that stayed empty:')
        for x in dict.fromkeys(_EMPTY):
            print('  -', x)
    print(f'\nThe figures are in {FIG_DIR}/')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--only', nargs='*', type=int, help='numbers of the figures, for example --only 3 6')
    ap.add_argument('--cities', nargs=2, default=['Dallas', 'Paris'], help='the two example cities')
    ap.add_argument('--pair', nargs=2, default=['Amsterdam', 'Rotterdam'], help='two cities with the same coverage')
    ap.add_argument('--ghsl-csv', default=None, help='a saved copy of ghsl_table(), if the GHSL files are not here')
    a = ap.parse_args()
    make_all(a.only, a.cities, a.pair, a.ghsl_csv)


if __name__ == '__main__':
    main()
