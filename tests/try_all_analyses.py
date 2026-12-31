"""
try_all_analyses.py - runs every analysis script on the synthetic data set and checks the results for obvious errors.

    python tests/try_all_analyses.py try_folder      # makes the data set in this folder first, if it is not there

It takes about 15 minutes with two cores. Use it after a change of the code, or to see what the scripts write before
you download the real data.
"""
import os
import subprocess
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.join(HERE, os.pardir, 'analysis')
sys.path.insert(0, ANALYSIS)
WORKERS = str(max(2, min(8, os.cpu_count() or 2)))


def run(*args):
    """Runs a script and stops if it fails."""
    print('$', ' '.join(args), flush=True)
    subprocess.run([sys.executable, *args], check=True)


def overture():
    """The Overture check with the local file of the synthetic data set."""
    import common
    import make_synthetic_data
    import overture as ov
    make_synthetic_data.write_overture()
    ov.overture(common.city_table(), workers=int(WORKERS),
                files=os.path.abspath(os.path.join('Overture', 'files.csv')), local=True)


def check():
    """The tables exist, and shares and walking times have possible values."""
    from common import city_table
    m = city_table()
    assert len(m) == 40 and m.main.sum() > 30
    assert (m.largest_cluster <= m.coverage + 1e-9).all() and m.coverage.between(0, 1 + 1e-9).all()
    assert (m.t_target_min.dropna() >= m.q_target_min[m.t_target_min.notna()] - 1e-9).all()
    out = os.path.join('Results', 'analysis')
    islands = pd.read_csv(os.path.join(out, 'islands_per_city.csv'))
    real = islands[islands.model == 'real'].merge(m[['place', 'coverage', 'largest_cluster']], on='place')
    assert (real.C15 - real.coverage).abs().max() < 1e-9 and (real.P15 - real.largest_cluster).abs().max() < 1e-9
    exact = pd.read_csv(os.path.join(out, 'update_check.csv'))
    assert exact.mismatches.sum() == 0
    for f in sorted(os.listdir(out)):
        if f.startswith('summary_'):
            with open(os.path.join(out, f), encoding='utf-8') as h:
                assert 'FAILED' not in h.read(), f
    figures = [f'Fig{i}.pdf' for i in range(1, 11)]
    assert set(figures) <= set(os.listdir(os.path.join('Results', 'paper_figures')))
    print('all checks passed')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    folder = os.path.abspath(sys.argv[1])
    if not os.path.isdir(os.path.join(folder, 'Results', 'Interventions')):
        run(os.path.join(HERE, 'make_synthetic_data.py'), folder)
    os.chdir(folder)
    # all scripts except those that need the population raster or the internet
    scripts = ['sample', 'null_models', 'islands', 'simulated_city', 'supply', 'placement', 'transition', 'distance',
               'development', 'proximity_time', 'commuting', 'robustness', 'placement_tests', 'paper_numbers']
    run(os.path.join(ANALYSIS, 'run_all.py'), '--workers', WORKERS, '--health-list', 'health_list.csv',
        '--only', *scripts)
    overture()
    run(os.path.join(ANALYSIS, 'paper_figures.py'), '--cities', 'City 13', 'City 30', '--pair', 'City 5', 'City 10')
    check()
