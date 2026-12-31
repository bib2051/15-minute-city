"""
run_all.py - runs the analysis scripts in the right order.

    python analysis/run_all.py --workers 10             # everything, about 6 hours on our server
    python analysis/run_all.py --quick                  # without the long parts
    python analysis/run_all.py --only islands supply    # some scripts, with their long parts
    python analysis/run_all.py --list                   # shows the steps and runs nothing

Start it in the folder that holds Processed/ and Results/. Finished cities are kept, so after a stop the same command
goes on where it was. If a step fails, the others still run. What a step prints is in Results/analysis/logs/.
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join('Results', 'analysis', 'logs')

# (script, long part). None is the quick part of a script, which also writes its summary. The order matters: a script
# comes after the scripts whose tables it reads.
STEPS = [
    ('sample', None),                            # writes the city table that all others read
    ('null_models', None),
    ('islands', 'null-models'),
    ('islands', 'centers'),
    ('islands', None),
    ('simulated_city', 'simulate'),
    ('simulated_city', None),
    ('supply', None),                            # reads the tables of null_models and islands
    ('placement', None),
    ('transition', 'random-order'),
    ('transition', None),                        # reads a table of placement
    ('distance', 'links'),
    ('distance', None),
    ('development', None),
    ('proximity_time', 'all'),
    ('proximity_time', None),
    ('commuting', None),                         # downloads a small table
    ('robustness', 'street-interiors'),
    ('robustness', 'larger-buffer'),
    ('robustness', None),
    ('resident_assignment', None),               # only with --pop
    ('overture', 'cities'),                      # reads the places of Overture Maps from the internet
    ('overture', None),
    ('placement_tests', 'exact'),
    ('placement_tests', 'bridges'),              # reads a table of distance
    ('placement_tests', 'update-check'),
    ('placement_tests', 'prices'),               # the last two take about two hours each
    ('placement_tests', 'missing-amenities'),
    ('placement_tests', None),
    ('paper_numbers', None),
    ('paper_figures', None),
]


def command(script, part, a):
    """Command line of one step."""
    cmd = [sys.executable, '-u', os.path.join(HERE, script + '.py')]
    if script == 'resident_assignment':
        return cmd + ['--pop', a.pop]
    if script == 'sample':
        return cmd + ['--workers', str(a.workers)] + (['--health-list', a.health_list] if a.health_list else [])
    if part:
        cmd += [part, '--workers', str(a.workers)]
    return cmd + (['--ghsl-csv', a.ghsl_csv] if a.ghsl_csv else [])


def run(name, cmd):
    """Runs one step with its own log file. True if it ended without an error."""
    log = os.path.join(LOGS, name + '.txt')
    print(f'{time.strftime("%H:%M")}  {name} ... ', end='', flush=True)
    t0 = time.time()
    with open(log, 'w') as f:
        code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    print(f'{"done" if code == 0 else "FAILED"} ({(time.time() - t0) / 60:.1f} min)', flush=True)
    if code:
        with open(log, errors='replace') as f:
            print('    ' + '    '.join(f.readlines()[-8:]) + f'    (all of it is in {log})', flush=True)
    return code == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--workers', type=int, default=4, help='number of cities that are computed at the same time')
    ap.add_argument('--quick', action='store_true', help='leave out the long parts')
    ap.add_argument('--only', nargs='+', choices=sorted({s for s, _ in STEPS}), help='only these scripts')
    ap.add_argument('--list', action='store_true', help='show the steps and run nothing')
    ap.add_argument('--pop', help='GHS-POP raster, for resident_assignment')
    ap.add_argument('--health-list', help='table of public health facilities, for sample')
    ap.add_argument('--ghsl-csv', help='a saved copy of the GHSL table, if the two GHSL files are not here')
    a = ap.parse_args()
    steps = [(s, p) for s, p in STEPS if (not a.only or s in a.only) and not (a.quick and p)]
    if not a.pop:
        steps = [x for x in steps if x[0] != 'resident_assignment']
    if a.list:
        print('\n'.join(f'{s}.py {p or ""}' for s, p in steps))
        return
    for d in ('Processed', 'Results'):
        if not os.path.isdir(d):
            sys.exit(
                f'There is no folder {d}/ here. Run the pipeline first, and start this script in the same folder.')
    os.makedirs(LOGS, exist_ok=True)
    t0 = time.time()
    failed = [f'{s} {p or ""}'.strip() for s, p in steps if not run(s + (f'_{p}' if p else ''), command(s, p, a))]
    print(f'Finished after {(time.time() - t0) / 3600:.1f} hours. ' +
          ('Failed: ' + ', '.join(failed) if failed else 'No step failed.'))
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
