"""Run the 15 seed-1111 FDG-PINN frequency comparisons sequentially."""
import csv
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES = ('fdg_transport1d_eq', 'fdg_helmholtz2d_mixedfreq_eq',
         'fdg_burgers_front1d_focused_eq')
SETS = dict(A=(0.5,1,2,4), B=(1,2,4,8), C=(2,4,8,16),
            D=(1,3,5,7), E=(1,4,8,16))


def train(case, group, seed=1111, root=HERE):
    sys.path.extend([str(HERE.parent), str(HERE.parents[2] / 'FDG_CODE')])
    import FDG_runner as r
    r.seed = seed
    r.fourier_freqs = SETS[group]
    r.ROOT_DIR = str(root / case / group)
    r.SAVE_ARTIFACTS = r.SAVE_PREDICTION_DATA = r.WRITE_LOG_XLSX = False
    assert (r.steps_adam, r.steps_lbfgs) == (2000, 1000)
    m = r.run_combo(case, 'fourier_double_gate', 'aw')
    row = dict(equation=case, group=group, seed=r.seed, frequencies=r.fourier_freqs,
               global_l2=float(m['global_l2']), discrete_l2=float(m['time_avg_l2']),
               seconds=float(m['training_time']))
    (root / case / (group+'.json')).write_text(json.dumps(row, indent=2, allow_nan=False))


def queue():
    rows = []
    for case in CASES:
        for group in SETS:
            folder = HERE / case
            folder.mkdir(exist_ok=True)
            result = folder / (group+'.json')
            if not result.exists():
                if (HERE / 'pause.flag').exists():
                    return
                print('Starting', case, group, flush=True)
                with (folder / (group+'.log')).open('w') as log:
                    subprocess.run([sys.executable, '-u', __file__, case, group],
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
            rows.append(json.loads(result.read_text()))
            print(len(rows), rows[-1], flush=True)
            with (HERE / 'summary.csv').open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)


if __name__ == '__main__':
    if len(sys.argv) == 1:
        queue()
    else:
        train(*sys.argv[1:])
