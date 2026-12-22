import csv
import json
import statistics
import subprocess
import sys
from run import HERE, CASES, SETS

OUT = HERE / 'five_seeds'
ALL = CASES + ('fdg_reaction_diffusion_mixed1d_eq', 'fdg_helmholtz2d_k10_eq',
               'fdg_helmholtz2d_k20_eq', 'fdg_burgers_mixed1d_eq')
SEEDS = (1111, 2222, 3333, 4444, 5555)

def write(name, rows):
    with (OUT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def scan():
    with (HERE.parent/'loss_weighting_ablation/paper_comparison/global_l2_by_seed.csv').open() as f:
        paper = {(r['equation'],int(r['seed'])):float(r['AW_paper']) for r in csv.DictReader(f)}
    rows, summary, pending = [], [], []
    for case in ALL:
        for group, freqs in SETS.items():
            vals = []
            for seed in SEEDS:
                if group == 'B':
                    val, source = paper[case,seed], 'paper'
                else:
                    root = HERE if case in CASES and seed == 1111 else OUT/str(seed)
                    path = root/case/(group+'.json')
                    if not path.exists():
                        pending.append((case,group,str(seed)))
                        continue
                    r = json.loads(path.read_text())
                    assert (r['equation'],r['group'],r['seed'],tuple(r['frequencies'])) == (case,group,seed,freqs)
                    val, source = r['global_l2'], str(path.relative_to(HERE))
                vals.append(val)
                rows.append(dict(equation=case,group=group,seed=seed,global_l2=val,source=source))
            if len(vals)==5:
                summary.append(dict(equation=case,group=group,frequencies=freqs,
                                    mean=statistics.mean(vals),sd=statistics.stdev(vals)))
    write('per_seed.csv', rows)
    write('summary.csv', summary)
    print(len(rows), 'of', len(ALL)*len(SETS)*len(SEEDS), 'results available;',len(pending),'pending',flush=True)
    return pending

if __name__ == '__main__':
    if sys.argv[1:] in ([], ['--check']):
        OUT.mkdir(exist_ok=True)
        for case,group,seed in scan():
            if (HERE/'pause.flag').exists() or '--check' in sys.argv:
                break
            folder = OUT/seed/case
            folder.mkdir(parents=True,exist_ok=True)
            print('Starting',case,group,seed,flush=True)
            with (folder/(group+'.log')).open('w') as log:
                result = subprocess.run([sys.executable,'-u',str(HERE/'train_one.py'),case,group,seed],
                                        stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                print('Failed',case,group,seed,flush=True)
            scan()
