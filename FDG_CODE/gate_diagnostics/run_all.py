import csv
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
source = here.parent/'loss_weighting_ablation/paper_comparison/global_l2_by_seed.csv'
with source.open() as f:
    paper = {r['equation']: float(r['AW_paper']) for r in csv.DictReader(f) if r['seed']=='1111'}
cases = ['fdg_transport1d_eq','fdg_burgers_mixed1d_eq','fdg_helmholtz2d_k10_eq',
         'fdg_helmholtz2d_k20_eq','fdg_helmholtz2d_mixedfreq_eq',
         'fdg_reaction_diffusion_mixed1d_eq','fdg_burgers_front1d_focused_eq']
assert set(cases)==set(paper)
rows = []
for case in cases:
    stem = 'transport' if case == cases[0] else case
    result = here/f'{stem}_1111.csv'
    if not result.exists():
        print('Starting',case,flush=True)
        with result.with_suffix('.log').open('w') as log:
            status = subprocess.run([sys.executable,'-u',str(here/'transport.py'),case],
                                    stdout=log,stderr=subprocess.STDOUT)
        if status.returncode:
            print('Failed',case,flush=True)
            continue
    with result.open() as f:
        data = list(csv.DictReader(f))
    assert len(data)==3 and result.with_suffix('.pt').exists()
    for row in data:
        rows.append(dict(equation=case,seed=1111,original_l2=paper[case],
                         delta_l2=float(row['global_l2'])-paper[case],**row))
    with (here/'summary_1111.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print('Completed',case,rows[-1]['global_l2'],flush=True)
print('Total completed:',len(rows)//3)
