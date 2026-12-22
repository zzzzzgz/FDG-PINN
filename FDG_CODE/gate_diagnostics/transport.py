import csv
import sys
from pathlib import Path
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
sys.path.append(str(here.parents[2] / 'FDG_CODE'))
import FDG_runner as r

r.seed = 1111
r.ROOT_DIR = str(here)
r.SAVE_ARTIFACTS = r.SAVE_PREDICTION_DATA = r.WRITE_LOG_XLSX = False
evaluate = r.evaluate_error_metrics


def capture(eq, model):
    # Retain a reference, not a copy: checkpoint restoration updates this model.
    capture.pair = eq, model
    return evaluate(eq, model)


r.evaluate_error_metrics = capture
case = sys.argv[1] if len(sys.argv)>1 else 'fdg_transport1d_eq'
stem = 'transport' if case == 'fdg_transport1d_eq' else case
metrics = r.run_combo(case, 'fourier_double_gate', 'aw')
eq, model = capture.pair
model.eval()
torch.save(model.state_dict(), here / f'{stem}_1111.pt')
inputs = []
hook = model.trunk.register_forward_pre_hook(lambda module, args: inputs.append(args[0]))
with torch.no_grad():
    check = evaluate(eq, model)
    hook.remove()
    assert abs(check['global_l2'] - metrics['global_l2']) < 1e-12
    x = torch.cat(inputs)
    net = model.trunk
    u, v = net.U_net(x), net.V_net(x)
    z = net.act(net.in_layer(x))
    rows = []
    for i, (layer, first, second) in enumerate(zip(net.layers, net.Z_layers, net.G_layers), 1):
        b, g = first(z).sigmoid(), second(z).sigmoid()
        a = (1-g)*net.act(layer(z))
        ref = g*((1-b)*u+b*v)
        z = a + ref
        ratio = (a.norm()/(a.norm()+ref.norm())).item()
        rows.append(dict(layer=i, points=len(x), channels=g.shape[1], mean=g.mean().item(),
                         sd=g.std(unbiased=False).item(), above_09=(g>0.9).double().mean().item(),
                         below_01=(g<0.1).double().mean().item(), candidate=ratio,
                         reference=1-ratio, global_l2=check['global_l2']))
    torch.testing.assert_close(net.out_layer(z), net(x))
    with (here/f'{stem}_1111.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
