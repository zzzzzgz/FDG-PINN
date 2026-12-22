"""Run paired FDG-PINN loss-weighting experiments, one equation at a time."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PAUSE_FILE = HERE / "pause_after_current.flag"
CASES = (
    "fdg_transport1d_eq", "fdg_burgers_mixed1d_eq",
    "fdg_helmholtz2d_k10_eq", "fdg_helmholtz2d_k20_eq",
    "fdg_helmholtz2d_mixedfreq_eq", "fdg_reaction_diffusion_mixed1d_eq",
    "fdg_burgers_front1d_focused_eq",
)
SEEDS = (1111, 2222, 3333, 4444, 5555)
METHODS = ("aw", "gradnorm", "famo")
METRICS = ("global_l2", "time_avg_l2", "train_l2", "training_time",
           "final_pde_loss", "final_ic_loss", "final_bc_loss")


def train(case, seed, method, output, smoke):
    code = HERE.parent
    sys.path.extend([str(code), str(code.parents[1] / "FDG_CODE")])
    import paper_runner as runner
    runner.ROOT_DIR = str(output.parent)
    runner.SAVE_ARTIFACTS = runner.SAVE_PREDICTION_DATA = runner.WRITE_LOG_XLSX = False
    runner.seed = seed
    if smoke:
        runner.steps_adam, runner.steps_lbfgs = 3, 2
        runner.N_f = runner.N_ic = runner.N_bc = 64
    metrics = runner.run_combo(case, "fourier_double_gate", method)
    row = {"equation": case, "seed": seed, "method": method,
           "adam_budget": runner.steps_adam, "lbfgs_budget": runner.steps_lbfgs,
           **{key: float(metrics[key]) for key in METRICS},
           "lbfgs_closure_calls": metrics["lbfgs_closure_calls"],
           "lbfgs_error": metrics["lbfgs_error"],
           "final_weights": metrics["final_weights"]}
    if not all(math.isfinite(row[key]) for key in METRICS):
        raise RuntimeError(f"Nonfinite result: {row}")
    output.write_text(json.dumps(row, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def summarize(directory):
    rows = [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(directory.glob("seed*/*.json"))]
    write_csv(directory / "per_seed.csv", rows)
    summary = []
    aw_by_seed = {r["seed"]: r for r in rows if r["method"] == "aw" and not r["lbfgs_error"]}
    for method in METHODS:
        group = [r for r in rows if r["method"] == method and not r["lbfgs_error"]]
        if not group:
            continue
        pair = [r for r in group if r["seed"] in aw_by_seed]
        item = {"method": method, "n": len(group), "n_paired_with_aw": len(pair),
                "global_l2_wins_vs_aw": sum(r["global_l2"] < aw_by_seed[r["seed"]]["global_l2"] for r in pair)}
        for key in METRICS:
            values = [r[key] for r in group]
            item[f"{key}_mean"] = statistics.mean(values)
            item[f"{key}_std"] = statistics.stdev(values) if len(values) > 1 else ""
        summary.append(item)
    write_csv(directory / "mean_std.csv", summary)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--equation", action="append", choices=CASES)
    p.add_argument("--seed", action="append", type=int, choices=SEEDS)
    p.add_argument("--method", action="append", choices=METHODS)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--child-output", type=Path, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.child_output:
        if not a.smoke and PAUSE_FILE.exists():
            sys.exit("Queue paused after the previous run; no training started.")
        train(a.equation[0], a.seed[0], a.method[0], a.child_output, a.smoke)
        return
    root = HERE / ("smoke" if a.smoke else "results")
    for case in a.equation or CASES:
        directory = root / case
        for seed in (a.seed or SEEDS):
            run = directory / f"seed{seed}"
            run.mkdir(parents=True, exist_ok=True)
            for method in a.method or METHODS:
                output = run / f"{method}.json"
                if output.exists():
                    continue
                if not a.smoke and PAUSE_FILE.exists():
                    print("Queue paused; completed results retained.", flush=True)
                    return
                print(f"Starting {case} seed={seed} {method}", flush=True)
                cmd = [sys.executable, "-u", __file__, "--equation", case, "--seed", str(seed),
                       "--method", method, "--child-output", str(output)]
                with output.with_suffix(".log").open("w", encoding="utf-8") as log:
                    subprocess.run(cmd + (["--smoke"] if a.smoke else []),
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
                summarize(directory)
                print(f"Finished {case} seed={seed} {method}", flush=True)
        summarize(directory)


if __name__ == "__main__":
    main()
