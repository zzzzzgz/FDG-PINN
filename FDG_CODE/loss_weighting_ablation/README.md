# FDG-PINN loss-weighting comparison

The default experiment runs the six main PDE benchmarks and the front-focused
unforced Burgers benchmark. Each benchmark uses seeds 1111, 2222, 3333, 4444
and 5555. The
network, collocation and evaluation rules, precision, optimizer budgets and
checkpoint policy come from the paper runner. Only loss balancing changes.

- **AW**: the paper's original uncertainty-based weighting.
- **GradNorm**: alpha = 1.5; the shared scalar output layer's weight matrix is
  used for gradient norms. We update task weights with Adam (LR 0.001),
  enforce positivity and normalize their sum to the number of active terms.
- **FAMO**: zero loss lower bounds, epsilon 1e-8, logit LR 0.025 and logit
  weight decay 1e-5. The logit update compares losses immediately before and
  after the network step on the same full batch. The Adam model gradient
  uses the normalized effective coefficients softmax(logits)/(loss+epsilon).
- At the selected Adam checkpoint, GradNorm weights or FAMO effective
  coefficients are frozen for L-BFGS. This is a PINN optimizer-stage
  adaptation, not an application of the published adaptive update inside
  line-search closure calls.

Run `python run_comparison.py` for the serial study or add
`--equation fdg_transport1d_eq` for only the first benchmark.
`--smoke --seed 1111 --equation fdg_transport1d_eq` is a shortened GPU
check with its own separate output directory. Completed JSON files are reused.
The front-focused equation modules are resolved from the adjacent source
tree when not present in the packaged FDG_CODE directory.

Each equation gets `per_seed.csv` and `mean_std.csv`. Global relative L2
is the primary comparison; time-averaged discrete L2 and training L2 are
also recorded. Standard deviations use n-1. Failed L-BFGS runs retain their
raw logs and are flagged and excluded from the successful-run summary.
Wall-clock times describe the current environment, not the published runs.

References: [GradNorm](https://proceedings.mlr.press/v80/chen18a.html)
and [official FAMO implementation](https://github.com/Cranial-XIX/FAMO).
