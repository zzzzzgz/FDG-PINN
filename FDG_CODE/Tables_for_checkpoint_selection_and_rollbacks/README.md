##### Adam checkpoint selection and L-BFGS rollbacks

Each benchmark has five runs per method (seeds 1111, 2222, 3333, 4444, and 5555). The three Adam columns count which checkpoint initialized L-BFGS. They sum to five per benchmark. Rollbacks count runs in which the selected Adam checkpoint was restored because L-BFGS increased the evaluation error. They are not additional runs.

All rollback counts come from the original training logs. For the four adaptive-weight methods, the selected steps were inferred by matching reported final weights to checkpoint weights, which were frozen during L-BFGS. For fixed-weight PINN, step counts come from 30 reruns because the original logs did not identify the selected steps. All 30 rollback decisions matched the original runs, although nine final global relative L2 errors differed.

