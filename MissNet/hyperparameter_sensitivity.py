# ============================================================
# hyperparameter_sensitivity.py
# Runs the full hyperparameter sweeps for Figure 6 (Motes)
# ============================================================

import numpy as np
import random
import os
from main import MissNet

# Utility
def make_dir(path):
    if not os.path.isdir(path):
        os.makedirs(path)
        print(path, "created")
    else:
        print(path, "exists")


# Run a single MissNet configuration
def run_single_experiment(dataset_name, mml, mrte, mrtr,
                          L, alpha, beta,
                          n_cl=2,             
                          max_iter=50, tol=5,
                          random_init=False, run_id=0):

    # Directories identical to Experiment.py
    data_dir = f"./data/experiment/{dataset_name}/MML={mml}/MRTe={mrte}/MRTr={mrtr}"
    result_dir = (
        f"./result/{dataset_name}/MML={mml}/MRTe={mrte}/MRTr={mrtr}/test/"
        f"max_iter={max_iter}/tol={tol}/"
        f"n_components={L}/alpha={alpha}/beta={beta}/"
        f"n_cl={n_cl}/random_init={random_init}/{run_id}"
    )

    # Skip if already computed
    if os.path.isfile(f"{result_dir}/X_impute.txt"):
        print("Exists →", result_dir)
        return

    print("Running →", result_dir)

    # Load test matrix
    X = np.loadtxt(f"{data_dir}/X_test.txt")

    # Initialize model
    model = MissNet(alpha=alpha, beta=beta, L=L, n_cl=n_cl)

    # Fit model
    model.fit(
        X,
        random_init=random_init,
        max_iter=max_iter,
        tol=tol,
        verbose=True,
        savedir=result_dir
    )

    # Save results
    X_imp = model.imputation()
    make_dir(result_dir)
    np.savetxt(f"{result_dir}/X_impute.txt", X_imp)
    model.save_pkl(result_dir)


# Hyperparameter sweeps for all  MRTe values
MRTE_VALUES = ["0.1","0.2","0.3","0.4","0.5","0.6","0.7","0.8"]

def sweep_L():
    print("\n========== Sweep L ==========\n")
    L_list = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]

    for L in L_list:
        for mrte in MRTE_VALUES:
            run_single_experiment(
                dataset_name="motes",
                mml="0.05_0.0",
                mrte=mrte,
                mrtr="0.1",
                L=L,
                alpha=0.5,     # fixed for this sweep
                beta=1.0,      # fixed for this sweep
                n_cl=2
            )


def sweep_alpha():
    print("\n========== Sweep α ==========\n")
    alpha_list = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    for a in alpha_list:
        for mrte in MRTE_VALUES:
            run_single_experiment(
                dataset_name="motes",
                mml="0.05_0.0",
                mrte=mrte,
                mrtr="0.1",
                L=15,           # fixed for this sweep
                alpha=a,
                beta=1.0,       # fixed for this sweep
                n_cl=2
            )


def sweep_lambda():
    print("\n========== Sweep λ ==========\n")
    lambda_list = [0.0, 0.01, 0.1, 1.0, 10.0, 100.0]

    for lam in lambda_list:
        for mrte in MRTE_VALUES:
            run_single_experiment(
                dataset_name="motes",
                mml="0.05_0.0",
                mrte=mrte,
                mrtr="0.1",
                L=15,           # fixed for this sweep
                alpha=0.5,      # fixed for this sweep
                beta=lam,
                n_cl=2
            )

# Main
if __name__ == "__main__":
    sweep_L()
    sweep_alpha()
    sweep_lambda()