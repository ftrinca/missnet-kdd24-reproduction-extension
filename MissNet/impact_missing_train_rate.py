# ============================================================
# impact_missing_train_rate.py
# Runs MissNet on motes for different training missing rates (MRTr)
# and all test missing rates MRTe, with fixed MML = 0.05_0.0
# and standard hyperparameters (L=15, alpha=0.5, beta=1, n_cl=2).
# ============================================================

import os
import numpy as np
from main import MissNet


def make_dir(path: str):
    if not os.path.isdir(path):
        os.makedirs(path)
        print("Created:", path)


def run_single_experiment(
    dataset_name: str,
    mml_str: str,
    mrte_str: str,
    mrtr_str: str,
    L: int = 15,
    alpha: float = 0.5,
    beta: float = 1.0,
    n_cl: int = 2,
    max_iter: int = 50,
    tol: float = 5.0,
    random_init: bool = False,
    state: str = "test",
    run_id: int = 0,
    ):
    """Same logic as in the MML script, but reused here."""

    data_dir = (
        f"./data/experiment/{dataset_name}/"
        f"MML={mml_str}/MRTe={mrte_str}/MRTr={mrtr_str}"
    )
    result_dir = (
        f"./result/{dataset_name}/MML={mml_str}/MRTe={mrte_str}/MRTr={mrtr_str}/"
        f"{state}/max_iter={max_iter}/tol={tol}/n_components={L}/"
        f"alpha={alpha}/beta={beta}/n_cl={n_cl}/random_init={random_init}/{run_id}"
    )

    if os.path.isfile(os.path.join(result_dir, "X_impute.txt")):
        print("Exists →", result_dir)
        return

    x_test_path = os.path.join(data_dir, f"X_{state}.txt")
    if not os.path.isfile(x_test_path):
        print("[WARN] Missing data file, skipping:", x_test_path)
        return

    X = np.loadtxt(x_test_path)

    print("Running →", result_dir)

    model = MissNet(alpha=alpha, beta=beta, L=L, n_cl=n_cl)
    model.fit(
        X,
        random_init=random_init,
        max_iter=max_iter,
        tol=tol,
        verbose=True,
        savedir=result_dir,
    )

    make_dir(result_dir)
    X_imp = model.imputation()
    np.savetxt(os.path.join(result_dir, "X_impute.txt"), X_imp)
    model.save_pkl(result_dir)


def sweep_mrtr_for_motes():
    """
    Sweep over different training missing rates (MRTr) and all MRTe
    for the motes dataset, with:
      - MML = 0.05_0.0
      - L = 15, alpha = 0.5, beta = 1, n_cl = 2
    """

    dataset_name = "motes"
    state = "test"

    mml_str = "0.05_0.0"  # fixed

    mrte_values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    mrte_strings = [f"{v}" for v in mrte_values]

    mrtr_strings = ["0.0", "0.01", "0.05", "0.1", "0.2", "0.3", "0.4"]

    for mrtr_str in mrtr_strings:
        for mrte_str in mrte_strings:
            run_single_experiment(
                dataset_name=dataset_name,
                mml_str=mml_str,
                mrte_str=mrte_str,
                mrtr_str=mrtr_str,
                L=15,
                alpha=0.5,
                beta=1.0,
                n_cl=2,
                max_iter=50,
                tol=5.0,
                random_init=False,
                state=state,
                run_id=0,
            )


if __name__ == "__main__":
    sweep_mrtr_for_motes()