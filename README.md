# Reproduing and Extending MissNet

University seminar project for the **Swiss Joint Master of Computer Science**,
conducted at the **University of Fribourg**.

**Student:** Flaminia Trinca  
**Supervisor:** Mourad Khayati  
**Teaching Assistant:** Quentin Nater  

This repository reproduces and extends **MissNet**, a method for missing value imputation in multivariate time series based on latent dynamics and switching sparse networks. The project focuses on understanding the model, reproducing the main results from the paper, and exploring additional experimental settings beyond the original study.

---

## Project overview

MissNet combines:

* a low-dimensional latent state-space model to capture temporal dynamics,
* regime-dependent sparse networks to model cross-variable dependencies.

The goals of this project are:

1. To faithfully reproduce the main experimental results reported in the MissNet paper.
2. To analyze the behavior of the model under different missingness settings and scaling regimes.
3. To extend the evaluation to a new large real-world dataset (KDD air-quality data).
4. To study robustness with respect to hyperparameters, missing block length, and training missingness.

The full methodology, results, and discussion are documented in the accompanying report.

---

## Repository structure

```
.
├── report.pdf
├── presentation.pdf
├── missnet_experiments.ipynb
└── MissNet/
    ├── README.md
    ├── requirements.txt
    ├── Experiment.py                  (modified)
    ├── hyperparameter_sensitivity.py  (modified)
    ├── impact_missing_block_length.py (added)
    ├── impact_missing_train_rate.py   (added)
    ├── main.py
    ├── tvgl.py
    └── data/
        ├── conversion.py
        ├── generate.py
        ├── kdd.py                     (added)
        └── original/
            └── dynammo.zip
            └── kdd.zip                (added)
            └── motes.zip
```

* **report.pdf**
  Final written report describing the model, experiments, and conclusions.
* **presentation.pdf**
  Slides used for the seminar presentation.
* **missnet_experiments.ipynb**
  Main Jupyter notebook used to analyze results and generate all plots.
* **MissNet/**
  Modified copy of the authors’ original implementation, extended with new experiments and dataset support.

---

## Modifications and extensions

Compared to the original MissNet repository:

* `Experiment.py` and `hyperparameter_sensitivity.py` were modified to support additional evaluations.
* New experiment scripts were added:
  * impact of maximum missing block length (MML),
  * impact of training missingness (MRTr).
* Support for the **KDD Cup 2018 Air Quality dataset** was added via `data/kdd.py`.
* Preprocessed KDD data is included in `data/original/kdd.zip`.

---

## Experiments in the notebook

The notebook `missnet_experiments.ipynb` is organized as follows:

1. **Dataset overview**  
   Dynammo, Motes, synthetic Pattern A/B, scale-length, scale-dimension, and KDD datasets.

2. **RMSE vs. missing rate**  
   Reproduction of Figure 3 from the MissNet paper and extension to KDD.

3. **Imputation examples**  
   Reproduction and extension of qualitative case studies (Figure 5).

4. **Hyperparameter sensitivity**  
   Reproduction of Figure 6 (latent dimension, α, β).

5. **Regime assignments**  
   Reproduction and extension of Figure 8, analyzing the effect of latent dimension.

6. **Scalability analysis (RMSE-based)**  
   Imputation quality vs. sequence length and dimensionality.

7. **Hyperparameter search**  
   Grid search over (L, α, β) using previously computed runs.

8. **Impact of missing block length (MML)**  
   New experiment studying contiguous gap length.

9. **Impact of training missingness (MRTr)**  
   New experiment studying robustness to missing training data.

The notebook follows a progressive structure: reproduction first, then sensitivity analysis, scalability, and finally novel extensions.

---

## Running the experiments

### Important note on data size

Running MissNet on all datasets and configurations takes **more than 24 hours** and produces **~80 GB** of results. For this reason, the full experimental outputs are **not included** in this repository.

To fully rerun the experiments:

1. Follow the setup instructions in `MissNet/README.md` from the original repository.
2. Run MissNet on all datasets and missingness settings to generate result folders.
3. Use `missnet_experiments.ipynb` to load the results and reproduce the analyses.

Without recomputing MissNet runs, the notebook cannot regenerate plots from scratch.

---

## References and citations

This project is based on:

* **MissNet paper**  
  Kohei Obata et al., *Mining Switching Sparse Networks for Missing Value Imputation in Multivariate Time Series*, arXiv:2409.09930, 2024.
  [https://arxiv.org/abs/2409.09930](https://arxiv.org/abs/2409.09930)

* **Official MissNet implementation**  
  [https://github.com/KoheiObata/MissNet](https://github.com/KoheiObata/MissNet), retreived in November 2025

---

## Context

This repository was developed as part of a **Data Science seminar** in the Swiss Joint Master of Computer Science. The focus is on careful reproduction, empirical analysis, and critical evaluation rather than proposing a new imputation method.

---

## Contact

**Flaminia Trinca**  
[flaminia.trinca@gmail.com](mailto:flaminia.trinca@gmail.com)
