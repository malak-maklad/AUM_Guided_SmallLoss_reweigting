# AUM-Guided Small-Loss Reweighting for Tabular Label-Flipping Poisoning

**Research project | Tabular classification | Label-noise robustness | XGBoost**

This repository contains the experiment notebook, exploratory data analysis (EDA) notebooks, exported experiment results, configuration files, and figures for a study of label-flipping noise in tabular classification.

![Project overview](docs/project_overview.jpeg)

*Project overview illustration. For exact experimental settings and measured results, refer to the configuration JSON files, CSV summaries, and experiment figures included in this repository.*

---

## 1. Project overview

The project investigates methods for reducing the effect of corrupted training labels. **XGBoost** is used as the base classifier. Suspicious training examples are scored using AUM and per-example loss, then handled using removal or sample reweighting.

The main experiment compares four strategies:

| Strategy | Description |
|---|---|
| **No Cleaning** | Train on all development rows with their possibly corrupted labels. |
| **AUM Removal** | Remove the lowest-AUM rows up to the configured noise-rate budget, subject to a minimum class-support safeguard. |
| **Small-Loss Only** | Down-weight the highest-loss rows; rows are retained. |
| **AUM + Small-Loss Fusion** | Combine the AUM and loss rankings, then down-weight the highest-ranked suspicious rows. |

The fusion formula is an **experimental heuristic proposed in this project**. It should not be described as a formula published by AUMtree or by the Small-Loss paper.

## 2. Scoring methods

### AUM (probability-margin version)

For row \(i\) and boosting round \(t\), the probability margin is:

\[
m_i^{(t)} = p_t(y_i \mid x_i) -
\max_{c \ne y_i} p_t(c \mid x_i)
\]

The AUM score is the mean margin over boosting rounds:

\[
AUM_i = \frac{1}{T}\sum_{t=1}^{T}m_i^{(t)}
\]

A low AUM indicates that the model repeatedly assigns a competing class a higher probability than the observed label.

### Small-Loss

The notebook calculates the per-row log-loss for the observed training label. A higher loss means the model assigns a lower probability to that observed label.

### Proposed rank fusion

The notebook combines the two rankings:

\[
S_i = \frac{1}{2}\left[
\operatorname{rank}(-AUM_i) +
\operatorname{rank}(loss_i)
\right]
\]

Rows with the highest fusion scores are treated as the most suspicious and are down-weighted. The configured weight and treatment budget are recorded in the experiment configuration files.

## 3. Datasets included

The exported full-mode results cover three datasets:

- **Mushrooms** — binary classification.
- **Satellite** — 6-class classification.
- **Sensorless Drive** — 11-class classification.

The `EDA_Notebook/` directory contains the corresponding exploratory data analysis notebooks.

## 4. Experiment design in the supplied results

The included full-mode configuration files specify:

- **Attacks:** Uniform and Asymmetric.
- **Noise rates:** 10%, 20%, and 30%.
- **Random seeds:** 2026–2035 (10 seeds).
- **Split:** 80% development data and 20% clean holdout, with split seed `2026`.
- **Tuning:** shared XGBoost hyperparameter selection using 5-fold cross-validation over the two included attacks.
- **Evaluation:** the clean holdout is reserved for final evaluation.

**Important scope note:** the supplied notebook/results implement Uniform and Asymmetric attacks. They do not represent an Instance-Dependent attack experiment. The README intentionally describes only what is present in the supplied project files.

## 5. Repository structure

```text
AUM-Guided-Small-Loss-Reweighting/
│
├── README.md
├── AUM_SmallLoss_Fusion.ipynb
│
├── docs/
│   └── project_overview.jpeg
│
├── EDA_Notebook/
│   ├── mushroom_EDA.ipynb
│   ├── satellite_preprocessing_visualization.ipynb
│   └── Sensorless Drive Diagnosis EDA.ipynb
│
└── aum_small_loss_results/
    ├── mushrooms/
    │   └── full/
    ├── satellite/
    │   └── full/
    └── sensorless_drive/
        └── full/
```

Each dataset's `full/` directory contains the exported configuration, trial-level results, summary tables, figures, tuning outputs, split indices, software-version information, and self-test report.

## 6. How to run the notebook

The notebook is designed to be run in **Google Colab** or a compatible Jupyter environment.

1. Download or clone this repository.
2. Open `AUM_SmallLoss_Fusion.ipynb` in Google Colab or Jupyter.
3. Read the first settings section and select the dataset/run configuration there.
4. Run the notebook cells in order.
5. Check the generated output directory and configuration files after the run.

The full experiment can take a substantial amount of time, particularly for larger datasets. Start with a small/quick run to verify the environment before launching a full run.

### Main software dependencies

The recorded experiment environment includes:

- Python 3.13.18
- NumPy 2.4.6
- pandas 2.2.3
- scikit-learn 1.6.1
- XGBoost 2.1.4
- Matplotlib 3.10.0

The notebook may use additional packages. If execution reports a missing package, install the package named in the error in the notebook environment.

## 7. Outputs and result files

The results folders contain several complementary output types:

| File / folder | Purpose |
|---|---|
| `trial_results.csv` | Per-trial experimental metrics. |
| `summary_mean_sd.csv` / `summary_mean_pm_sd.csv` | Aggregated results across seeds. |
| `figures/` | Dataset-level and attack/noise-rate comparison plots in PNG and SVG formats. |
| `experiment_config.json` | Dataset, split, attack, noise, method, and run configuration. |
| `tuning/` | Selected hyperparameters and cross-validation outputs. |
| `split_indices.csv` | Recorded development/holdout split indices. |
| `self_test_report.json` | Built-in experiment checks. |
| `software_versions.json` | Recorded software versions. |
| `development_diagnostics_only.csv` | Development-set diagnostic information. |

Use the CSV summaries and exported figures when reporting numerical findings. Do not read values from the overview illustration as a substitute for the underlying result tables.

## 8. Reproducibility and evaluation notes

- The supplied configurations record the random seeds and split settings.
- Label noise is injected into development labels, not the clean holdout labels.
- The holdout set is reserved for final metrics and is not used for hyperparameter selection according to the recorded configuration.
- The configured noise rate is used as a matched treatment budget for the removal/reweighting methods. This is an experimental assumption and should be stated when interpreting the results.
- `development_diagnostics_only.csv` is for post-hoc development diagnostics; it should not be treated as clean-holdout evaluation.
- The recorded AUM definition is the mean probability margin over boosting rounds on the noisy development rows.

## 9. Suggested citation

If you use or discuss this repository in an academic report, cite the project repository and the original methodological sources that you have verified and used. Do not cite the proposed rank-fusion heuristic as an established published method.

## 10. Author

**Malak Mahmoud Kamel**  
Computer Science Student — Artificial Intelligence

---

*Prepared for academic project documentation. Please verify the final experiment configuration and result tables before submitting or quoting numerical conclusions.*
