# Data-profile-guided preprocessing and question-level embedded feature selection for heterogeneous health surveys

Code and aggregate results for the manuscript

> **Data-Profile-Guided Preprocessing and Question-Level Embedded Feature Selection for Heterogeneous Health Surveys: Child Stunting and Household Stunting-Risk Prediction**
> Nimatul Mamuriyah, Edi Noersasongko, Purwanto, Sri Winarno, Muhammad Ilham AT.
> *Journal of Applied Data Sciences*, manuscript #1704 (under review).

The framework is evaluated **separately** on three survey prediction tasks. The tasks are not pooled or ranked against each other:

| Survey | Unit | Target | Analysis cohort |
|---|---|---|---|
| Bangladesh DHS 2017–18 (BDHS) | child under five | child stunting, HW70/100 < −2 | 7,849 children (31.35% stunted) |
| MICS Thailand 2022 | child under five | child stunting, HAZ2 < −2 | 9,769 children (15.06% stunted) |
| SSGI Indonesia 2024 | child record with household label | household stunting-risk designation, P1202A = 1 (administrative, **not** anthropometric) | 280,019 records (9.04%) |

Configurations E0–E8 (Table 2 of the paper) cover the median-imputation baseline (E0), alternative imputers and outlier capping (E0 native, E1, E3, E4), adaptive preprocessing chosen by grouped cross-validation (E5), fixed and adaptive question-level embedded selection (E6, E7) and hyperparameter search by random search or a genetic algorithm (E8). XGBoost is the only classifier.

## Repository layout

```
src/jads_revision.py            core module: data preparation, codebook rules, grouped selector, pipelines,
                                bootstrap, repeated CV, threshold rules, run_dataset()
notebooks/
  01_MICS2022_full_ablation.ipynb             E0–E8 for MICS          (environment 1)
  02_SSGI2024_full_ablation.ipynb             E0–E8 for SSGI          (environment 1)
  03_revision_analyses_BDHS_MICS_SSGI.ipynb   E0–E8 for BDHS + all sensitivity analyses (environment 2)
  04_optional_rerun_full_MICS_SSGI.ipynb      optional: E0–E8 for MICS and SSGI in environment 2
scripts/
  run_revision_analyses.py      same as notebook 03, as a script
  rerun_full_mics_ssgi.py       same as notebook 04, as a script
  reconstruct_full_splits.py    rebuilds the MICS/SSGI hold-out splits of notebooks 01–02
  bootstrap_full_runs.py        cluster bootstrap, lift, calibration and constrained thresholds for MICS/SSGI
  bdhs_paper_numbers.py         the same statistics for BDHS
  make_figure1.py, make_figures.py   Figures 1–2 and Supplementary Figures S1–S2
results/
  full_runs/                    aggregate outputs of notebooks 01–02
  revision_JADS/                aggregate outputs of notebook 03 (BDHS, MICS, SSGI)
  paper_numbers/                numbers used in the manuscript and supplement
figures/                        figures as published (300 dpi)
data/                           place the survey files here (not included, see data/README.md)
docs/table_map.md               which file produces which table or figure
```

## Data

The survey microdata are **not** included, because their licences do not allow redistribution. See [`data/README.md`](data/README.md) for how to obtain each file and where to put it:

```
data/bdhs/BDKR7RFL.DTA     Bangladesh DHS 2017–18 children's recode (Stata), from The DHS Program
data/mics/ch.csv           MICS Thailand 2022 under-five file, from UNICEF MICS
data/ssgi/SSGI24.csv       SSGI 2024, from the Ministry of Health of Indonesia (on request)
```

For the same reason, files that contain one row per survey record together with an outcome or a predicted probability (`heldout_probabilities.csv`, `heldout_revision_probabilities.csv`, `*_test_groups.csv`) are not included; the notebooks regenerate them locally. The household-grouped **split identifiers** are included (`results/revision_JADS/BDHS/split_ids.csv`, `results/paper_numbers/mics_split_ids.csv`, `results/paper_numbers/ssgi_split_ids.csv`). They list the row position in the analysis cohort, the household key and the partition, and nothing else.

## Software environments

Two environments were used. Both are documented in the paper (Table 2 notes).

| | Environment 1 | Environment 2 |
|---|---|---|
| Used for | MICS and SSGI main ablations (Tables 5–8) | BDHS analyses and all sensitivity analyses (Table 9) |
| Python | 3.12.11 | 3.9.23 |
| Packages | pandas 2.2.3, scikit-learn 1.6.1, XGBoost 3.1.2 | pandas 2.2.3, NumPy 2.0.2, scikit-learn 1.6.1, XGBoost 2.1.4 |
| File | `requirements.txt` | `requirements-env2.txt` |

Rerunning E0, E5, E6 and E7 for MICS and SSGI in environment 2 changed average precision by at most 0.008 (paper, Section 4.9). Notebook 04 reruns everything for MICS and SSGI in one environment if you want a single-environment set of numbers.

```bash
# environment 1
conda create -n jads-env1 python=3.12 -y && conda activate jads-env1
pip install -r requirements.txt
# environment 2
conda create -n jads-env2 python=3.9 -y && conda activate jads-env2
pip install -r requirements-env2.txt
```

All runs use seed 42 for the hold-out split, the inner folds, XGBoost and the tuners, and two parallel workers (`n_jobs = 2`). XGBoost results can differ slightly across versions and hardware.

## Reproducing the paper

1. Put the three data files in `data/` as shown above.
2. Environment 1: open `notebooks/01_MICS2022_full_ablation.ipynb` and `notebooks/02_SSGI2024_full_ablation.ipynb` and run all cells. Outputs go to `results/full_runs/`. SSGI takes a few hours with two workers.
3. Environment 2: run `notebooks/03_revision_analyses_BDHS_MICS_SSGI.ipynb`, or from the repository root `python scripts/run_revision_analyses.py` (about 25 minutes on a 16-core laptop). Outputs go to `results/revision_JADS/`. For MICS and SSGI the notebook reuses the configuration choices from step 2 and checks that the hold-out split is identical.
4. Statistics used in the text (from the repository root):
   ```bash
   python scripts/reconstruct_full_splits.py   # MICS/SSGI split ids and test-set household groups
   python scripts/bootstrap_full_runs.py       # -> results/paper_numbers/revision_numbers.json
   python scripts/bdhs_paper_numbers.py        # -> results/paper_numbers/bdhs_numbers.json
   python scripts/make_figure1.py
   python scripts/make_figures.py
   ```

## Method summary

* **Codebook rules before learning.** A variable is continuous only when its codebook defines a quantitative scale. Routed (structurally skipped) items become an explicit "not applicable" level, special codes are mapped to missing or to their own level, and invalid outcome codes are excluded (paper Table 4).
* **Household-grouped validation.** An 80/20 hold-out split with `GroupShuffleSplit` on the household key, and `StratifiedGroupKFold` (3 folds) inside the training partition. Every transformer, selector, tuner and threshold rule is fitted on training folds only, and the test partition is scored once.
* **Question-level embedded selection.** XGBoost gain is summed over all one-hot columns of a questionnaire item. E6 keeps items above the mean importance; E7 chooses between mean, median and top-50% rules by grouped CV average precision.
* **Evaluation.** Average precision uses scikit-learn's step-wise `average_precision_score`, not trapezoidal PR-AUC. It is reported with its lift over prevalence, ROC-AUC, Brier score and calibration. Uncertainty comes from a household-cluster bootstrap (2,000 replicates) with paired differences, plus repeated grouped CV with Nadeau–Bengio corrected intervals. Operating points are chosen on training out-of-fold predictions: maximum F2, or maximum recall subject to a specificity or precision limit.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`).

## Licence

Code: MIT licence (see `LICENSE`). Survey data remain subject to the terms of their providers.
