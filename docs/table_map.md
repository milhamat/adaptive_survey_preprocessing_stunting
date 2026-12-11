# Where each number in the paper comes from

| Paper item | Source files | Produced by |
|---|---|---|
| Table 1, Table 3 (cohort flow) | `results/revision_JADS/*/cohort_flow.json`, `results/paper_numbers/recon_summary.json` | notebook 03, `scripts/reconstruct_full_splits.py` |
| Table 2 (experiment matrix) | `src/jads_revision.py` (`PREPROCESS_*`, `make_model`, `GroupedEmbeddedSelector`), notebooks 01–02 | — |
| Table 4 (codebook rules) | `src/jads_revision.py` (`prepare`, `codebook_corrected=True`) | — |
| Table 5 (AP with bootstrap CI, paired differences) | MICS/SSGI: `results/paper_numbers/revision_numbers.json`; BDHS: `results/paper_numbers/bdhs_numbers.json` | `scripts/bootstrap_full_runs.py`, `scripts/bdhs_paper_numbers.py` |
| Table 6 (default-threshold metrics, calibration) | `results/full_runs/*/heldout_ablation_results.csv`, `results/revision_JADS/BDHS/heldout_ablation_results.csv`, `revision_numbers.json`, `bdhs_numbers.json` | notebooks 01–03 |
| Table 7 (operating points) | `revision_numbers.json` (`operating_points_E7`), `results/revision_JADS/BDHS/operating_points_E7_heldout.json` | `scripts/bootstrap_full_runs.py`, notebook 03 |
| Table 8 (reduction, stability, fit time) | `results/full_runs/*/feature_stability_summary.csv`, `heldout_ablation_results.csv`, `results/revision_JADS/BDHS/fold_stability.json` | notebooks 01–03 |
| Table 9 (sensitivity analyses) | `results/revision_JADS/*/paper_numbers_revision.json`, `heldout_revision_comparators.csv`, `repeated_grouped_cv.csv`, `nested_threshold_eval_E7.csv` | notebook 03 |
| Figure 1 | `figures/Figure1_framework.png` | `scripts/make_figure1.py` |
| Figure 2, Figures S1–S2 | `figures/` | `scripts/make_figures.py` |
| Supplementary S2 (fold-level selection) | `results/full_runs/*/feature_stability_E*.csv`, `results/revision_JADS/*/fold_stability.json`, `repeated_grouped_cv.csv` | notebooks 01–03 |
| Supplementary S3 (OOF threshold grids) | `results/paper_numbers/*_oof_threshold_search_with_specificity.csv`, `results/revision_JADS/BDHS/oof_threshold_table_E7.csv` | `scripts/bootstrap_full_runs.py`, notebook 03 |
| Supplementary S4 (manifest) | `results/full_runs/*/experiment_manifest.json`, `results/revision_JADS/*/manifest_revision.json` | notebooks 01–03 |
