"""Same steps as notebooks/03_revision_analyses_BDHS_MICS_SSGI.ipynb.

Usage (from the repository root):  python scripts/run_revision_analyses.py
"""
import os
import sys
from pathlib import Path


def display(x):
    print(x.to_string() if hasattr(x, "to_string") else x)


def main():
    os.chdir(Path(__file__).resolve().parents[1] / "notebooks")   # paths in the notebook code are relative to notebooks/
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    import sys, json, shutil
    from pathlib import Path
    import pandas as pd
    sys.path.insert(0, str(Path('..', 'src').resolve()))
    import jads_revision as jr

    # ---------------- CONFIGURATION ----------------
    BDHS_PATH = r"../data/bdhs/BDKR7RFL.DTA"   # Bangladesh DHS 2017-18 children's recode (Stata)
    MICS_PATH = r"../data/mics/ch.csv"
    SSGI_PATH = r"../data/ssgi/SSGI24.csv"
    OUT_ROOT  = Path('..') / 'results' / 'revision_JADS'
    RUN_BDHS, RUN_MICS, RUN_SSGI = True, True, True
    REPEATS = {'BDHS': 5, 'MICS': 5, 'SSGI': 3}     # repeats of grouped 3-fold CV
    N_JOBS = 2                                       # same as the FULL runs; may be increased
    jr.set_n_jobs(N_JOBS)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    # progress is also written to a log file
    import time as _time
    class _Tee:
        def __init__(self, stream, path):
            self.stream, self.f = stream, open(path, 'a', encoding='utf-8', buffering=1)
        def write(self, s):
            self.stream.write(s); self.f.write(s); return len(s)
        def flush(self):
            self.stream.flush(); self.f.flush()
        def __getattr__(self, k):
            return getattr(self.stream, k)
    if not isinstance(sys.stdout, _Tee):
        sys.stdout = _Tee(sys.stdout, OUT_ROOT / 'progress_log.txt')
    print('=== start', _time.strftime('%Y-%m-%d %H:%M:%S'), '===')
    import sklearn, xgboost; print('sklearn', sklearn.__version__, '| xgboost', xgboost.__version__)

    if RUN_BDHS:
        bdhs = jr.run_dataset('BDHS', BDHS_PATH, OUT_ROOT, rerun_full=True, repeats=REPEATS['BDHS'],
                              nested_repeats=2, tune=True, n_evals=12, bootstrap_B=2000)
        display(pd.read_csv(OUT_ROOT/'BDHS'/'heldout_ablation_results.csv')[['experiment','ap','roc_auc','n_selected','default_recall','fit_seconds']].round(4))

    if RUN_MICS:
        mics = jr.run_dataset('MICS', MICS_PATH, OUT_ROOT, existing_dir='../results/full_runs/mics2022_FULL',
                              repeats=REPEATS['MICS'], nested_repeats=2, bootstrap_B=2000)
        display(pd.read_csv(OUT_ROOT/'MICS'/'heldout_revision_comparators.csv')[['experiment','ap','ap_ci_low','ap_ci_high','default_recall']].round(4))

    if RUN_SSGI:
        ssgi = jr.run_dataset('SSGI', SSGI_PATH, OUT_ROOT, existing_dir='../results/full_runs/ssgi_FULL',
                              repeats=REPEATS['SSGI'], nested_repeats=1, bootstrap_B=2000)
        display(pd.read_csv(OUT_ROOT/'SSGI'/'heldout_revision_comparators.csv')[['experiment','ap','ap_ci_low','ap_ci_high','default_recall']].round(4))

    for ds in ['BDHS','MICS','SSGI']:
        f = OUT_ROOT/ds/'paper_numbers_revision.json'
        if f.exists():
            p = json.load(open(f))
            print('=====', ds, '| n_test', p['manifest']['n_test'], '| prevalence', round(p['manifest']['prevalence_test'],4))
            for k, v in p['paired_bootstrap'].items():
                print(f"  {k:55s} {v['delta']:+.4f}  CI95 [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")
            for k, v in p['repeated_cv_differences'].items():
                print(f"  RCV {k:51s} {v['mean']:+.4f}  CI95 [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]  wins {v['wins']}/{v['k']}")
    shutil.make_archive(str(OUT_ROOT), 'zip', OUT_ROOT)
    print('Done ->', OUT_ROOT.resolve())
    print('=== end', _time.strftime('%Y-%m-%d %H:%M:%S'), '===')


if __name__ == "__main__":
    main()
