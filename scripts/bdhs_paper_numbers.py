"""Needs results/revision_JADS/BDHS/heldout_probabilities.csv (record level; produced by notebook 03).

BDHS numbers for the manuscript, computed with the same bootstrap function and seed as jads_revision."""
import sys, json, itertools
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import jads_revision as jr
from sklearn.metrics import average_precision_score

RUN = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / 'results' / 'revision_JADS')
D = RUN + '/BDHS/'
hp = pd.read_csv(D + 'heldout_probabilities.csv')
abl = pd.read_csv(D + 'heldout_ablation_results.csv').set_index('experiment')
cfgs = [c for c in hp.columns if c not in ('y_test', 'group')]
y = hp.y_test.to_numpy(); g = hp.group.to_numpy()
names, apb = jr.cluster_bootstrap(y, {c: hp[c].to_numpy() for c in cfgs}, g, B=2000)
ix = {n: i for i, n in enumerate(names)}
out = {'models': {}, 'diffs': {}}
prev = float(y.mean())
for c in cfgs:
    ap = average_precision_score(y, hp[c]); lo, hi = np.percentile(apb[:, ix[c]], [2.5, 97.5])
    r = abl.loc[c]
    acc = (r.default_tp + r.default_tn) / (r.default_tp + r.default_tn + r.default_fp + r.default_fn)
    out['models'][c] = dict(ap=ap, ci=[lo, hi], lift=ap / prev, roc=float(r.roc_auc), n_selected=int(r.n_selected),
                            recall=float(r.default_recall), f1=float(r.default_f1), acc=float(acc),
                            bal=float(r.default_balanced_accuracy), brier=float(r.brier) if 'brier' in r and pd.notna(r.brier) else None,
                            cal_slope=float(r.cal_slope) if 'cal_slope' in r and pd.notna(r.cal_slope) else None,
                            encoded=float(r.encoded_columns) if pd.notna(r.get('encoded_columns', np.nan)) else None,
                            fit=float(r.fit_seconds) if pd.notna(r.fit_seconds) else None,
                            opt=float(r.optimization_seconds) if pd.notna(r.get('optimization_seconds', np.nan)) else None,
                            selected=r.selected if isinstance(r.selected, str) else '',
                            tp=int(r.default_tp), fn=int(r.default_fn))
for a, b in [('E5_adaptive_preprocessing', 'E0_baseline_median'), ('E6_fixed_embedded', 'E0_baseline_median'),
             ('E7_adaptive_embedded', 'E0_baseline_median'), ('E7_adaptive_embedded', 'E6_fixed_embedded'),
             ('E8_random', 'E7_adaptive_embedded'), ('E8_ga', 'E7_adaptive_embedded'), ('E1_mean', 'E0_baseline_median')]:
    dlt = apb[:, ix[a]] - apb[:, ix[b]]
    d0 = average_precision_score(y, hp[a]) - average_precision_score(y, hp[b])
    p = min(1.0, 2 * min((dlt <= 0).mean(), (dlt >= 0).mean()))
    out['diffs'][f'{a} - {b}'] = dict(delta=d0, ci=list(np.percentile(dlt, [2.5, 97.5])), p=p)
out['prevalence_test'] = prev
out['cv_preprocessing'] = pd.read_csv(D + 'cv_preprocessing.csv').to_dict('records')
out['cv_feature_selection'] = pd.read_csv(D + 'cv_feature_selection.csv').to_dict('records')
pn = json.load(open(D + 'paper_numbers_revision.json'))
out['operating_points'] = pn['operating_points']; out['stability'] = pn['stability']; out['manifest'] = pn['manifest']
# repeated-CV Jaccard for E6/E7 per repeat (all runs)
for ds in ['BDHS', 'MICS', 'SSGI']:
    rc = pd.read_csv(f'{RUN}/{ds}/repeated_grouped_cv.csv')
    res = {}
    for cfg in ['E6_fixed_embedded', 'E7_adaptive_embedded']:
        js = []
        for _, grp in rc[rc.config == cfg].groupby('repeat'):
            sets = [set(str(s).split(' | ')) for s in grp.selected]
            js.append(np.mean([len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2)]))
        res[cfg] = dict(mean=float(np.mean(js)), min=float(np.min(js)), max=float(np.max(js)), n=len(js))
    out.setdefault('rcv_jaccard', {})[ds] = res
json.dump(out, open(ROOT / 'results' / 'paper_numbers' / 'bdhs_numbers.json', 'w'), indent=1, default=float)
for c, v in out['models'].items():
    print(f"{c:28s} AP {v['ap']:.4f} ({v['ci'][0]:.4f}-{v['ci'][1]:.4f}) lift {v['lift']:.2f} roc {v['roc']:.3f} n {v['n_selected']} rec {v['recall']:.4f} f1 {v['f1']:.4f} acc {v['acc']:.4f} bal {v['bal']:.4f} brier {v['brier']} slope {v['cal_slope']} enc {v['encoded']} fit {v['fit']} opt {v['opt']}")
for k, v in out['diffs'].items(): print(k, round(v['delta'], 4), [round(x, 4) for x in v['ci']], round(v['p'], 3))
print(json.dumps(out['rcv_jaccard'], indent=0))
print(out['cv_preprocessing']); print(out['cv_feature_selection'])
