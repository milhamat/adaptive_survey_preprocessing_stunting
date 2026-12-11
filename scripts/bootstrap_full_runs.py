"""Run after scripts/reconstruct_full_splits.py.

Additional analyses for the JADS revision computed from the saved FULL-run outputs
(MICS 2022, SSGI 2024): household-cluster bootstrap CIs, lift over no-skill AP,
calibration, constrained operating points from the training OOF threshold search,
referral burden, encoded dimensionality and stability summaries."""
import json
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from reconstruct_full_splits import numeric_from_survey

from pathlib import Path as _P
ROOT = str(_P(__file__).resolve().parents[1]) + '/'
RES = ROOT + 'results/full_runs/'
OUT = ROOT + 'results/paper_numbers/'
B = 2000
rng = np.random.default_rng(20261209)

CFG = {
    'MICS': dict(dir='mics2022_FULL', groups='mics_test_groups.csv', n_train=7817, prev_train=0.1473711142381988,
                 models=['E0_baseline_median', 'E1_categorical_mode', 'E5_adaptive_preprocessing', 'E6_fixed_embedded',
                         'E7_adaptive_embedded', 'E8_random', 'E8_ga']),
    'SSGI': dict(dir='ssgi_FULL', groups='ssgi_test_groups.csv', n_train=223978, prev_train=0.09016064077721919,
                 models=['E0_baseline_median', 'E0_native_missing', 'E1_mean', 'E3_iqr', 'E4_zscore',
                         'E5_adaptive_preprocessing', 'E6_fixed_embedded', 'E7_adaptive_embedded', 'E8_random', 'E8_ga']),
}
PAIRS = [('E5_adaptive_preprocessing', 'E0_baseline_median'), ('E6_fixed_embedded', 'E0_baseline_median'),
         ('E7_adaptive_embedded', 'E0_baseline_median'), ('E7_adaptive_embedded', 'E6_fixed_embedded'),
         ('E7_adaptive_embedded', 'E5_adaptive_preprocessing')]


def cluster_bootstrap(y, P, groups, B):
    """Resample households with replacement; returns array (B, n_models) of AP and ROC-AUC."""
    codes, uniq = pd.factorize(groups)
    G = len(uniq)
    order = np.argsort(codes, kind='stable')
    counts = np.bincount(codes, minlength=G)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    ap = np.empty((B, P.shape[1])); auc = np.empty((B, P.shape[1]))
    for b in range(B):
        pick = rng.integers(0, G, G)
        idx = np.concatenate([order[starts[g]:starts[g] + counts[g]] for g in pick]) if G < 5000 else _fast_idx(pick, order, starts, counts)
        yb = y[idx]
        for j in range(P.shape[1]):
            ap[b, j] = average_precision_score(yb, P[idx, j])
            auc[b, j] = roc_auc_score(yb, P[idx, j])
    return ap, auc


def _fast_idx(pick, order, starts, counts):
    c = counts[pick]
    s = starts[pick]
    rep = np.repeat(s - np.r_[0, np.cumsum(c)[:-1]], c)
    return order[np.arange(c.sum()) + rep]


def calib(y, p):
    eps = 1e-6
    lp = np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))
    m = LogisticRegression(penalty=None, max_iter=1000).fit(lp.reshape(-1, 1), y)
    slope = float(m.coef_[0, 0])
    # calibration-in-the-large: intercept with slope fixed at 1 (offset) via simple Newton steps
    a = 0.0
    for _ in range(50):
        q = 1 / (1 + np.exp(-(a + lp)))
        g = np.sum(y - q); h = np.sum(q * (1 - q))
        a += g / h
    bins = pd.qcut(p, 10, labels=False, duplicates='drop')
    df = pd.DataFrame({'y': y, 'p': p, 'b': bins})
    gb = df.groupby('b').agg(n=('y', 'size'), obs=('y', 'mean'), pred=('p', 'mean'))
    ece = float(np.sum(gb.n * np.abs(gb.obs - gb.pred)) / len(y))
    return dict(cal_intercept=float(a), cal_slope=slope, ece=ece, mean_pred=float(p.mean()), obs_rate=float(y.mean()),
                brier=float(brier_score_loss(y, p)))


def op_metrics(y, p, t):
    pred = (p >= t).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    rec = tp / (tp + fn) if tp + fn else 0; spec = tn / (tn + fp) if tn + fp else 0
    prec = tp / (tp + fp) if tp + fp else float('nan'); npv = tn / (tn + fn) if tn + fn else float('nan')
    f1 = 2 * prec * rec / (prec + rec) if (tp and prec + rec) else 0.0
    f2 = 5 * prec * rec / (4 * prec + rec) if (tp and 4 * prec + rec) else 0.0
    return dict(threshold=float(t), tp=tp, fn=fn, fp=fp, tn=tn, recall=rec, specificity=spec, precision=prec, npv=npv,
                f1=f1, f2=f2, flagged=tp + fp, flagged_pct=100 * (tp + fp) / len(y),
                alerts_per_true_positive=(tp + fp) / tp if tp else float('inf'),
                false_alerts_per_true_positive=fp / tp if tp else float('inf'),
                balanced_accuracy=(rec + spec) / 2)


def oof_rules(cfg):
    o = pd.read_csv(RES + cfg['dir'] + '/oof_threshold_search.csv')
    pos = round(cfg['n_train'] * cfg['prev_train']); neg = cfg['n_train'] - pos
    tp = o.oof_recall * pos
    fp = np.where(o.oof_precision > 0, tp * (1 - o.oof_precision) / o.oof_precision, 0)
    o['oof_specificity'] = 1 - fp / neg
    o['oof_flagged_pct'] = 100 * (tp + fp) / cfg['n_train']
    rules = {}
    rules['default_0.50'] = 0.50
    best = o.sort_values(['oof_f2', 'threshold'], ascending=[False, False]).iloc[0]
    rules['oof_max_F2'] = float(best.threshold)
    for s in (0.80, 0.90):
        ok = o[o.oof_specificity >= s]
        rules[f'oof_maxRecall_spec>={s:.2f}'] = float(ok.sort_values(['oof_recall', 'threshold'], ascending=[False, True]).iloc[0].threshold) if len(ok) else float('nan')
    # minimum precision floor: twice the training prevalence
    floor = 2 * cfg['prev_train']
    ok = o[o.oof_precision >= floor]
    rules[f'oof_maxRecall_precision>={floor:.3f}'] = float(ok.sort_values(['oof_recall', 'threshold'], ascending=[False, True]).iloc[0].threshold) if len(ok) else float('nan')
    return o, rules, pos, neg


def encoded_dims(name, selected):
    """Number of encoded (one-hot + numeric) columns in the training partition."""
    split = pd.read_csv(OUT + ('mics' if name == 'MICS' else 'ssgi') + '_split_ids.csv')
    tr_rows = split.loc[split.partition == 'train', 'row'].to_numpy()
    if name == 'MICS':
        d = pd.read_csv(ROOT + 'data/mics/ch.csv', sep=';', low_memory=False); d.columns = d.columns.str.strip()
        h = numeric_from_survey(d['HAZ2']).mask(lambda s: s.isin([99.97, 99.98, 99.99]))
        d = d[h.gt(-6) & h.lt(6)].reset_index(drop=True)
        feats = ['UB2', 'HL4', 'UB9', 'BD2', 'BD3', 'BD4', 'BD5', 'BD6', 'BD9', 'BD7A', 'BD7D', 'BD7E', 'BD8C', 'BD8D', 'BD8F', 'BD8G',
                 'BD8H', 'BD8I', 'BD8J', 'BD8K', 'BD8L', 'BD8M', 'BD8N', 'IM11', 'melevel', 'windex5', 'HH6', 'HH7', 'HH7A']
        num = []
        age = numeric_from_survey(d['UB2'])
        X = pd.DataFrame()
        for c in feats:
            s = d[c].astype('string').str.strip().replace({'': pd.NA, 'nan': pd.NA})
            if c.startswith('BD'):
                s = s.mask((age >= 3) & s.isna(), '__NOT_APPLICABLE__')
            X[c] = s.fillna('__MISSING__')
    else:
        d = pd.read_csv(ROOT + 'data/ssgi/SSGI24.csv', sep=';', low_memory=False); d.columns = d.columns.str.strip()
        d = d[numeric_from_survey(d['P1202A']).isin([1, 2])].reset_index(drop=True)
        feats = ['P901', 'P902', 'P903', 'P910', 'P913', 'P914', 'P915DK3', 'P915EK2', 'P915FK3', 'P915GK3', 'P801', 'P804', 'P807',
                 'P409_IBU', 'P410_IBU', 'P1503', 'P409_ayah', 'P410_ayah', 'P202', 'P203', 'P501', 'P509', 'P602', 'P605']
        num = ['P902', 'P903', 'P915DK3', 'P915EK2', 'P915FK3', 'P915GK3', 'P1503', 'P202', 'P203', 'P602']
        X = pd.DataFrame()
        for c in feats:
            if c in num:
                X[c] = numeric_from_survey(d[c])
            else:
                X[c] = d[c].astype('string').str.strip().replace({'': pd.NA, 'nan': pd.NA}).fillna('__MISSING__')
    Xtr = X.iloc[tr_rows]
    per = {c: (1 if c in num else int(Xtr[c].nunique())) for c in feats}
    return dict(E0_columns=int(sum(per.values())), E7_columns=int(sum(per[c] for c in selected)), per_variable=per)


def run(name):
    cfg = CFG[name]
    hp = pd.read_csv(RES + cfg['dir'] + '/heldout_probabilities.csv')
    grp = pd.read_csv(OUT + cfg['groups'])
    y = hp['y_test'].to_numpy()
    assert np.array_equal(y, grp['y'].to_numpy())
    models = cfg['models']
    P = hp[models].to_numpy()
    prev = float(y.mean())
    out = {'n_test': int(len(y)), 'pos_test': int(y.sum()), 'prevalence_test': prev}
    # point estimates
    pt = {m: dict(ap=float(average_precision_score(y, hp[m])), roc=float(roc_auc_score(y, hp[m]))) for m in models}
    for m in models:
        pt[m]['lift'] = pt[m]['ap'] / prev
        pt[m].update(calib(y, hp[m].to_numpy()))
    # household-cluster bootstrap
    ap_b, auc_b = cluster_bootstrap(y, P, grp['group'].to_numpy(), B)
    for j, m in enumerate(models):
        lo, hi = np.percentile(ap_b[:, j], [2.5, 97.5]); pt[m]['ap_ci'] = [float(lo), float(hi)]
        lo, hi = np.percentile(auc_b[:, j], [2.5, 97.5]); pt[m]['roc_ci'] = [float(lo), float(hi)]
        pt[m]['lift_ci'] = [pt[m]['ap_ci'][0] / prev, pt[m]['ap_ci'][1] / prev]
    diffs = {}
    for a, b in PAIRS:
        if a in models and b in models:
            ja, jb = models.index(a), models.index(b)
            dd = ap_b[:, ja] - ap_b[:, jb]
            diffs[f'{a} - {b}'] = dict(delta=pt[a]['ap'] - pt[b]['ap'], ci=[float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))],
                                       p_two_sided=float(min(1, 2 * min((dd <= 0).mean(), (dd >= 0).mean()))))
    out['models'] = pt; out['paired_ap_differences'] = diffs
    # PSU-cluster bootstrap for key pairs (sensitivity, fewer replicates)
    ap_p, _ = cluster_bootstrap(y, hp[['E0_baseline_median', 'E6_fixed_embedded', 'E7_adaptive_embedded']].to_numpy(), grp['psu'].to_numpy(), 1000)
    out['psu_bootstrap'] = {
        'E7 - E0': [float(np.percentile(ap_p[:, 2] - ap_p[:, 0], 2.5)), float(np.percentile(ap_p[:, 2] - ap_p[:, 0], 97.5))],
        'E7 - E6': [float(np.percentile(ap_p[:, 2] - ap_p[:, 1], 2.5)), float(np.percentile(ap_p[:, 2] - ap_p[:, 1], 97.5))],
        'E7_ap_ci': [float(np.percentile(ap_p[:, 2], 2.5)), float(np.percentile(ap_p[:, 2], 97.5))]}
    # operating points
    o, rules, pos, neg = oof_rules(cfg)
    o.to_csv(OUT + f'{name.lower()}_oof_threshold_search_with_specificity.csv', index=False)
    ops = {}
    p7 = hp['E7_adaptive_embedded'].to_numpy()
    for rname, t in rules.items():
        if np.isnan(t):
            ops[rname] = None; continue
        row = op_metrics(y, p7, t)
        orow = o.loc[np.isclose(o.threshold, t)]
        if len(orow):
            row.update(oof_precision=float(orow.oof_precision.iloc[0]), oof_recall=float(orow.oof_recall.iloc[0]),
                       oof_specificity=float(orow.oof_specificity.iloc[0]))
        ops[rname] = row
    out['operating_points_E7'] = ops
    out['oof_train_counts'] = dict(pos=pos, neg=neg)
    # selection
    res = pd.read_csv(RES + cfg['dir'] + '/heldout_ablation_results.csv')
    sel = {r.experiment: (r.selected_features.split(' | ') if isinstance(r.selected_features, str) else []) for r in res.itertuples()}
    out['selected_E6'] = sel['E6_fixed_embedded']; out['selected_E7'] = sel['E7_adaptive_embedded']
    out['train_seconds'] = {r.experiment: float(r.train_seconds) for r in res.itertuples()}
    out['optimization_seconds'] = {r.experiment: (None if pd.isna(r.optimization_seconds) else float(r.optimization_seconds)) for r in res.itertuples()}
    for lab in ('E6_fixed_embedded', 'E7_adaptive_embedded'):
        f = pd.read_csv(RES + cfg['dir'] + f'/feature_stability_{lab}.csv')
        out[f'freq_{lab}'] = dict(zip(f.feature, f.selection_frequency))
    out['jaccard_mean'] = pd.read_csv(RES + cfg['dir'] + '/feature_stability_summary.csv').set_index('model').jaccard_mean.to_dict()
    out['cv_feature_selection'] = pd.read_csv(RES + cfg['dir'] + '/cv_feature_selection.csv').to_dict('records')
    out['cv_preprocessing'] = pd.read_csv(RES + cfg['dir'] + '/cv_preprocessing.csv').drop(columns=['cv_folds']).to_dict('records')
    out['encoded_dims'] = encoded_dims(name, out['selected_E7'])
    out['encoded_dims']['E6_columns'] = int(sum(out['encoded_dims']['per_variable'][c] for c in out['selected_E6']))
    return out


if __name__ == '__main__':
    allres = {}
    for name in ('MICS', 'SSGI'):
        print('running', name, flush=True)
        allres[name] = run(name)
    json.dump(allres, open(OUT + 'revision_numbers.json', 'w'), indent=1, default=float)
    for name, r in allres.items():
        print('=====', name, r['n_test'], r['pos_test'], round(r['prevalence_test'], 4))
        for m, v in r['models'].items():
            print(f"{m:28s} AP {v['ap']:.4f} [{v['ap_ci'][0]:.4f},{v['ap_ci'][1]:.4f}] lift {v['lift']:.2f} ROC {v['roc']:.4f} [{v['roc_ci'][0]:.3f},{v['roc_ci'][1]:.3f}] Brier {v['brier']:.4f} slope {v['cal_slope']:.2f} int {v['cal_intercept']:.2f} ECE {v['ece']:.4f}")
        for k, v in r['paired_ap_differences'].items():
            print(f"  {k:55s} {v['delta']:+.4f} [{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}] p={v['p_two_sided']:.3f}")
        print('  PSU bootstrap', r['psu_bootstrap'])
        for k, v in r['operating_points_E7'].items():
            if v: print(f"  OP {k:32s} t={v['threshold']:.2f} TP/FN {v['tp']}/{v['fn']} FP/TN {v['fp']}/{v['tn']} rec {v['recall']:.3f} spec {v['specificity']:.3f} prec {v['precision']:.3f} npv {v['npv']:.3f} flagged {v['flagged_pct']:.1f}% alerts/TP {v['alerts_per_true_positive']:.2f} oofspec {v.get('oof_specificity', float('nan')):.3f}")
        print('  dims', {k: v for k, v in r['encoded_dims'].items() if k != 'per_variable'})
