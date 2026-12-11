"""
JADS #1704 - revision analyses
==============================
Re-uses the preprocessing / grouped embedded selection / XGBoost pipeline of the FULL
notebooks (1.DHS2017_FULL, 2.MICS2022_FULL, 3.SSGI2024_FULL) and adds the analyses
requested by the reviewers:

  * Bangladesh DHS 2017-18 (Children's Recode, KR) full E0-E8 ablation (replaces DHS 2017)
  * household-grouped hold-out split + export of split IDs
  * fold-level selected variable sets and pairwise Jaccard (E6 fixed, E7 adaptive)
  * repeated grouped cross-validation with Nadeau-Bengio corrected intervals
  * cost-sensitive comparators (XGBoost scale_pos_weight) for E0 and E7
  * missing-value ablations (numeric missing indicators, mode imputation without a
    missing category, codebook-corrected special codes)
  * nested OOF threshold selection and operating points under minimum specificity /
    precision constraints, alerts per true positive
  * household-cluster bootstrap CIs and paired AP differences on the hold-out set
  * calibration (Brier, intercept, slope, ECE), runtime and peak memory, manifest

Everything that is learnt (imputers, cappers, encoders, selectors, thresholds,
hyperparameters) is fitted on training data only. The hold-out set is used once.
"""
from __future__ import annotations

import os, sys, json, time, platform, warnings, tracemalloc
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.model_selection import (GroupShuffleSplit, StratifiedKFold, StratifiedGroupKFold,
                                     cross_val_predict, RandomizedSearchCV, train_test_split)
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, brier_score_loss, confusion_matrix)
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

warnings.filterwarnings('ignore', category=FutureWarning)
SEED = 42
N_JOBS_XGB = 2   # same as the FULL notebooks (reproducibility); raise for speed


def set_n_jobs(n):
    global N_JOBS_XGB
    N_JOBS_XGB = int(n)

# --------------------------------------------------------------------------------------
# 1. Dataset definitions
# --------------------------------------------------------------------------------------
DHS_FEATURES = ['B4', 'H11', 'H2', 'H22', 'H3', 'H31', 'H34', 'H4', 'H5', 'H6', 'H7', 'H8', 'H9',
                'M15', 'M18', 'M19', 'M4', 'M5', 'V024', 'V025', 'V101', 'V106', 'V113', 'V116',
                'V136', 'V137', 'V161', 'V190', 'V191', 'V437', 'V438']
DHS_NUMERIC = ['M19', 'V136', 'V137', 'V191', 'V437', 'V438']
MICS_FEATURES = ['UB2', 'HL4', 'UB9', 'BD2', 'BD3', 'BD4', 'BD5', 'BD6', 'BD9', 'BD7A', 'BD7D', 'BD7E',
                 'BD8C', 'BD8D', 'BD8F', 'BD8G', 'BD8H', 'BD8I', 'BD8J', 'BD8K', 'BD8L', 'BD8M', 'BD8N',
                 'IM11', 'melevel', 'windex5', 'HH6', 'HH7', 'HH7A']
MICS_NUMERIC: list[str] = []
SSGI_FEATURES = ['P901', 'P902', 'P903', 'P910', 'P913', 'P914', 'P915DK3', 'P915EK2', 'P915FK3', 'P915GK3',
                 'P801', 'P804', 'P807', 'P409_IBU', 'P410_IBU', 'P1503', 'P409_ayah', 'P410_ayah',
                 'P202', 'P203', 'P501', 'P509', 'P602', 'P605']
SSGI_NUMERIC = ['P902', 'P903', 'P915DK3', 'P915EK2', 'P915FK3', 'P915GK3', 'P1503', 'P202', 'P203', 'P602']
OUTLIER_ELIGIBLE = {'BDHS': ['M19', 'V437', 'V438'], 'MICS': [], 'SSGI': ['P915FK3', 'P915GK3']}


def numeric_from_survey(s):
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors='coerce').astype('float64')
    z = s.astype('string').str.strip().str.replace(',', '.', regex=False)
    z = z.replace({'': pd.NA, 'nan': pd.NA, 'None': pd.NA})
    return pd.to_numeric(z, errors='coerce').astype('float64')


def read_survey(path, sep=';'):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'File not found: {path}')
    suf = path.suffix.lower()
    if suf == '.dta':
        return pd.read_stata(path, convert_categoricals=False)
    if suf == '.sav':
        import pyreadstat
        df, _ = pyreadstat.read_sav(str(path), apply_value_formats=False)
        return df
    if suf == '.parquet':
        return pd.read_parquet(path)
    if suf in ('.csv', '.txt'):
        return pd.read_csv(path, sep=sep, low_memory=False)
    if suf in ('.xlsx', '.xls'):
        return pd.read_excel(path)
    raise ValueError('Unsupported format ' + suf)


def _cat(s):
    s = s.astype('string').str.strip()
    return s.replace({'': pd.NA, 'nan': pd.NA, 'None': pd.NA})


def prepare(name, data, codebook_corrected=False):
    """Returns X, y, groups (household), psu, numeric_cols, cohort_flow (dict)."""
    data = data.copy()
    data.columns = data.columns.astype(str).str.strip()
    flow = {'raw_records': int(len(data))}
    if name == 'BDHS':
        cols = {c.upper(): c for c in data.columns}
        data = data.rename(columns={v: k for k, v in cols.items()})
        feats = [c for c in DHS_FEATURES if c in data.columns]
        flow['features_missing_in_file'] = [c for c in DHS_FEATURES if c not in data.columns]
        h_raw = numeric_from_survey(data['HW70'])
        flow['no_HW70'] = int(h_raw.isna().sum())
        for code in (9996, 9997, 9998, 9999):
            flow[f'HW70_code_{code}'] = int((h_raw == code).sum())
        h = h_raw.where(h_raw < 9990) / 100.0
        valid = h.gt(-6) & h.lt(6)
        flow['HAZ_abs_ge_6'] = int((h.notna() & ~valid).sum())
        x = data.loc[valid, feats].copy()
        num = [c for c in DHS_NUMERIC if c in feats]
        for c in num:
            x[c] = numeric_from_survey(x[c])
        if 'M19' in x:
            x.loc[x['M19'] >= 9996, 'M19'] = np.nan          # not weighed / don't know
        for c in ('V437', 'V438'):
            if c in x:
                x.loc[x[c] >= 9994, c] = np.nan             # refused / not present / other / missing
        for c in feats:
            if c not in num:
                x[c] = _cat(x[c])
        y = (h.loc[valid] < -2).astype(int)
        groups = data.loc[valid, ['V001', 'V002']].astype(str).agg('|'.join, axis=1)
        psu = data.loc[valid, 'V001'].astype(str)
    elif name == 'MICS':
        feats = list(MICS_FEATURES); num = list(MICS_NUMERIC)
        h = numeric_from_survey(data['HAZ2'])
        flow['HAZ2_blank'] = int(h.isna().sum())
        for code in (99.97, 99.98, 99.99):
            flow[f'HAZ2_code_{code}'] = int((h == code).sum())
        h = h.mask(h.isin([99.97, 99.98, 99.99]))
        valid = h.gt(-6) & h.lt(6)
        flow['HAZ_abs_ge_6'] = int((h.notna() & ~valid).sum())
        x = data.loc[valid, feats].copy()
        age = numeric_from_survey(x['UB2'])
        for c in feats:
            s = _cat(x[c])
            if c.startswith('BD'):
                s = s.mask((age >= 3) & s.isna(), '__NOT_APPLICABLE__')
                if codebook_corrected:
                    # questionnaire routing: BD4-BD9 asked only for age 0-1; BD3 only if ever breastfed
                    if c not in ('BD2', 'BD3'):
                        s = s.mask((age == 2) & s.isna(), '__NOT_APPLICABLE__')
            if c == 'IM11' and codebook_corrected:
                s = s.fillna('__ROUTED_SKIP__')                 # IM11 skipped by routing (card seen / not eligible)
            x[c] = s
        y = (h.loc[valid] < -2).astype(int)
        groups = data.loc[valid, ['PSU', 'HH1', 'HH2']].astype('string').fillna('__UNKNOWN__').agg('|'.join, axis=1)
        psu = data.loc[valid, 'PSU'].astype(str)
    elif name == 'SSGI':
        feats = list(SSGI_FEATURES); num = list(SSGI_NUMERIC)
        z = numeric_from_survey(data['P1202A'])
        flow['P1202A_counts'] = {str(k): int(v) for k, v in z.value_counts(dropna=False).items()}
        valid = z.isin([1, 2])
        x = data.loc[valid, feats].copy()
        if codebook_corrected:
            num = [c for c in num if c not in ('P902', 'P915EK2')]   # coded 1/2/8 -> categorical
        for c in feats:
            x[c] = numeric_from_survey(x[c]) if c in num else _cat(x[c])
        if codebook_corrected:
            x.loc[x['P903'] == 88, 'P903'] = np.nan                     # 88 = don't know (age)
            for c in ('P902', 'P915EK2'):
                x[c] = x[c].mask(x[c] == '8', '__DONT_KNOW__')
        y = z.loc[valid].map({1: 1, 2: 0}).astype(int)
        groups = data.loc[valid, ['PSU', 'IDRUTA']].astype(str).agg('|'.join, axis=1)
        psu = data.loc[valid, 'PSU'].astype(str)
    else:
        raise ValueError(name)
    x, y = x.reset_index(drop=True), y.reset_index(drop=True)
    groups, psu = groups.reset_index(drop=True), psu.reset_index(drop=True)
    flow.update(analysis_records=int(len(x)), positive=int(y.sum()), positive_pct=float(100 * y.mean()),
                households=int(groups.nunique()), psus=int(psu.nunique()),
                records_in_multi_record_households=int(groups.map(groups.value_counts()).gt(1).sum()))
    return x, y, groups, psu, num, flow


# --------------------------------------------------------------------------------------
# 2. Pipeline (identical to FULL notebooks, plus numeric missing indicators and class weights)
# --------------------------------------------------------------------------------------
class OutlierCapper(BaseEstimator, TransformerMixin):
    def __init__(self, columns=(), method='none', k=1.5, z=3.0):
        self.columns = columns; self.method = method; self.k = k; self.z = z

    def fit(self, X, y=None):
        self.bounds_ = {}
        for c in self.columns:
            if c not in X.columns or self.method == 'none':
                continue
            v = pd.to_numeric(X[c], errors='coerce').dropna()
            if len(v) < 15:
                continue
            if self.method == 'iqr':
                q1, q3 = v.quantile([0.25, 0.75]); d = q3 - q1
                if d > 0: self.bounds_[c] = (q1 - self.k * d, q3 + self.k * d)
            else:
                mu, sd = v.mean(), v.std(ddof=0)
                if sd > 0: self.bounds_[c] = (mu - self.z * sd, mu + self.z * sd)
        return self

    def transform(self, X):
        out = X.copy()
        for c, (lo, hi) in self.bounds_.items():
            out[c] = pd.to_numeric(out[c], errors='coerce').clip(lo, hi)
        return out


class CategoricalCaster(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        a = pd.DataFrame(X).copy()
        for col in a.columns:
            s = a[col].astype('string').str.strip()
            a[col] = s.replace({'': pd.NA}).astype(object).where(s.notna(), np.nan)
        return a.to_numpy(dtype=object)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else [], dtype=object)


class AutoTabularEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, numeric_columns=(), imputation='median', categorical_missing='category', add_indicator=False):
        self.numeric_columns = numeric_columns; self.imputation = imputation
        self.categorical_missing = categorical_missing; self.add_indicator = add_indicator

    def fit(self, X, y=None):
        self.input_columns_ = list(X.columns)
        self.numeric_ = [c for c in self.numeric_columns if c in self.input_columns_]
        self.categorical_ = [c for c in self.input_columns_ if c not in self.numeric_]
        tr = []
        if self.numeric_:
            if self.imputation == 'native':
                nt = 'passthrough'
            elif self.imputation == 'knn':
                nt = KNNImputer(n_neighbors=5, add_indicator=self.add_indicator)
            else:
                nt = SimpleImputer(strategy=self.imputation, add_indicator=self.add_indicator)
            tr.append(('num', nt, self.numeric_))
        if self.categorical_:
            imp = (SimpleImputer(strategy='most_frequent') if self.categorical_missing == 'mode'
                   else SimpleImputer(strategy='constant', fill_value='__MISSING__'))
            tr.append(('cat', Pipeline([('cast', CategoricalCaster()), ('impute', imp),
                                        ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=True))]),
                       self.categorical_))
        self.transformer_ = ColumnTransformer(tr, remainder='drop', sparse_threshold=0.9)
        self.transformer_.fit(X, y)
        return self

    def transform(self, X):
        return self.transformer_.transform(X)

    def get_feature_names_out(self, input_features=None):
        return self.transformer_.get_feature_names_out()

    def groups_for_encoded_features(self):
        names = self.get_feature_names_out()
        groups = {c: [] for c in self.input_columns_}
        for i, n in enumerate(map(str, names)):
            if n.startswith('num__'):
                col = n[5:]
                if col.startswith('missingindicator_'):
                    col = col[len('missingindicator_'):]
                if col in groups: groups[col].append(i)
            elif n.startswith('cat__'):
                m = [c for c in self.categorical_ if n.startswith('cat__' + c + '_')]
                groups[max(m, key=len)].append(i)
        return groups


class GroupedEmbeddedSelector(BaseEstimator, TransformerMixin):
    def __init__(self, numeric_columns=(), imputation='median', categorical_missing='category', add_indicator=False,
                 threshold='mean', top_fraction=0.5, n_estimators=150, seed=SEED, n_jobs=None):
        self.numeric_columns = numeric_columns; self.imputation = imputation
        self.categorical_missing = categorical_missing; self.add_indicator = add_indicator
        self.threshold = threshold; self.top_fraction = top_fraction
        self.n_estimators = n_estimators; self.seed = seed; self.n_jobs = n_jobs

    def fit(self, X, y):
        self.all_columns_ = list(X.columns)
        prep = AutoTabularEncoder(self.numeric_columns, self.imputation, self.categorical_missing, self.add_indicator)
        z = prep.fit_transform(X, y)
        temp = XGBClassifier(n_estimators=self.n_estimators, max_depth=4, learning_rate=0.07, subsample=0.85,
                             colsample_bytree=0.85, random_state=self.seed, eval_metric='logloss',
                             importance_type='gain', n_jobs=self.n_jobs or N_JOBS_XGB, tree_method='hist')
        temp.fit(z, y)
        fi = np.nan_to_num(np.asarray(temp.feature_importances_), nan=0.0)
        gi = prep.groups_for_encoded_features()
        self.importances_ = {c: float(fi[idx].sum()) if idx else 0.0 for c, idx in gi.items()}
        v = np.array([self.importances_[c] for c in self.all_columns_])
        if self.threshold == 'topk':
            chosen = np.argsort(-v, kind='stable')[:max(1, int(np.ceil(len(v) * self.top_fraction)))]
        else:
            t = float(np.mean(v)) if self.threshold == 'mean' else float(np.median(v))
            chosen = np.flatnonzero(v > t)
            if len(chosen) == 0: chosen = np.array([int(np.argmax(v))])
        self.selected_columns_ = [self.all_columns_[i] for i in chosen]
        return self

    def transform(self, X):
        return X.loc[:, self.selected_columns_].copy()


BASE_ESTIMATORS = 300


def make_model(numeric_cols, outlier_cols, *, impute='median', outlier='none', selector='none', cat_missing='category',
               add_indicator=False, class_weight=None, params=None, seed=SEED):
    """class_weight: None or float scale_pos_weight (n_neg / n_pos of the fitted training data)."""
    steps = [('outlier', OutlierCapper(columns=tuple(outlier_cols), method=outlier))]
    if selector != 'none':
        steps.append(('select', GroupedEmbeddedSelector(tuple(numeric_cols), impute, cat_missing, add_indicator,
                                                        threshold=selector, n_estimators=max(50, BASE_ESTIMATORS // 2),
                                                        seed=seed, n_jobs=N_JOBS_XGB)))
    clf = dict(n_estimators=BASE_ESTIMATORS, max_depth=4, learning_rate=0.06, subsample=0.85, colsample_bytree=0.85,
               random_state=seed, eval_metric='logloss', tree_method='hist', n_jobs=N_JOBS_XGB)
    if class_weight:
        clf['scale_pos_weight'] = float(class_weight)
    clf.update(params or {})
    steps += [('prep', AutoTabularEncoder(tuple(numeric_cols), impute, cat_missing, add_indicator)),
              ('clf', XGBClassifier(**clf))]
    return Pipeline(steps)


def group_split(X, y, groups, test_size=0.2, seed=SEED):
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    (tr, te), = gss.split(X, y, groups=groups)
    return tr, te


def inner_cv(seed=SEED, n_splits=3):
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)


# --------------------------------------------------------------------------------------
# 3. Metrics helpers
# --------------------------------------------------------------------------------------
def op_metrics(y, p, t):
    y = np.asarray(y); pred = (np.asarray(p) >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    rec = tp / (tp + fn) if tp + fn else 0.0; spec = tn / (tn + fp) if tn + fp else 0.0
    prec = tp / (tp + fp) if tp + fp else float('nan'); npv = tn / (tn + fn) if tn + fn else float('nan')
    f2 = 5 * prec * rec / (4 * prec + rec) if tp else 0.0
    return dict(threshold=float(t), tp=int(tp), fn=int(fn), fp=int(fp), tn=int(tn), recall=rec, specificity=spec,
                precision=prec, npv=npv, f1=f1_score(y, pred, zero_division=0), f2=f2,
                balanced_accuracy=(rec + spec) / 2, flagged_pct=100 * (tp + fp) / len(y),
                alerts_per_true_positive=(tp + fp) / tp if tp else float('inf'))


def calibration(y, p):
    y = np.asarray(y); p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p))
    slope = float(LogisticRegression(C=1e12, max_iter=2000).fit(lp.reshape(-1, 1), y).coef_[0, 0])
    a = 0.0
    for _ in range(60):
        q = 1 / (1 + np.exp(-(a + lp))); a += np.sum(y - q) / np.sum(q * (1 - q))
    b = pd.qcut(p, 10, labels=False, duplicates='drop')
    g = pd.DataFrame({'y': y, 'p': p, 'b': b}).groupby('b').agg(n=('y', 'size'), o=('y', 'mean'), e=('p', 'mean'))
    return dict(brier=float(brier_score_loss(y, p)), cal_intercept=float(a), cal_slope=slope,
                ece=float(np.sum(g.n * (g.o - g.e).abs()) / len(y)))


class _PeakRSS:
    """Samples the process resident set size (psutil) every 50 ms; reports the peak increase in MB."""
    def __enter__(self):
        import threading
        try:
            import psutil
            self.proc = psutil.Process()
        except Exception:
            self.proc = None
        self.base = self.peak = self.proc.memory_info().rss if self.proc else 0
        self.stop = False
        def run():
            while not self.stop and self.proc:
                self.peak = max(self.peak, self.proc.memory_info().rss); time.sleep(0.05)
        self.t = threading.Thread(target=run, daemon=True); self.t.start()
        return self
    def __exit__(self, *a):
        self.stop = True; self.t.join(timeout=1)
        self.mb = (self.peak - self.base) / 2 ** 20 if self.proc else float('nan')


def heldout_row(name, model, Xtr, ytr, Xte, yte):
    tracemalloc.start(); t0 = time.perf_counter()
    with _PeakRSS() as mem:
        model.fit(Xtr, ytr)
        fit_s = time.perf_counter() - t0
        p = model.predict_proba(Xte)[:, 1]
    peak = tracemalloc.get_traced_memory()[1] / 2 ** 20; tracemalloc.stop()
    sel = model.named_steps.get('select')
    cols = sel.selected_columns_ if sel is not None else list(Xtr.columns)
    enc = model.named_steps['prep'].transform(Xtr.loc[:, cols] if sel is not None else Xtr)
    r = dict(experiment=name, ap=average_precision_score(yte, p), roc_auc=roc_auc_score(yte, p),
             n_selected=len(cols), selected=' | '.join(cols), encoded_columns=int(enc.shape[1]),
             fit_seconds=fit_s, peak_python_mem_mb=peak, peak_rss_increase_mb=mem.mb,
             encoded_nnz_train=int(enc.nnz) if hasattr(enc, 'nnz') else int(np.count_nonzero(enc)), **calibration(yte, p))
    r.update({f'default_{k}': v for k, v in op_metrics(yte, p, 0.5).items() if k != 'threshold'})
    return r, p


def corrected_ci(diffs, n_train, n_test, alpha=0.05):
    """Nadeau & Bengio (2003) corrected resampled t interval for the mean of k=R*K fold differences."""
    from scipy import stats
    d = np.asarray(diffs, float); k = len(d)
    if k < 2: return [float('nan')] * 2, float('nan')
    var = np.var(d, ddof=1) * (1 / k + n_test / n_train)
    se = np.sqrt(var); t = stats.t.ppf(1 - alpha / 2, k - 1)
    m = d.mean()
    p = 2 * (1 - stats.t.cdf(abs(m) / se, k - 1)) if se > 0 else float('nan')
    return [float(m - t * se), float(m + t * se)], float(p)


def cluster_bootstrap(y, probs: dict, groups, B=2000, seed=2026):
    rng = np.random.default_rng(seed)
    y = np.asarray(y); codes, uniq = pd.factorize(np.asarray(groups)); G = len(uniq)
    order = np.argsort(codes, kind='stable'); counts = np.bincount(codes, minlength=G)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    names = list(probs); P = np.column_stack([np.asarray(probs[n]) for n in names])
    ap = np.empty((B, len(names)))
    for b in range(B):
        pick = rng.integers(0, G, G); c = counts[pick]; s = starts[pick]
        idx = order[np.arange(c.sum()) + np.repeat(s - np.r_[0, np.cumsum(c)[:-1]], c)]
        for j in range(len(names)):
            ap[b, j] = average_precision_score(y[idx], P[idx, j])
    return names, ap


# --------------------------------------------------------------------------------------
# 4. Analyses
# --------------------------------------------------------------------------------------
PREPROCESS = {
    'E0_baseline_median': dict(impute='median', outlier='none', cat_missing='category'),
    'E0_native_missing': dict(impute='native', outlier='none', cat_missing='category'),
    'E1_mean': dict(impute='mean', outlier='none', cat_missing='category'),
    'E3_iqr': dict(impute='median', outlier='iqr', cat_missing='category'),
    'E4_zscore': dict(impute='mean', outlier='zscore', cat_missing='category'),
}
PREPROCESS_ALLCAT = {'E0_baseline_median': dict(impute='median', outlier='none', cat_missing='category'),
                     'E1_categorical_mode': dict(impute='median', outlier='none', cat_missing='mode')}
PARAM_SPACE = {'clf__max_depth': [3, 4, 5, 6], 'clf__learning_rate': [0.03, 0.05, 0.08, 0.12],
               'clf__n_estimators': [100, 200, 300], 'clf__subsample': [0.7, 0.85, 1.0],
               'clf__colsample_bytree': [0.7, 0.85, 1.0], 'clf__min_child_weight': [1, 3, 5]}


def cv_ap(est, X, y, g, seed=SEED):
    from sklearn.model_selection import cross_val_score
    v = cross_val_score(est, X, y, groups=g, scoring='average_precision', cv=inner_cv(seed), error_score='raise')
    return float(np.mean(v)), float(np.std(v)), list(map(float, v))


def ga_tune(est, X, y, g, budget=12, population=6, seed=SEED):
    """Same discrete GA as the FULL notebooks (fitness = grouped 3-fold CV AP)."""
    rng = np.random.default_rng(seed); names = list(PARAM_SPACE); ch = [PARAM_SPACE[k] for k in names]
    cache = {}
    def rnd(): return tuple(int(rng.integers(len(c))) for c in ch)
    def fit(gn):
        if gn not in cache:
            cache[gn] = cv_ap(clone(est).set_params(**{k: ch[i][gn[i]] for i, k in enumerate(names)}), X, y, g)[0]
        return cache[gn]
    pop = [rnd() for _ in range(population)]
    while len(cache) < budget:
        for gn in pop:
            if len(cache) >= budget: break
            fit(gn)
        elites = sorted(cache, key=cache.get, reverse=True)[:2]
        new = list(elites)
        while len(new) < population:
            a, b = (max([pop[int(i)] for i in rng.choice(len(pop), 3, replace=False)], key=lambda z: cache.get(z, -1)) for _ in range(2))
            kid = [a[i] if rng.random() < 0.5 else b[i] for i in range(len(names))]
            kid = [int(rng.integers(len(ch[i]))) if rng.random() < 0.25 else kid[i] for i in range(len(names))]
            new.append(tuple(kid))
        if all(gn in cache for gn in new):
            new[-1] = rnd()
        pop = new
    best = max(cache, key=cache.get)
    return {k: ch[i][best[i]] for i, k in enumerate(names)}


def full_ablation(name, X, y, groups, num, out, tune=True, n_evals=12):
    """E0-E8 exactly as in the FULL notebooks, on the household-grouped hold-out split."""
    outl = [c for c in OUTLIER_ELIGIBLE[name] if c in X.columns]
    tr, te = group_split(X, y, groups)
    Xtr, Xte, ytr, yte, gtr = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te], groups.iloc[tr]
    cands = PREPROCESS if num else PREPROCESS_ALLCAT
    cvp = []
    for k, cfg in cands.items():
        m, s, f = cv_ap(make_model(num, outl, **cfg), Xtr, ytr, gtr)
        cvp.append(dict(experiment=k, cv_ap=m, cv_sd=s, folds=f))
    cvp = pd.DataFrame(cvp).sort_values('cv_ap', ascending=False); cvp.to_csv(out / 'cv_preprocessing.csv', index=False)
    best = cvp.iloc[0].experiment; best_cfg = cands[best]
    cvs = []
    for k, sel in [('E6_fixed_embedded_mean', 'mean'), ('E7_adaptive_median', 'median'), ('E7_adaptive_topk', 'topk')]:
        m, s, f = cv_ap(make_model(num, outl, selector=sel, **best_cfg), Xtr, ytr, gtr)
        cvs.append(dict(experiment=k, selector=sel, cv_ap=m, cv_sd=s, folds=f))
    cvs = pd.DataFrame(cvs).sort_values('cv_ap', ascending=False); cvs.to_csv(out / 'cv_feature_selection.csv', index=False)
    chosen = cvs.iloc[0].selector
    configs = {**{k: dict(cfg) for k, cfg in cands.items()},
               'E5_adaptive_preprocessing': dict(best_cfg),
               'E6_fixed_embedded': dict(best_cfg, selector='mean'),
               'E7_adaptive_embedded': dict(best_cfg, selector=chosen)}
    rows, probs = [], {}
    for k, cfg in configs.items():
        r, p = heldout_row(k, make_model(num, outl, **cfg), Xtr, ytr, Xte, yte); rows.append(r); probs[k] = p
    if tune:
        base = make_model(num, outl, selector=chosen, **best_cfg)
        t0 = time.perf_counter()
        rs = RandomizedSearchCV(base, PARAM_SPACE, n_iter=n_evals, scoring='average_precision', cv=inner_cv(),
                                random_state=SEED, refit=False, error_score='raise').fit(Xtr, ytr, groups=gtr)
        r, p = heldout_row('E8_random', clone(base).set_params(**rs.best_params_), Xtr, ytr, Xte, yte)
        r['optimization_seconds'] = time.perf_counter() - t0; r['best_params'] = json.dumps(rs.best_params_)
        rows.append(r); probs['E8_random'] = p
        t0 = time.perf_counter(); bp = ga_tune(base, Xtr, ytr, gtr, budget=n_evals)
        r, p = heldout_row('E8_ga', clone(base).set_params(**bp), Xtr, ytr, Xte, yte)
        r['optimization_seconds'] = time.perf_counter() - t0; r['best_params'] = json.dumps(bp)
        rows.append(r); probs['E8_ga'] = p
    prior = float(ytr.mean())
    probs['DUMMY_prior'] = np.full(len(yte), prior)
    rows.append(dict(experiment='DUMMY_prior', ap=average_precision_score(yte, probs['DUMMY_prior']), roc_auc=0.5,
                     n_selected=0, brier=float(brier_score_loss(yte, probs['DUMMY_prior'])),
                     **{f'default_{k}': v for k, v in op_metrics(yte, probs['DUMMY_prior'], 0.5).items() if k != 'threshold'}))
    res = pd.DataFrame(rows); res.to_csv(out / 'heldout_ablation_results.csv', index=False)
    pf = pd.DataFrame({'y_test': yte.to_numpy(), 'group': groups.iloc[te].to_numpy(), **probs}); pf.to_csv(out / 'heldout_probabilities.csv', index=False)
    return dict(tr=tr, te=te, best_pre=best, best_cfg=best_cfg, chosen_selector=chosen, outlier_cols=outl)


def fold_stability(X, y, g, num, outl, best_cfg, selector, seed=SEED):
    sets = []
    for tr, va in inner_cv(seed).split(X, y, g):
        m = make_model(num, outl, selector=selector, **best_cfg)
        m.fit(X.iloc[tr], y.iloc[tr])
        sets.append(sorted(m.named_steps['select'].selected_columns_))
    pairs = {f'fold{a + 1}-fold{b + 1}': len(set(sets[a]) & set(sets[b])) / len(set(sets[a]) | set(sets[b]))
             for a, b in combinations(range(len(sets)), 2)}
    freq = {c: sum(c in s for s in sets) / len(sets) for c in X.columns}
    return dict(fold_sets=sets, pairwise_jaccard=pairs, mean_jaccard=float(np.mean(list(pairs.values()))), frequency=freq)


def oof_threshold_table(model, X, y, g, seed=SEED):
    p = cross_val_predict(model, X, y, groups=g, cv=inner_cv(seed), method='predict_proba')[:, 1]
    rows = [op_metrics(y, p, t) for t in np.round(np.arange(0.05, 0.8001, 0.01), 2)]
    return pd.DataFrame(rows), p


def choose_thresholds(tab, prev):
    rules = {'default_0.50': 0.5}
    rules['max_F2'] = float(tab.sort_values(['f2', 'threshold'], ascending=[False, False]).iloc[0].threshold)
    for s in (0.80, 0.90):
        ok = tab[tab.specificity >= s]
        rules[f'max_recall_spec>={s:.2f}'] = float(ok.sort_values(['recall', 'threshold'], ascending=[False, True]).iloc[0].threshold) if len(ok) else np.nan
    floor = round(2 * prev, 3); ok = tab[tab.precision >= floor]
    rules[f'max_recall_precision>={floor}'] = float(ok.sort_values(['recall', 'threshold'], ascending=[False, True]).iloc[0].threshold) if len(ok) else np.nan
    return rules


def extra_configs(name, num, best_cfg, chosen, spw):
    """Comparators added for the revision (all evaluated with the same split / folds)."""
    c = {'E0_baseline_median': dict(impute='median', outlier='none', cat_missing='category'),
         'E5_adaptive_preprocessing': dict(best_cfg),
         'E6_fixed_embedded': dict(best_cfg, selector='mean'),
         'E7_adaptive_embedded': dict(best_cfg, selector=chosen),
         'E0_cost_sensitive': dict(impute='median', outlier='none', cat_missing='category', class_weight=spw),
         'E7_cost_sensitive': dict(best_cfg, selector=chosen, class_weight=spw),
         'E0_mode_no_missing_category': dict(impute='median', outlier='none', cat_missing='mode')}
    if num:
        c['E0_numeric_missing_indicators'] = dict(impute='median', outlier='none', cat_missing='category', add_indicator=True)
    return c


def repeated_cv(X, y, g, num, outl, configs, repeats=5, seeds_start=100):
    rows = []
    for r in range(repeats):
        cv = inner_cv(seeds_start + r)
        for f, (tr, va) in enumerate(cv.split(X, y, g)):
            Xtr, ytr, Xva, yva = X.iloc[tr], y.iloc[tr], X.iloc[va], y.iloc[va]
            for k, cfg in configs.items():
                cfg = dict(cfg)
                if cfg.get('class_weight'):
                    cfg['class_weight'] = float((ytr == 0).sum() / (ytr == 1).sum())
                t0 = time.perf_counter()
                m = make_model(num, outl, **cfg).fit(Xtr, ytr)
                p = m.predict_proba(Xva)[:, 1]
                sel = m.named_steps.get('select')
                rows.append(dict(repeat=r, fold=f, config=k, ap=average_precision_score(yva, p),
                                 roc_auc=roc_auc_score(yva, p), prevalence=float(yva.mean()),
                                 n_selected=len(sel.selected_columns_) if sel is not None else X.shape[1],
                                 selected=' | '.join(sel.selected_columns_) if sel is not None else '',
                                 fit_seconds=time.perf_counter() - t0, n_train=len(tr), n_valid=len(va),
                                 **{f'r50_{kk}': vv for kk, vv in op_metrics(yva, p, 0.5).items() if kk in ('recall', 'specificity', 'precision')}))
            print(f'  repeat {r + 1}/{repeats} fold {f + 1} done', flush=True)
    return pd.DataFrame(rows)


def nested_threshold_eval(X, y, g, num, outl, cfg, repeats=1, seeds_start=200):
    """Threshold chosen by inner OOF inside each outer training fold, applied to the outer fold."""
    rows = []
    for r in range(repeats):
        for f, (tr, va) in enumerate(inner_cv(seeds_start + r).split(X, y, g)):
            Xtr, ytr, gtr = X.iloc[tr], y.iloc[tr], g.iloc[tr]
            tab, _ = oof_threshold_table(make_model(num, outl, **cfg), Xtr, ytr, gtr, seed=seeds_start + r)
            rules = choose_thresholds(tab, float(ytr.mean()))
            p = make_model(num, outl, **cfg).fit(Xtr, ytr).predict_proba(X.iloc[va])[:, 1]
            for rule, t in rules.items():
                if np.isnan(t): continue
                rows.append(dict(repeat=r, fold=f, rule=rule, **op_metrics(y.iloc[va], p, t)))
    return pd.DataFrame(rows)


def summarize_repeated(df, n_train_total):
    out = {}
    for k, d in df.groupby('config'):
        out[k] = dict(ap_mean=d.ap.mean(), ap_sd=d.ap.std(ddof=1), roc_mean=d.roc_auc.mean(), roc_sd=d.roc_auc.std(ddof=1),
                      lift_mean=(d.ap / d.prevalence).mean(), recall50_mean=d.r50_recall.mean(),
                      fit_seconds_mean=d.fit_seconds.mean(), n_selected_mean=d.n_selected.mean())
    piv = df.pivot_table(index=['repeat', 'fold'], columns='config', values='ap')
    ntr = df.n_train.mean(); nva = df.n_valid.mean()
    comps = [('E7_adaptive_embedded', 'E0_baseline_median'), ('E7_adaptive_embedded', 'E6_fixed_embedded'),
             ('E5_adaptive_preprocessing', 'E0_baseline_median'), ('E0_cost_sensitive', 'E0_baseline_median'),
             ('E7_cost_sensitive', 'E7_adaptive_embedded'), ('E0_mode_no_missing_category', 'E0_baseline_median'),
             ('E0_numeric_missing_indicators', 'E0_baseline_median'), ('E0_codebook_corrected', 'E0_baseline_median')]
    diffs = {}
    for a, b in comps:
        if a in piv and b in piv:
            d = (piv[a] - piv[b]).to_numpy()
            ci, p = corrected_ci(d, ntr, nva)
            diffs[f'{a} - {b}'] = dict(mean=float(d.mean()), sd=float(d.std(ddof=1)), ci95=ci, p=p,
                                       wins=int((d > 0).sum()), k=int(len(d)))
    return out, diffs


def run_dataset(name, data_path, out_root, *, rerun_full=False, existing_dir=None, repeats=5, nested_repeats=1,
                tune=True, n_evals=12, bootstrap_B=2000, sep=';'):
    """Main entry point. For BDHS rerun_full=True (new dataset). For MICS/SSGI set existing_dir to the FULL
    output folder so that the CV-selected preprocessing and selector are reused."""
    out = Path(out_root) / name; out.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    data = read_survey(data_path, sep=sep)
    X, y, groups, psu, num, flow = prepare(name, data)
    json.dump(flow, open(out / 'cohort_flow.json', 'w'), indent=1)
    print(name, 'cohort:', flow, flush=True)
    outl = [c for c in OUTLIER_ELIGIBLE[name] if c in X.columns]
    if rerun_full:
        info = full_ablation(name, X, y, groups, num, out, tune=tune, n_evals=n_evals)
        tr, te, best_cfg, chosen = info['tr'], info['te'], info['best_cfg'], info['chosen_selector']
        best_pre = info['best_pre']
    else:
        man = json.load(open(Path(existing_dir) / 'experiment_manifest.json'))
        best_pre = man['cv_preprocessing_selected']; chosen = man['feature_selector_selected']
        allc = {**PREPROCESS, **PREPROCESS_ALLCAT}
        best_cfg = allc[best_pre]
        tr, te = group_split(X, y, groups)
        old = pd.read_csv(Path(existing_dir) / 'heldout_probabilities.csv', usecols=['y_test'])
        assert np.array_equal(old.y_test.to_numpy(), y.iloc[te].to_numpy()), 'Split differs from the FULL run!'
    Xtr, Xte, ytr, yte, gtr, gte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te], groups.iloc[tr], groups.iloc[te]
    pd.DataFrame({'row_index': np.r_[tr, te], 'partition': ['train'] * len(tr) + ['test'] * len(te),
                  'household_id': np.r_[gtr.to_numpy(), gte.to_numpy()],
                  'psu': np.r_[psu.iloc[tr].to_numpy(), psu.iloc[te].to_numpy()]}).to_csv(out / 'split_ids.csv', index=False)
    spw = float((ytr == 0).sum() / (ytr == 1).sum())
    # (a) fold-level stability
    stab = {lab: fold_stability(Xtr, ytr, gtr, num, outl, best_cfg, sel)
            for lab, sel in [('E6_fixed_embedded', 'mean'), ('E7_adaptive_embedded', chosen)]}
    json.dump(stab, open(out / 'fold_stability.json', 'w'), indent=1)
    # (b) hold-out comparators
    configs = extra_configs(name, num, best_cfg, chosen, spw)
    if name in ('SSGI', 'MICS'):
        Xc, yc, gc, _, numc, _ = prepare(name, data, codebook_corrected=True)
        configs_cb = {'E0_codebook_corrected': dict(impute='median', outlier='none', cat_missing='category')}
    else:
        Xc = None
    rows, probs = [], {}
    for k, cfg in configs.items():
        r, p = heldout_row(k, make_model(num, outl, **cfg), Xtr, ytr, Xte, yte); rows.append(r); probs[k] = p
    if Xc is not None:
        r, p = heldout_row('E0_codebook_corrected', make_model(numc, [c for c in outl if c in numc], **configs_cb['E0_codebook_corrected']),
                           Xc.iloc[tr], yc.iloc[tr], Xc.iloc[te], yc.iloc[te]); rows.append(r); probs['E0_codebook_corrected'] = p
    ho = pd.DataFrame(rows); ho['prevalence_test'] = float(yte.mean()); ho['lift'] = ho.ap / yte.mean()
    # (c) household-cluster bootstrap
    names, apb = cluster_bootstrap(yte.to_numpy(), probs, gte.to_numpy(), B=bootstrap_B)
    ho['ap_ci_low'] = [np.percentile(apb[:, names.index(n)], 2.5) for n in ho.experiment]
    ho['ap_ci_high'] = [np.percentile(apb[:, names.index(n)], 97.5) for n in ho.experiment]
    pairs = {}
    for a, b in [('E7_adaptive_embedded', 'E0_baseline_median'), ('E7_adaptive_embedded', 'E6_fixed_embedded'),
                 ('E6_fixed_embedded', 'E0_baseline_median'), ('E5_adaptive_preprocessing', 'E0_baseline_median'),
                 ('E0_cost_sensitive', 'E0_baseline_median'), ('E7_cost_sensitive', 'E7_adaptive_embedded'),
                 ('E0_mode_no_missing_category', 'E0_baseline_median'), ('E0_numeric_missing_indicators', 'E0_baseline_median'),
                 ('E0_codebook_corrected', 'E0_baseline_median')]:
        if a in names and b in names:
            d = apb[:, names.index(a)] - apb[:, names.index(b)]
            pairs[f'{a} - {b}'] = dict(delta=float(average_precision_score(yte, probs[a]) - average_precision_score(yte, probs[b])),
                                       ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                                       p_two_sided=float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))))
    ho.to_csv(out / 'heldout_revision_comparators.csv', index=False)
    pd.DataFrame({'y_test': yte.to_numpy(), 'household_id': gte.to_numpy(), **probs}).to_csv(out / 'heldout_revision_probabilities.csv', index=False)
    # (d) operating points: OOF thresholds on the training partition (E7), applied once to hold-out
    cfg7 = dict(best_cfg, selector=chosen)
    tab, _ = oof_threshold_table(make_model(num, outl, **cfg7), Xtr, ytr, gtr)
    tab.to_csv(out / 'oof_threshold_table_E7.csv', index=False)
    rules = choose_thresholds(tab, float(ytr.mean()))
    ops = {k: (op_metrics(yte, probs['E7_adaptive_embedded'], t) if not np.isnan(t) else None) for k, t in rules.items()}
    json.dump(ops, open(out / 'operating_points_E7_heldout.json', 'w'), indent=1, default=float)
    nested = nested_threshold_eval(Xtr, ytr, gtr, num, outl, cfg7, repeats=nested_repeats)
    nested.to_csv(out / 'nested_threshold_eval_E7.csv', index=False)
    # (e) repeated grouped CV on the training partition
    rcv_cfg = dict(configs)
    rcv = repeated_cv(Xtr, ytr, gtr, num, outl, rcv_cfg, repeats=repeats)
    if Xc is not None:
        rcb = repeated_cv(Xc.iloc[tr], yc.iloc[tr], gc.iloc[tr], numc, [c for c in outl if c in numc], configs_cb, repeats=repeats)
        rcv = pd.concat([rcv, rcb], ignore_index=True)
    rcv.to_csv(out / 'repeated_grouped_cv.csv', index=False)
    rsum, rdiff = summarize_repeated(rcv, len(tr))
    # (f) PSU-grouped sensitivity split
    tr2, te2 = group_split(X, y, psu)
    sens = {}
    for k in ('E0_baseline_median', 'E7_adaptive_embedded'):
        m = make_model(num, outl, **configs[k]).fit(X.iloc[tr2], y.iloc[tr2]); p = m.predict_proba(X.iloc[te2])[:, 1]
        sens[k] = dict(ap=average_precision_score(y.iloc[te2], p), roc=roc_auc_score(y.iloc[te2], p), n_test=int(len(te2)),
                       prevalence=float(y.iloc[te2].mean()))
    import sklearn, xgboost
    try:
        import psutil; ram = round(psutil.virtual_memory().total / 2 ** 30, 1)
    except Exception:
        ram = None
    manifest = dict(dataset=name, data_file=str(data_path), seed=SEED, split='GroupShuffleSplit(test_size=0.2) by household',
                    inner_cv='StratifiedGroupKFold(n_splits=3, shuffle=True) by household',
                    n_train=int(len(tr)), n_test=int(len(te)), prevalence_train=float(ytr.mean()), prevalence_test=float(yte.mean()),
                    best_preprocessing=best_pre, chosen_selector=chosen, scale_pos_weight=spw, repeats=repeats,
                    threshold_rules=rules, cohort_flow=flow,
                    libraries=dict(python=sys.version.split()[0], pandas=pd.__version__, numpy=np.__version__,
                                   sklearn=sklearn.__version__, xgboost=xgboost.__version__),
                    hardware=dict(platform=platform.platform(), processor=platform.processor(), cpu_count=os.cpu_count(), ram_gb=ram),
                    total_seconds=time.perf_counter() - t_start)
    paper = dict(manifest=manifest, heldout=ho.to_dict('records'), paired_bootstrap=pairs, operating_points=ops,
                 nested_threshold=nested.groupby('rule')[['recall', 'specificity', 'precision', 'flagged_pct', 'alerts_per_true_positive']].mean().to_dict('index'),
                 stability={k: {kk: vv for kk, vv in v.items() if kk != 'frequency'} | {'frequency': v['frequency']} for k, v in stab.items()},
                 repeated_cv_summary=rsum, repeated_cv_differences=rdiff, psu_split_sensitivity=sens)
    json.dump(paper, open(out / 'paper_numbers_revision.json', 'w'), indent=1, default=float)
    json.dump(manifest, open(out / 'manifest_revision.json', 'w'), indent=1, default=float)
    print('DONE', name, 'in', round(manifest['total_seconds'] / 60, 1), 'min ->', out.resolve(), flush=True)
    return paper
