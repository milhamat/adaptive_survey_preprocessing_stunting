"""Needs the raw data in data/ and the record-level heldout_probabilities.csv produced by notebooks 01-02.

Reconstruct the MICS and SSGI held-out splits used in the FULL notebooks and save
group IDs for the test rows, so that cluster (household) bootstrap can be run on the
saved held-out probabilities. Logic copied from the FULL notebooks."""
import sys, json
import numpy as np, pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from pathlib import Path as _P
ROOT = str(_P(__file__).resolve().parents[1]) + '/'
OUT = ROOT + 'results/paper_numbers/'
RES = ROOT + 'results/full_runs/'
SEED = 42


def numeric_from_survey(s):
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors='coerce').astype('float64')
    z = s.astype('string').str.strip().str.replace(',', '.', regex=False)
    z = z.replace({'': pd.NA, 'nan': pd.NA, 'None': pd.NA})
    return pd.to_numeric(z, errors='coerce').astype('float64')


def split_idx(n, group):
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    (tr, te), = gss.split(np.zeros(n), np.zeros(n), groups=group)
    return tr, te


def mics():
    d = pd.read_csv(ROOT + 'data/mics/ch.csv', sep=';', low_memory=False)
    d.columns = d.columns.astype(str).str.strip()
    h = numeric_from_survey(d['HAZ2'])
    flow = {'raw': len(d), 'haz_blank': int(h.isna().sum())}
    for code in (99.97, 99.98, 99.99):
        flow[f'code_{code}'] = int((h == code).sum())
    h = h.mask(h.isin([99.97, 99.98, 99.99]))
    valid = h.gt(-6) & h.lt(6)
    flow['abs_ge_6'] = int((h.notna() & ~valid).sum())
    flow['analysis'] = int(valid.sum())
    y = (h.loc[valid] < -2).astype(int).reset_index(drop=True)
    g = d.loc[valid, ['PSU', 'HH1', 'HH2']].astype('string').fillna('__UNKNOWN__').agg('|'.join, axis=1).reset_index(drop=True)
    psu = d.loc[valid, 'PSU'].astype(str).reset_index(drop=True)
    tr, te = split_idx(len(y), g)
    flow.update(n_groups=int(g.nunique()), n_psu=int(psu.nunique()), train=len(tr), test=len(te),
                train_groups=int(g.iloc[tr].nunique()), test_groups=int(g.iloc[te].nunique()),
                multi_child_households=int((g.value_counts() > 1).sum()),
                rows_in_multi_child_households=int(g.map(g.value_counts()).gt(1).sum()),
                psu_overlap_train_test=int(len(set(psu.iloc[tr]) & set(psu.iloc[te]))))
    hp = pd.read_csv(RES + 'mics2022_FULL/heldout_probabilities.csv')
    ok = np.array_equal(hp['y_test'].to_numpy(), y.iloc[te].to_numpy())
    flow['split_matches_saved_y_test'] = bool(ok)
    pd.DataFrame({'group': g.iloc[te].values, 'psu': psu.iloc[te].values, 'y': y.iloc[te].values}).to_csv(OUT + 'mics_test_groups.csv', index=False)
    pd.DataFrame({'row': np.r_[tr, te], 'partition': ['train'] * len(tr) + ['test'] * len(te),
                  'group_id': np.r_[g.iloc[tr].values, g.iloc[te].values]}).to_csv(OUT + 'mics_split_ids.csv', index=False)
    # age distribution for the codebook table
    age = numeric_from_survey(d.loc[valid, 'UB2']).reset_index(drop=True)
    flow['age_counts'] = {str(int(k)) if pd.notna(k) else 'NA': int(v) for k, v in age.value_counts(dropna=False).sort_index().items()}
    return flow


def ssgi():
    d = pd.read_csv(ROOT + 'data/ssgi/SSGI24.csv', sep=';', low_memory=False)
    d.columns = d.columns.astype(str).str.strip()
    z = numeric_from_survey(d['P1202A'])
    flow = {'raw': len(d), 'P1202A_counts': {str(k): int(v) for k, v in z.value_counts(dropna=False).items()}}
    valid = z.isin([1, 2])
    flow['analysis'] = int(valid.sum())
    y = z.loc[valid].map({1: 1, 2: 0}).astype(int).reset_index(drop=True)
    g = d.loc[valid, ['PSU', 'IDRUTA']].astype(str).agg('|'.join, axis=1).reset_index(drop=True)
    psu = d.loc[valid, 'PSU'].astype(str).reset_index(drop=True)
    tr, te = split_idx(len(y), g)
    vc = g.value_counts()
    flow.update(n_groups=int(g.nunique()), n_psu=int(psu.nunique()), train=len(tr), test=len(te),
                train_groups=int(g.iloc[tr].nunique()), test_groups=int(g.iloc[te].nunique()),
                multi_record_households=int((vc > 1).sum()),
                rows_in_multi_record_households=int(g.map(vc).gt(1).sum()),
                max_records_per_household=int(vc.max()),
                psu_overlap_train_test=int(len(set(psu.iloc[tr]) & set(psu.iloc[te]))),
                idart_unique=int(d.loc[valid, 'IDART'].nunique()),
                idruta_unique=int(d.loc[valid, 'IDRUTA'].nunique()))
    # label concordance within households
    lab = pd.DataFrame({'g': g, 'y': y}).groupby('g')['y'].nunique()
    flow['households_with_discordant_labels'] = int((lab > 1).sum())
    hp = pd.read_csv(RES + 'ssgi_FULL/heldout_probabilities.csv', usecols=['y_test'])
    ok = np.array_equal(hp['y_test'].to_numpy(), y.iloc[te].to_numpy())
    flow['split_matches_saved_y_test'] = bool(ok)
    pd.DataFrame({'group': g.iloc[te].values, 'psu': psu.iloc[te].values, 'y': y.iloc[te].values}).to_csv(OUT + 'ssgi_test_groups.csv', index=False)
    pd.DataFrame({'row': np.r_[tr, te], 'partition': ['train'] * len(tr) + ['test'] * len(te),
                  'group_id': np.r_[g.iloc[tr].values, g.iloc[te].values]}).to_csv(OUT + 'ssgi_split_ids.csv', index=False)
    return flow


if __name__ == '__main__':
    res = {'MICS': mics(), 'SSGI': ssgi()}
    json.dump(res, open(OUT + 'recon_summary.json', 'w'), indent=1)
    print(json.dumps(res, indent=1))
