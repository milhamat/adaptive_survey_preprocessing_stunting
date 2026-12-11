"""SSGI figures (Figure 2, Figures S1-S2). Figure 2 needs results/full_runs/ssgi_FULL/heldout_probabilities.csv (record level; notebook 02)."""
import json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score

from pathlib import Path as _P
ROOT = str(_P(__file__).resolve().parents[1]) + '/'
OUT = ROOT + 'figures/'
RES = ROOT + 'results/full_runs/'
R = json.load(open(ROOT + 'results/paper_numbers/revision_numbers.json'))
BLUE, ORANGE, GRAY, INK, INK2 = '#257de0', '#f47230', '#9c9c9c', '#191919', '#555555'
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#bbbbbb', 'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK})

# ------------------------------------------------------------------ Figure 2: SSGI AP with CI and recall
s = R['SSGI']['models']
order = ['E0_baseline_median', 'E0_native_missing', 'E1_mean', 'E3_iqr', 'E4_zscore', 'E5_adaptive_preprocessing',
         'E6_fixed_embedded', 'E7_adaptive_embedded', 'E8_random', 'E8_ga']
labels = ['E0 median', 'E0 native missing', 'E1 mean', 'E3 IQR', 'E4 z-score', 'E5 adaptive preproc.',
          'E6 fixed embedded', 'E7 adaptive embedded', 'E8 random search', 'E8 genetic algorithm']
res = pd.read_csv(RES + 'ssgi_FULL/heldout_ablation_results.csv').set_index('experiment')
ap = np.array([s[m]['ap'] for m in order]); lo = np.array([s[m]['ap_ci'][0] for m in order]); hi = np.array([s[m]['ap_ci'][1] for m in order])
rec = np.array([res.loc[m, 'recall_positive'] for m in order])
prev = R['SSGI']['prevalence_test']
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True, gridspec_kw={'width_ratios': [1.25, 1]})
y = np.arange(len(order))[::-1]
cols = [ORANGE if m in ('E6_fixed_embedded', 'E7_adaptive_embedded') else BLUE for m in order]
axes[0].barh(y, ap, color=cols, height=0.62)
axes[0].errorbar(ap, y, xerr=[ap - lo, hi - ap], fmt='none', ecolor=INK, elinewidth=0.8, capsize=2)
axes[0].axvline(prev, color=GRAY, ls='--', lw=0.9)
axes[0].text(prev + 0.003, len(order) - 0.45, f'no-skill = {prev:.3f}', fontsize=7, color=INK2)
for yi, v in zip(y, ap):
    axes[0].text(v + 0.012, yi, f'{v:.3f}', va='center', fontsize=7, color=INK)
axes[0].set_xlim(0, 0.26); axes[0].set_yticks(y); axes[0].set_yticklabels(labels)
axes[0].set_xlabel('Average precision (95% household-cluster bootstrap CI)')
axes[0].set_title('(a) Ranking performance', loc='left', fontsize=9, fontweight='bold')
axes[1].barh(y, rec * 100, color=cols, height=0.62)
for yi, v in zip(y, rec):
    axes[1].text(v * 100 + 0.01, yi, f'{v * 100:.2f}%', va='center', fontsize=7, color=INK)
axes[1].set_xlim(0, 0.75); axes[1].set_xlabel('Recall at threshold 0.50 (%)')
axes[1].set_title('(b) Default-threshold recall', loc='left', fontsize=9, fontweight='bold')
fig.tight_layout()
fig.savefig(OUT + 'FigureS1_ssgi_ap_recall.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)

# ------------------------------------------------------------------ Figure 3: SSGI confusion matrices at three thresholds
ops = R['SSGI']['operating_points_E7']
panels = [('default_0.50', 'Default threshold 0.50'), ('oof_max_F2', 'OOF max-F2 threshold 0.08'),
          ('oof_maxRecall_spec>=0.90', 'OOF specificity ≥ 0.90: threshold 0.16')]
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
for ax, (k, t) in zip(axes, panels):
    o = ops[k]
    M = np.array([[o['tn'], o['fp']], [o['fn'], o['tp']]])
    ax.imshow(M / M.sum(axis=1, keepdims=True), cmap='Blues', vmin=0, vmax=1.15)
    for i in range(2):
        for j in range(2):
            frac = M[i, j] / M[i].sum()
            ax.text(j, i, f'{M[i, j]:,}\n({frac * 100:.1f}%)', ha='center', va='center', fontsize=7.5,
                    color='white' if frac > 0.6 else INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['Pred. not at risk', 'Pred. at risk'], fontsize=7)
    ax.set_yticks([0, 1]); ax.set_yticklabels(['Reported\nnot at risk', 'Reported\nat risk'], fontsize=7)
    ax.set_title(t, fontsize=7.8)
    ax.text(0.5, -0.22, f"recall {o['recall']:.3f} · precision {o['precision']:.3f}\nflagged {o['flagged_pct']:.2f}% · alerts/TP {o['alerts_per_true_positive']:.2f}",
            transform=ax.transAxes, ha='center', va='top', fontsize=6.8, color=INK2)
    for sp in ax.spines.values(): sp.set_visible(False)
fig.tight_layout()
fig.savefig(OUT + 'FigureS2_ssgi_confusion.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)

# ------------------------------------------------------------------ Figure 4: SSGI PR curves
hp = pd.read_csv(RES + 'ssgi_FULL/heldout_probabilities.csv', usecols=['y_test', 'E0_baseline_median', 'E7_adaptive_embedded'])
fig, ax = plt.subplots(figsize=(5.2, 3.4))
for m, c, lab in [('E0_baseline_median', BLUE, 'E0 median baseline'), ('E7_adaptive_embedded', ORANGE, 'E7 adaptive embedded')]:
    p, r, _ = precision_recall_curve(hp.y_test, hp[m])
    ax.step(r, p, where='post', color=c, lw=1.6, label=f"{lab} (AP {s[m]['ap']:.3f}, 95% CI {s[m]['ap_ci'][0]:.3f}–{s[m]['ap_ci'][1]:.3f})")
ax.axhline(prev, color=GRAY, ls='--', lw=0.9, label=f'No-skill (prevalence {prev:.3f})')
mk = {'oof_max_F2': ('o', 'max F2'), 'oof_maxRecall_spec>=0.80': ('s', 'spec ≥ 0.80'), 'oof_maxRecall_spec>=0.90': ('^', 'spec ≥ 0.90')}
for k, (sym, lab) in mk.items():
    o = ops[k]
    ax.plot(o['recall'], o['precision'], sym, color=INK, ms=5, mfc='white', mew=1.1)
    ax.annotate(f"{lab}\n(t = {o['threshold']:.2f})", (o['recall'], o['precision']), textcoords='offset points',
                xytext=(6, 6), fontsize=6.8, color=INK2)
ax.set_xlim(0, 1); ax.set_ylim(0, 0.62)
ax.set_xlabel('Recall'); ax.set_ylabel('Precision')
ax.legend(fontsize=6.8, frameon=False, loc='upper right')
ax.grid(axis='y', color='#eeeeee', lw=0.6)
fig.tight_layout()
fig.savefig(OUT + 'Figure2_ssgi_precision_recall.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)
print('figures done')
