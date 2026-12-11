"""Figure 1: framework diagram."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
INK = '#191919'
plt.rcParams.update({'font.family': 'DejaVu Serif'})
stages = [
    ('1. Survey-specific\ntargets and cohorts', ['BDHS 2017–18:\nchild stunting (HW70/100 < −2)\n31 questions', 'MICS Thailand 2022:\nchild stunting (HAZ2 < −2)\n29 questions', 'SSGI 2024: household\nstunting-risk designation\n(P1202A); 24 questions']),
    ('2. Codebook-based\ndata profile', ['Continuous only\nif codebook\nscale', 'Routing skips\n→ "not\napplicable"', 'Special codes\n→ missing\nor level', 'Missingness,\noutliers,\nimbalance', 'Household\nand PSU\nidentifiers']),
    ('3. Locked hold-out and\ngrouped validation', ['Household-grouped 80/20\nsplit; test set locked', 'StratifiedGroupKFold\n(3 folds) on training data', 'All transformers fitted\non training folds only']),
    ('4. Adaptive\npreprocessing\n(E0–E5)', ['Median, mean or\nnative missing\n(continuous)', 'Missing level\nor mode\n(categorical)', 'IQR or z-score\ncapping\n(eligible items)', 'E5 = best\ngrouped-CV\naverage precision']),
    ('5. Question-level\nembedded\nselection (E6–E7)', ['Gain summed\nover all dummies\nof a question', 'E6: fixed rule\n(> mean\nimportance)', 'E7: rule chosen\nby CV (> median\nor top 50%)', 'Fold-level sets\nand Jaccard\nstability']),
    ('6. Model, tuning and\noperating points', ['XGBoost; E8 random\nsearch and genetic alg.', 'Out-of-fold training\nprobabilities', 'Thresholds: max F2; max\nrecall at specificity limit']),
    ('7. Single evaluation on\nthe locked hold-out set', ['AP, lift,\nROC-AUC', 'Cluster\nbootstrap CI,\npaired diffs', 'Calibration,\nBrier score', 'Confusion\nmatrices,\nalerts per TP', 'Per-survey\nreading\n(no pooling)']),
]
fig, ax = plt.subplots(figsize=(7.2, 6.0))
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis('off')
H = 100 / len(stages); LW = 23
for i, (title, boxes) in enumerate(stages):
    top = 100 - i * H; y0 = top - H + 1.2; h = H - 2.4
    ax.add_patch(FancyBboxPatch((0.5, y0), LW, h, boxstyle='round,pad=0,rounding_size=0.6', fc='#dfe7f0', ec='#4a5a6a', lw=0.9))
    ax.text(0.5 + LW / 2, y0 + h / 2, title, ha='center', va='center', fontsize=6.9, fontweight='bold', color=INK, linespacing=1.15)
    n = len(boxes); gap = 1.0; x0 = LW + 2.0; w = (99.5 - x0 - gap * (n - 1)) / n
    for j, b in enumerate(boxes):
        x = x0 + j * (w + gap)
        ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle='round,pad=0,rounding_size=0.4', fc='white', ec='#7f8c99', lw=0.7))
        ax.text(x + w / 2, y0 + h / 2, b, ha='center', va='center', fontsize=6.2, color=INK, linespacing=1.1)
    if i < len(stages) - 1:
        ax.annotate('', xy=(0.5 + LW / 2, y0 - 2.2), xytext=(0.5 + LW / 2, y0 - 0.1),
                    arrowprops=dict(arrowstyle='-|>', color='#4a5a6a', lw=0.9, shrinkA=0, shrinkB=0))
fig.savefig(str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'figures' / 'Figure1_framework.png'), dpi=300, bbox_inches='tight', facecolor='white')
print('Figure 1 written')
