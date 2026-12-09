# Poster figure (small panel, about a quarter of A4): supernet path CKA without the constraint (Exp8) vs normalized
# test disagreement after fine-tuning from the Exp8 weights (100 epochs), for the 136 pairs of the 17 archs >= 76M.
# Filled circles: pairs that use the same op in the last searchable layer; open circles: different ops. One light
# least-squares trend line per group. The Spearman value printed in the panel is checked against finetune_analysis.json.
# (The earlier two-panel version with the scratch models and Hamming coloring is in the git history.)
# Reads only: Exp7/zero_all_analysis.json, Exp8/cka_eval/cka_eval_zero.json, Exp10/finetune_analysis.json.
# Usage (from search/): uv run --with matplotlib --with matplotlib-fontja python plot_cka_ndis_scatter.py
import itertools
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib_fontja  # noqa: F401
import numpy as np

from cifar100_diversity_proxy import spearman  # same function as finetune_analysis.py

ROOT = os.path.abspath('..')
OUT = os.path.join(ROOT, 'Exp10/figures')

res = json.load(open(os.path.join(ROOT, 'Exp7/zero_all_analysis.json')))
sel = [i for i, f in enumerate(res['flops_M']) if f >= 76]
archs = [tuple(res['archs'][i]) for i in sel]
pairs = list(itertools.combinations(range(len(sel)), 2))
last = np.array([archs[i][-1] != archs[j][-1] for i, j in pairs])  # last searchable layer (stage 6) differs
r = json.load(open(os.path.join(ROOT, 'Exp8/cka_eval/cka_eval_zero.json')))
pos = {tuple(p): k for k, p in enumerate(r['common']['pairs'])}
cka = np.array([r['common']['pair_cka']['A'][pos[(sel[i], sel[j])]] for i, j in pairs])
fa = json.load(open(os.path.join(ROOT, 'Exp10/finetune_analysis.json')))
assert fa['arch_dirs'] == [res['dirs'][i] for i in sel]
nd = np.array(fa['ft8']['stats']['test']['pair_ndis'])
assert len(nd) == len(pairs)
rho = spearman(-cka, nd)
assert abs(rho - fa['ft8']['pair_predictors_spearman']['test']['supernet_Exp8']) < 1e-6
print('Spearman(-CKA, ndis) %.3f | same last %d pairs, different last %d pairs' % (rho, (~last).sum(), last.sum()))

TEXT, TEXT2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
BLUE = '#257de0'  # 制約なし (same as the other poster figures)
plt.rcParams.update({'font.size': 15, 'axes.edgecolor': AXIS, 'axes.labelcolor': TEXT, 'xtick.color': TEXT2,
                     'ytick.color': TEXT2, 'text.color': TEXT, 'axes.linewidth': 0.8})
fig, ax = plt.subplots(figsize=(5.9, 4.6), constrained_layout=True)
for m, fc, lab in ((~last, BLUE, '最終層が同じ'), (last, 'white', '最終層が違う')):
    ax.scatter(cka[m], nd[m], s=42, facecolors=fc, edgecolors=BLUE, linewidths=1.3, zorder=3, label=lab)
    k, b = np.polyfit(cka[m], nd[m], 1)
    xs = np.array([cka[m].min(), cka[m].max()])
    ax.plot(xs, k * xs + b, color=BLUE, lw=2.2, alpha=0.35, zorder=2)
    print('%s: trend slope %.3f' % (lab, k))
ax.text(0.97, 0.96, '順位相関 %.2f' % rho, transform=ax.transAxes, ha='right', va='top', fontsize=13, color=TEXT2)
ax.set_xlabel('supernet 上の CKA（似ている →）')
ax.set_ylabel('学習後の食い違い')
ax.set_title('supernetで表現が似ていない組ほど、\n学習後も間違え方が違う', fontsize=16, pad=8, linespacing=1.35)
ax.grid(True, color=GRID, lw=0.8, zorder=0)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc='lower left', fontsize=13, handletextpad=0.2, borderaxespad=0.2)
os.makedirs(OUT, exist_ok=True)
for ext in ('png', 'pdf', 'svg'):
    fig.savefig(os.path.join(OUT, 'cka_vs_disagreement.' + ext), dpi=300, facecolor='white')
print('Saved to', os.path.join(OUT, 'cka_vs_disagreement.{png,pdf,svg}'))
