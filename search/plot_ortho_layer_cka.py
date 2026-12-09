# Poster figure: supernet path CKA at the output of each stage, without / with the orthogonality constraint
# (Exp8 / Exp9), for the 136 pairs of the 17 archs >= 76M split by whether the last searchable layer differs.
# Stage outputs are flattened feature maps; "final" is the pooled penultimate feature where the constraint is applied.
# Reads only: Exp7/zero_all_analysis.json, Exp10/layer_cka/Exp{8,9}.json (written by supernet_cka_layers.py).
# Usage (from search/): uv run --with matplotlib --with matplotlib-fontja python plot_ortho_layer_cka.py
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib_fontja  # noqa: F401
import numpy as np

ROOT = os.path.abspath('..')
OUT = os.path.join(ROOT, 'Exp10/figures')
EST = 'linear'  # the debiased values differ by < 0.02 (see supernet_cka_layers.py output)
LAYERS = ['s1_flat', 's2_flat', 's3_flat', 's4_flat', 's5_flat', 's6_flat', 'final']
XLAB = ['段1', '段2', '段3', '段4', '段5', '段6\n（最終層）', '最終特徴\n（制約の位置）']

res = json.load(open(os.path.join(ROOT, 'Exp7/zero_all_analysis.json')))
sel = [i for i, f in enumerate(res['flops_M']) if f >= 76]
archs = [tuple(res['archs'][i]) for i in sel]
e8, e9 = [json.load(open(os.path.join(ROOT, 'Exp10/layer_cka/%s.json' % e))) for e in ('Exp8', 'Exp9')]
assert e8['pairs'] == e9['pairs'] and e8['arch_dirs'] == e9['arch_dirs'] == [res['dirs'][i] for i in sel]
last = np.array([archs[i][-1] != archs[j][-1] for i, j in e8['pairs']])

TEXT, TEXT2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
BLUE, ORANGE = '#257de0', '#f47230'
plt.rcParams.update({'font.size': 14, 'axes.edgecolor': AXIS, 'axes.labelcolor': TEXT, 'xtick.color': TEXT2,
                     'ytick.color': TEXT2, 'text.color': TEXT, 'axes.linewidth': 0.8})
fig, ax = plt.subplots(figsize=(7.8, 5.2), constrained_layout=True)
x = np.arange(len(LAYERS))
for r, col, mk, cond in ((e8, BLUE, 'o', '制約なし'), (e9, ORANGE, 's', '直交制約あり')):
    # fill = last layer (filled: same, open: different), as in the scatter
    for m, ls, lw, a, fc, grp in ((last, '-', 2.6, 1.0, 'white', '最終層が違う %d 組' % last.sum()),
                                  (~last, ':', 1.8, 0.8, col, '最終層が同じ %d 組' % (~last).sum())):
        y = [np.mean(np.array(r[EST][L])[m]) for L in LAYERS]
        ax.plot(x, y, color=col, ls=ls, lw=lw, alpha=a, marker=mk, ms=8 if ls == '-' else 6, mfc=fc, mec=col, mew=1.8,
                zorder=3, label='%s・%s' % (cond, grp))
        print('%-6s %-12s' % (cond, grp), ' '.join('%.3f' % v for v in y))
ax.axvspan(4.6, 6.4, color='#f4f4f4', zorder=0)
ax.text(5.5, 0.02, '差が出るのはここだけ', ha='center', va='bottom', fontsize=12, color=TEXT2)
ax.set_xticks(x, XLAB, fontsize=12)
ax.set_xlim(-0.4, 6.4)
ax.set_ylim(0, 1.04)
ax.set_ylabel('supernet 上の経路間 CKA')
ax.set_title('直交制約で変わったのは最後の部分の表現だけ', fontsize=15, pad=10)
ax.grid(True, axis='y', color=GRID, lw=0.8, zorder=1)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
ax.legend(frameon=True, framealpha=0.95, edgecolor=GRID, loc='lower left', fontsize=11)
os.makedirs(OUT, exist_ok=True)
for ext in ('png', 'pdf', 'svg'):
    fig.savefig(os.path.join(OUT, 'ortho_layer_cka.' + ext), dpi=300, facecolor='white')
print('Saved to', os.path.join(OUT, 'ortho_layer_cka.{png,pdf,svg}'))
