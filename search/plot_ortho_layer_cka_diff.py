# Poster figure (2 lines): supernet path CKA at the output of each stage and at the pooled final feature, without /
# with the orthogonality constraint (Exp8 / Exp9), for the 74 pairs whose last searchable layer differs. The x axis is
# the position in the network (input side -> output side). At the final feature, the CKA of the part the classifier
# reads (row space of W) and of the part it ignores (orthogonal complement) is noted for the constrained supernet.
# Reads only: Exp7/zero_all_analysis.json, Exp10/layer_cka/Exp{8,9}.json (supernet_cka_layers.py),
#             Exp10/rowspace_cka/Exp{8,9}.json (supernet_cka_rowspace.py).
# Usage (from search/): uv run --with matplotlib --with matplotlib-fontja python plot_ortho_layer_cka_diff.py
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib_fontja  # noqa: F401
import numpy as np

ROOT = os.path.abspath('..')
OUT = os.path.join(ROOT, 'Exp10/figures')
EST = 'linear'
LAYERS = ['s1_flat', 's2_flat', 's3_flat', 's4_flat', 's5_flat', 's6_flat', 'final']
XLAB = ['段1', '段2', '段3', '段4', '段5', '段6\n最終探索層', '最終特徴\n制約の位置']

res = json.load(open(os.path.join(ROOT, 'Exp7/zero_all_analysis.json')))
sel = [i for i, f in enumerate(res['flops_M']) if f >= 76]
archs = [tuple(res['archs'][i]) for i in sel]
lay = {e: json.load(open(os.path.join(ROOT, 'Exp10/layer_cka/%s.json' % e))) for e in ('Exp8', 'Exp9')}
row = {e: json.load(open(os.path.join(ROOT, 'Exp10/rowspace_cka/%s.json' % e))) for e in ('Exp8', 'Exp9')}
for e in lay:
    assert lay[e]['pairs'] == row[e]['pairs'] and lay[e]['arch_dirs'] == row[e]['arch_dirs'] == [res['dirs'][i] for i in sel]
    # the full-feature CKA of both measurements is the same quantity
    assert np.allclose(lay[e][EST]['final'], row[e]['pair_cka']['full']['linear'], atol=1e-5)
diff = np.array([archs[i][-1] != archs[j][-1] for i, j in lay['Exp8']['pairs']])
assert diff.sum() == 74

TEXT, TEXT2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
BLUE, ORANGE = '#257de0', '#f47230'
plt.rcParams.update({'font.size': 15, 'axes.edgecolor': AXIS, 'axes.labelcolor': TEXT, 'xtick.color': TEXT2,
                     'ytick.color': TEXT2, 'text.color': TEXT, 'axes.linewidth': 0.8})
fig, ax = plt.subplots(figsize=(8.4, 5.4), constrained_layout=True)
x = np.arange(len(LAYERS))
ys = {}
# the blue line is drawn wider so it stays visible where the two lines overlap (stages 1-5)
for e, col, mk, cond, lw in (('Exp8', BLUE, 'o', '制約なし', 4.2), ('Exp9', ORANGE, 's', '直交制約あり', 2.6)):
    y = [float(np.mean(np.array(lay[e][EST][L])[diff])) for L in LAYERS]
    ys[e] = y
    # open markers = last layer differs (same convention as the other poster figures)
    ax.plot(x, y, color=col, lw=lw, marker=mk, ms=9, mfc='white', mec=col, mew=2.2, zorder=3, label=cond)
    print('%-6s' % cond, ' '.join('%.3f' % v for v in y))
for e, col, dy in (('Exp8', BLUE, 0.05), ('Exp9', ORANGE, 0.0)):
    ax.text(6.0 if e == 'Exp8' else 6.13, ys[e][-1] + dy, '%.2f' % ys[e][-1], ha='center' if e == 'Exp8' else 'left', va='center', fontsize=14, color=col, )

# final feature of the constrained supernet, split by what the classifier reads
r9 = {p: float(np.mean(np.array(row['Exp9']['pair_cka'][p]['linear'])[diff])) for p in ('row', 'perp')}
r8 = {p: float(np.mean(np.array(row['Exp8']['pair_cka'][p]['linear'])[diff])) for p in ('row', 'perp')}
print('row / perp  Exp8 %.3f / %.3f  Exp9 %.3f / %.3f' % (r8['row'], r8['perp'], r9['row'], r9['perp']))
ax.annotate('直交制約ありの最終特徴を分けると\n'
            '・分類器が読む方向　　 %.2f\n'
            '・分類器が読まない方向 %.2f' % (r9['row'], r9['perp']),
            xy=(6, ys['Exp9'][-1]), xytext=(2.3, 0.22), fontsize=12.5, color=TEXT, va='center', ha='left',
            bbox=dict(boxstyle='round,pad=0.45', fc='white', ec=ORANGE, lw=1.2),
            arrowprops=dict(arrowstyle='->', color=ORANGE, lw=1.4, connectionstyle='arc3,rad=0'))

ax.set_xticks(x, XLAB, fontsize=13)
for t in ax.get_xticklabels()[5:]:
    t.set_fontsize(12)
ax.set_xlim(-0.4, 6.6)
ax.set_ylim(0, 1.05)
ax.set_xlabel('層の位置（左：入力に近い　→　右：出力に近い）', fontsize=13.5, color=TEXT2, labelpad=8)
ax.set_ylabel('supernet 上の経路間 CKA')
ax.set_title('直交制約で表現が変わったのは最後の部分だけ\n（最終探索層が違う 74 組の平均）', fontsize=15.5, pad=10)
ax.grid(True, axis='y', color=GRID, lw=0.8, zorder=1)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
ax.legend(frameon=True, framealpha=0.95, edgecolor=GRID, loc='center left', bbox_to_anchor=(0.0, 0.62), fontsize=13)
os.makedirs(OUT, exist_ok=True)
for ext in ('png', 'pdf', 'svg'):
    fig.savefig(os.path.join(OUT, 'ortho_layer_cka_diff.' + ext), dpi=300, facecolor='white')
print('Saved to', os.path.join(OUT, 'ortho_layer_cka_diff.{png,pdf,svg}'))
