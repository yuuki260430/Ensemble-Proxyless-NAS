# Poster figures: path CKA (pooled final feature) and normalized disagreement during fine-tuning from the Exp9
# (orthogonality constraint) supernet weights, every 10 epochs, for the 6 pairs of 4 archs (snapshot_cka.py).
# Reference (blue): the same pairs without the constraint (Exp8) at epoch 0 (supernet, mode A) and epoch 100
# (Exp10/main fine-tuned models); only these two points exist for Exp8.
# Reads only: Exp10/snap/snapshot_cka_exp9.json, Exp10/rowspace_cka/Exp8.json, Exp10/finetune_analysis.json.
# Usage (from search/): uv run --with matplotlib --with matplotlib-fontja python plot_snapshot_cka.py
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib_fontja  # noqa: F401
import numpy as np

ROOT = os.path.abspath('..')
OUT = os.path.join(ROOT, 'Exp10/figures')
S = json.load(open(os.path.join(ROOT, 'Exp10/snap/snapshot_cka_exp9.json')))
R8 = json.load(open(os.path.join(ROOT, 'Exp10/rowspace_cka/Exp8.json')))
FA = json.load(open(os.path.join(ROOT, 'Exp10/finetune_analysis.json')))

name = lambda d: d.replace('Exp7/evo_zero/', '').replace('/', '_')
ai = [[name(d) for d in R8['arch_dirs']].index(a) for a in S['archs']]
pos = {tuple(p): k for k, p in enumerate(R8['pairs'])}
k136 = [pos[tuple(sorted((ai[i], ai[j])))] for i, j in S['pairs']]
same = np.array(S['same_last'])
ep = np.array(S['epochs'])
cka9 = np.array([r['pair_cka'] for r in S['by_epoch']])  # epochs x 6
ndis9 = np.array([r['pair_ndis'] for r in S['by_epoch']])
acc9 = np.array([r['test_acc'] for r in S['by_epoch']])
cka8 = {0: np.array([R8['pair_cka']['full']['linear'][k] for k in k136]),
        100: np.array([FA['ft8']['pair_cka_A_values'][k] for k in k136])}
ndis8_100 = np.array([FA['ft8']['stats']['test']['pair_ndis'][k] for k in k136])
# consistency: the Exp9 run reproduces the Exp10/main fine-tuned CKA of the same pairs
main9 = np.array([FA['ft9']['pair_cka_A_values'][k] for k in k136])
assert np.allclose(main9, S['main_pair_cka'], atol=1e-4)

TEXT, TEXT2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
BLUE, ORANGE = '#257de0', '#f47230'
plt.rcParams.update({'font.size': 15, 'axes.edgecolor': AXIS, 'axes.labelcolor': TEXT, 'xtick.color': TEXT2,
                     'ytick.color': TEXT2, 'text.color': TEXT, 'axes.linewidth': 0.8})


def style(ax, ylabel, title, xlabel='ファインチューニングのエポック数（0 = 受け継いだ重み）'):
    ax.set_xticks(ep)
    ax.set_xlim(-4, 105)
    ax.set_xlabel(xlabel, fontsize=13.5)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, fontsize=15.5, pad=10)
    ax.grid(True, axis='y', color=GRID, lw=0.8, zorder=1)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def lines(ax, Y, ref=None, ref_lab='0・100 のみ'):
    for m, ls, fc, lab in ((~same, '-', 'white', '最終層が違う %d 組' % (~same).sum()),
                           (same, ':', ORANGE, '最終層が同じ %d 組' % same.sum())):
        for c in Y[:, m].T:
            ax.plot(ep, c, color=ORANGE, lw=0.9, alpha=0.3, ls=ls, zorder=2)
        ax.plot(ep, Y[:, m].mean(1), color=ORANGE, lw=2.8, ls=ls, marker='s', ms=8, mfc=fc, mec=ORANGE, mew=2,
                zorder=4, label='直交制約あり・' + lab)
    if ref:
        for m, fc, lab in ((~same, 'white', '違う'), (same, BLUE, '同じ')):
            xs = sorted(ref)  # drawn 1.8 epochs to the right so they do not hide the orange markers
            ax.plot([x + 1.8 for x in xs], [ref[x][m].mean() for x in xs], ls='none', marker='o', ms=10, mfc=fc, mec=BLUE, mew=2.2,
                    zorder=5, label='制約なし・最終層が%s組（%s）' % (lab, ref_lab))


# figure 1: CKA, simplified for the poster: only the mean of the pairs whose last searchable layer differs,
# filled markers here by request (exception to the open-marker = different-last-layer convention)
fig, ax = plt.subplots(figsize=(8.4, 5.6), constrained_layout=True)
d = cka9[:, ~same].mean(1)
ax.plot(ep, d, color=ORANGE, lw=2.8, marker='s', ms=8, mfc=ORANGE, mec=ORANGE, mew=2, zorder=4, label='直交制約あり')
xs = sorted(cka8)  # drawn 1.8 epochs to the right so they do not hide the orange markers
ax.plot([x + 1.8 for x in xs], [cka8[x][~same].mean() for x in xs], ls='none', marker='o', ms=10, mfc=BLUE,
        mec=BLUE, mew=2.2, zorder=5, label='制約なし')
ax.annotate('最初の 10 エポックで\n%.2f → %.2f' % (d[0], d[1]), xy=(10, d[1]), xytext=(17, 0.33), fontsize=13,
            color=ORANGE, arrowprops=dict(arrowstyle='->', color=ORANGE, lw=1.4))
ax.set_ylim(0, 1.02)
style(ax, 'CKAスコア', None, 'エポック数')
ax.legend(frameon=True, framealpha=0.95, edgecolor=GRID, loc='lower right', fontsize=11)
for ext in ('png', 'pdf', 'svg'):
    fig.savefig(os.path.join(OUT, 'snapshot_cka_exp9.' + ext), dpi=300, facecolor='white')

# figure 2: normalized disagreement on test (with mean member accuracy printed)
fig, ax = plt.subplots(figsize=(8.4, 5.6), constrained_layout=True)
lines(ax, ndis9, {100: ndis8_100}, '100 のみ')
style(ax, '予測の食い違い（正規化、test）', '予測の食い違いは途中で一時的に増え、\n精度が上がるにつれて減る')
ax.legend(frameon=True, framealpha=0.95, edgecolor=GRID, loc='lower right', fontsize=11)
for ext in ('png', 'pdf', 'svg'):
    fig.savefig(os.path.join(OUT, 'snapshot_ndis_exp9.' + ext), dpi=300, facecolor='white')

print('epoch  CKA diff / same   ndis diff / same   mean acc')
for k, e in enumerate(ep):
    print('%5d  %.3f / %.3f      %.3f / %.3f      %.2f' % (e, cka9[k, ~same].mean(), cka9[k, same].mean(),
                                                          ndis9[k, ~same].mean(), ndis9[k, same].mean(),
                                                          acc9[k].mean()))
print('Exp8 CKA diff / same: epoch 0 %.3f / %.3f, epoch 100 %.3f / %.3f; ndis 100 %.3f / %.3f' % (
    cka8[0][~same].mean(), cka8[0][same].mean(), cka8[100][~same].mean(), cka8[100][same].mean(),
    ndis8_100[~same].mean(), ndis8_100[same].mean()))
print('Saved to', os.path.join(OUT, 'snapshot_{cka,ndis}_exp9.{png,pdf,svg}'))
