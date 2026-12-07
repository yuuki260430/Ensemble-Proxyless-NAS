# Poster figure: supernet (Exp8) path CKA vs normalized disagreement after training, for the 136 pairs
# of the 17 archs >= 76M. Left: fine-tuned from Exp8 inherited weights (100 epochs). Right: scratch 200 epochs (Exp7).
# Points are colored by the number of differing layers (Hamming distance, out of 21).
# Reads only: Exp7/zero_all_analysis.json, Exp8/cka_eval/cka_eval_zero.json, Exp10/finetune_analysis.json.
# The pair order and the supernet CKA lookup are the same as in finetune_analysis.py; the Spearman values
# recomputed here are checked against the ones saved there.
# Usage (from search/): uv run --with matplotlib --with matplotlib-fontja python plot_cka_ndis_scatter.py
import itertools
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib_fontja  # noqa: F401  (Japanese font for the labels)
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from cifar100_diversity_proxy import spearman, partial  # same functions as finetune_analysis.py

ROOT = os.path.abspath('..')
OUT = os.path.join(ROOT, 'Exp10/figures')


res = json.load(open(os.path.join(ROOT, 'Exp7/zero_all_analysis.json')))
sel = [i for i, f in enumerate(res['flops_M']) if f >= 76]
F = np.array([res['flops_M'][i] for i in sel])
archs = [tuple(res['archs'][i]) for i in sel]
pairs = list(itertools.combinations(range(len(sel)), 2))
ham = np.array([sum(x != y for x, y in zip(archs[i], archs[j])) for i, j in pairs])
dF = np.array([abs(F[i] - F[j]) for i, j in pairs])
r = json.load(open(os.path.join(ROOT, 'Exp8/cka_eval/cka_eval_zero.json')))
pos = {tuple(p): k for k, p in enumerate(r['common']['pairs'])}
cka = np.array([r['common']['pair_cka']['A'][pos[(sel[i], sel[j])]] for i, j in pairs])

fa = json.load(open(os.path.join(ROOT, 'Exp10/finetune_analysis.json')))
assert fa['arch_dirs'] == [res['dirs'][i] for i in sel]
panels = [('ft8', '継承重みからファインチューニング（100 エポック）'), ('scratch', 'スクラッチ（200 エポック）')]
data = {}
for c, _ in panels:
    nd = np.array(fa[c]['stats']['test']['pair_ndis'])
    assert len(nd) == len(pairs)
    rho, rp = spearman(-cka, nd), partial(-cka, nd, [ham, dF])
    saved = fa[c]['pair_predictors_spearman']['test']
    assert abs(rho - saved['supernet_Exp8']) < 1e-6 and abs(rp - saved['supernet_Exp8_partial_hamming_dmacs']) < 1e-6, c
    data[c] = (nd, rho, rp)
    print('%s: Spearman(-CKA, ndis) %.3f, partial (Hamming, |dMACs|) %.3f, ndis %.3f-%.3f'
          % (c, rho, rp, nd.min(), nd.max()))
print('CKA %.3f-%.3f, Hamming %d-%d' % (cka.min(), cka.max(), ham.min(), ham.max()))

# palette: single-hue sequential blue ramp (steps 250 -> 700), light surface, recessive grid
cmap = LinearSegmentedColormap.from_list('blue', ['#84b9f3', '#519ced', '#257de0', '#1b64be', '#0f4a96', '#0e3d7e'])
TEXT, TEXT2, GRID = '#191919', '#666666', '#e5e5e5'
plt.rcParams.update({'font.size': 13, 'axes.edgecolor': TEXT2, 'axes.labelcolor': TEXT, 'xtick.color': TEXT2,
                     'ytick.color': TEXT2, 'text.color': TEXT, 'axes.linewidth': 0.8})

fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True, constrained_layout=True)
lo, hi = ham.min(), ham.max()
for ax, (c, title) in zip(axes, panels):
    nd, rho, rp = data[c]
    sc = ax.scatter(cka, nd, c=ham, cmap=cmap, vmin=lo, vmax=hi, s=46, edgecolors='white', linewidths=0.8, zorder=3)
    ax.set_title(title, fontsize=14, pad=10)
    ax.set_xlabel('supernet（Exp8）の経路間 CKA')
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    tx, ty, ha, va = (0.97, 0.96, 'right', 'top') if c == 'ft8' else (0.03, 0.04, 'left', 'bottom')  # empty corner
    ax.text(tx, ty, 'Spearman %.2f\n層の数・MACs の差を除くと %.2f' % (rho, rp), transform=ax.transAxes,
            ha=ha, va=va, fontsize=12.5, linespacing=1.5,
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor=GRID))
axes[0].set_ylabel('学習後の予測の食い違い（正規化、test）')
cb = fig.colorbar(sc, ax=axes, shrink=0.85, pad=0.01, ticks=[1, 5, 10, 15, 20])
cb.set_label('違う層の数（21 層中）')
cb.outline.set_visible(False)
cb.ax.tick_params(color=TEXT2)

os.makedirs(OUT, exist_ok=True)
for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(OUT, 'cka_vs_disagreement.' + ext), dpi=300, facecolor='white')
print('Saved to', os.path.join(OUT, 'cka_vs_disagreement.{png,pdf}'))
