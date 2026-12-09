# Poster figures on the "last layer shortcut" of the CKA orthogonality constraint (136 pairs of the 17 archs >= 76M).
#  ortho_cka_by_hamming_lastlayer : supernet path CKA by Hamming bin; constrained supernet (Exp9) colored by whether
#                                   the pair uses the same op in the last searchable layer (stage 6; filled = same,
#                                   open = different), unconstrained (Exp8) in blue; lines = per-group bin means (bins with >= 3 pairs)
#  ortho_cka_supernet_to_ft       : the 74 pairs whose last layer differs: path CKA on the supernet -> CKA after
#                                   fine-tuning (100 epochs) from those supernet weights; scratch 200 epochs as reference
# Reads only: Exp7/zero_all_analysis.json, Exp{8,9}/cka_eval/cka_eval_zero.json, Exp10/finetune_analysis.json.
# Usage (from search/): uv run --with matplotlib --with matplotlib-fontja python plot_ortho_lastlayer.py
import itertools
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib_fontja  # noqa: F401
import numpy as np

ROOT = os.path.abspath('..')
OUT = os.path.join(ROOT, 'Exp10/figures')
BINS = [(1, 1), (6, 9), (10, 11), (12, 13), (14, 15), (16, 17), (18, 20)]

res = json.load(open(os.path.join(ROOT, 'Exp7/zero_all_analysis.json')))
sel = [i for i, f in enumerate(res['flops_M']) if f >= 76]
archs = [tuple(res['archs'][i]) for i in sel]
pairs = list(itertools.combinations(range(len(sel)), 2))
ham = np.array([sum(x != y for x, y in zip(archs[i], archs[j])) for i, j in pairs])
last = np.array([archs[i][-1] != archs[j][-1] for i, j in pairs])  # last searchable layer (stage 6) differs


def supernet_cka(exp):
    r = json.load(open(os.path.join(ROOT, exp, 'cka_eval/cka_eval_zero.json')))
    pos = {tuple(p): k for k, p in enumerate(r['common']['pairs'])}
    return np.array([r['common']['pair_cka']['A'][pos[(sel[i], sel[j])]] for i, j in pairs])


fa = json.load(open(os.path.join(ROOT, 'Exp10/finetune_analysis.json')))
assert fa['arch_dirs'] == [res['dirs'][i] for i in sel]
c8, c9 = supernet_cka('Exp8'), supernet_cka('Exp9')
f8, f9, fs = [np.array(fa[c]['pair_cka_A_values']) for c in ('ft8', 'ft9', 'scratch')]
assert len(f8) == len(pairs) and len(c8) == len(pairs)
assert abs(np.mean(c8) - fa['supernet_pair_cka_A']['Exp8']['mean']) < 1e-9
assert abs(np.mean(c9) - fa['supernet_pair_cka_A']['Exp9']['mean']) < 1e-9

TEXT, TEXT2, GRID, AXIS, GRAY = '#191919', '#666666', '#e7e7e7', '#c2c2c2', '#9c9c9c'
BLUE, ORANGE = '#257de0', '#f47230'  # 制約なし / 直交制約あり (same as plot_ortho_by_hamming.py)
plt.rcParams.update({'font.size': 14, 'axes.edgecolor': AXIS, 'axes.labelcolor': TEXT, 'xtick.color': TEXT2,
                     'ytick.color': TEXT2, 'text.color': TEXT, 'axes.linewidth': 0.8})
os.makedirs(OUT, exist_ok=True)


def finish(ax, fname):
    ax.grid(True, axis='y', color=GRID, lw=0.8, zorder=0)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for ext in ('png', 'pdf', 'svg'):
        ax.figure.savefig(os.path.join(OUT, fname + '.' + ext), dpi=300, facecolor='white')
    plt.close(ax.figure)


# ---- figure 1: by Hamming bin, constrained supernet split by the last layer ----
bin_of = np.array([next(b for b, (lo, hi) in enumerate(BINS) if lo <= h <= hi) for h in ham])
nbin = np.bincount(bin_of, minlength=len(BINS))
labels = ['%d' % lo if lo == hi else '%d–%d' % (lo, hi) for lo, hi in BINS]
jit = np.random.default_rng(0).uniform(-0.13, 0.13, len(pairs))
fig, ax = plt.subplots(figsize=(7.6, 5.2), constrained_layout=True)
x = np.arange(len(BINS))
ax.scatter(bin_of + jit, c8, s=12, color=BLUE, alpha=0.25, linewidths=0, zorder=2)
ax.plot(x, [c8[bin_of == b].mean() for b in range(len(BINS))], color=BLUE, lw=2, marker='o', ms=6, mec='white',
        mew=1, zorder=3, label='制約なし（全組の平均）')
print('figure 1: bin, n(same), n(diff), constrained mean CKA same / diff')
# color = condition (orange: constrained); fill = last layer (filled: same, open: different), as in the scatter
for m, fc, lab in ((~last, ORANGE, '直交制約あり・最終層が同じ組'), (last, 'white', '直交制約あり・最終層が違う組')):
    ax.scatter(bin_of[m] + jit[m], c9[m], s=24, marker='s', facecolors=fc, edgecolors=ORANGE, linewidths=1.0,
               alpha=0.6, zorder=4)
    xb = [b for b in range(len(BINS)) if (m & (bin_of == b)).sum() >= 3]
    ax.plot(xb, [c9[m & (bin_of == b)].mean() for b in xb], color=ORANGE, lw=2.4, marker='s', ms=9, mfc=fc,
            mec=ORANGE, mew=2, zorder=5, label=lab)
for b in range(len(BINS)):
    s, d = (~last & (bin_of == b)), (last & (bin_of == b))
    print('  %-6s %2d %2d  %s  %s' % (labels[b], s.sum(), d.sum(), '%.3f' % c9[s].mean() if s.any() else '  -  ',
                                       '%.3f' % c9[d].mean() if d.any() else '  -  '))
ax.set_xticks(x, ['%s\n(%d 組)' % (l, n) for l, n in zip(labels, nbin)], fontsize=11.5)
ax.set_xlabel('違う層の数（21 層中）')
ax.set_ylabel('supernet 上の経路間 CKA')
ax.set_ylim(-0.03, 1.05)
ax.set_title('直交制約で CKA が大きく下がったのは「最終層が違う組」', fontsize=15, pad=10)
ax.legend(frameon=True, framealpha=0.95, edgecolor=GRID, loc='center left', fontsize=11.5)
finish(ax, 'ortho_cka_by_hamming_lastlayer')

# ---- figure 2: supernet -> after fine-tuning, the 74 pairs whose last layer differs ----
fig, ax = plt.subplots(figsize=(7.0, 5.4), constrained_layout=True)
X = [0, 1]
for sn, ft, col, mk, lab in ((c8, f8, BLUE, 'o', '制約なし'), (c9, f9, ORANGE, 's', '直交制約あり')):
    for a, b in zip(sn[last], ft[last]):
        ax.plot(X, [a, b], color=col, lw=0.6, alpha=0.18, zorder=2)
    ma, mb = sn[last].mean(), ft[last].mean()
    ax.plot(X, [ma, mb], color=col, lw=3, marker=mk, ms=10, mfc='white', mec=col, mew=2.2, zorder=4,
            label=lab)  # open markers: last layer differs (as in the scatter)
    ax.text(-0.07, ma, '%.2f' % ma, ha='right', va='center', color=col, fontsize=13)
    ax.text(1.13, mb + (0.02 if col == BLUE else -0.025), '%.2f' % mb, ha='left', va='center', color=col, fontsize=13)
    print('figure 2 %s: supernet %.3f -> FT %.3f' % (lab, ma, mb))
ms = fs[last].mean()
ax.plot([0.9, 1.1], [ms, ms], color=GRAY, lw=1.6, ls=':', zorder=3)
ax.annotate('スクラッチ 200 エポック\n（参考）%.2f' % ms, xy=(1.1, ms), xytext=(1.13, 0.9), ha='left', va='center',
            color=TEXT2, fontsize=10.5, linespacing=1.3, arrowprops=dict(arrowstyle='-', color=GRAY, lw=0.8))
print('figure 2 scratch %.3f' % ms)
ax.set_xticks(X, ['supernet 上\n（学習前）', 'ファインチューニング後\n（100 エポック）'])
ax.set_xlim(-0.35, 1.75)
ax.set_ylim(-0.03, 1.0)
ax.set_ylabel('経路／モデル間の CKA')
ax.set_title('最終層が違う 74 組：下げた CKA は学習で元に戻る', fontsize=14.5, pad=10)
ax.legend(frameon=False, loc='center left', bbox_to_anchor=(0.0, 0.42), fontsize=12.5)
finish(ax, 'ortho_cka_supernet_to_ft')
print('Saved to', OUT)
